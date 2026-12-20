#!/usr/bin/env python
"""分割の設定(送り手だけが GSM8K の前提を持ち、受け手は質問だけを持つ)の学習と評価で共有する部品(12/19 作成)

split_codec_train.py(codec の学習)と repro/split_eval.py(生成で評価)が使う。プロンプトの組み立てを
1 か所にまとめ、学習と評価で受け手の文面がずれないようにする。

送り手:「Copy the following text exactly, word for word.\n\nText:\n{premise}」を読む(思考を空で閉じる)。
        - emb:プロンプトの中の前提のトークンの入力埋め込み(= テキストで渡すのと同じ中身)
        - rollout:latent rollout(戻し方 vw / soft / hard、noq_rollout_codec.py と同じ)。<|im_end|> で切る
受け手:user message「Context:\n{目印}\n\n…」。目印を N 本のベクトルに置き換える(位置は連番)。
        - recon :「Repeat the context above exactly, word for word.」→ 思考を空で閉じて前提を書き戻す(学習の損失)
        - answer:質問 + 「reason step-by-step … #### <number>」(評価の生成。--loss answer の学習にも使う)
        - distill:「Message: {目印} Acknowledge.」(元の VW の自己蒸留と同じ文面。--loss distill で、テキストを読んだときの
          最後の位置の状態と次のトークンの分布を真似る)
"""
import json
import re

import torch
import torch.nn.functional as F

MARK = "ZQLATENTSLOTQZ"
SYSTEM = "You are a helpful assistant."
COPY_TMPL = "Copy the following text exactly, word for word.\n\nText:\n{text}"
RECON_TMPL = "Context:\n" + MARK + "\n\nRepeat the context above exactly, word for word."
# 元の VW の codec の自己蒸留と同じ文面(train_vision_latent_mas_codec_new.py の教師のプロンプト「Message: {文} Acknowledge.」)
DISTILL_TMPL = "Message: " + MARK + " Acknowledge."
ANSWER_TMPL = ("Context:\n" + MARK + "\n\nThe context above gives information about a math problem. "
               "Using it, answer the question below. If something is unclear, still give your best guess.\n\n"
               "Question: {question}\n\n"
               "You must reason step-by-step without outputting other irrelevant information.\n\n"
               "At the end, output the final answer on a single line as: #### <number>.")


# ---------------------------------------------------------------- データ

def load_split(path, idx_max=None, idx_min=None):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    if idx_max is not None:
        rows = [r for r in rows if r["idx"] < idx_max]
    if idx_min is not None:
        rows = [r for r in rows if r["idx"] >= idx_min]
    return rows


def clean_solution(sol):
    """GSM8K の解答から計算機の注釈 <<48/2=24>> を除き、最後の行を「#### 答え」にそろえる"""
    sol = re.sub(r"<<[^>]*>>", "", sol)
    return sol.strip()


def sattolo(n, seed):
    """自分自身を選ばない巡回置換(noq_hidden.py と同じ)"""
    import random
    perm = list(range(n))
    rng = random.Random(seed)
    for i in range(n - 1, 0, -1):
        j = rng.randrange(i)
        perm[i], perm[j] = perm[j], perm[i]
    return perm


# ---------------------------------------------------------------- プロンプト

def chat(tok, user, system=SYSTEM):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def close_thinking(s, thinking):
    """思考を空で閉じる(calibrated_pilot.close_thinking から「Answer:」を除いたもの)"""
    if thinking:
        if s.rstrip().endswith("<think>"):
            s = s.rstrip() + "\n\n</think>\n\n"
        elif "<think>" not in s[-50:]:
            s = s + "<think>\n\n</think>\n\n"
    return s


def sender_prompt(tok, premise, thinking):
    return close_thinking(chat(tok, COPY_TMPL.format(text=premise)), thinking)


def premise_span(tok, premise, thinking):
    """送り手のプロンプトの input_ids と、その中の前提のトークンの番号"""
    s = sender_prompt(tok, premise, thinking)
    st = s.rfind(premise)
    if st < 0:
        raise RuntimeError("前提がプロンプトの中に見つからない")
    enc = tok(s, add_special_tokens=False, return_offsets_mapping=True)
    idx = [i for i, (a, b) in enumerate(enc["offset_mapping"]) if b > a and a < st + len(premise) and b > st]
    if not idx or idx != list(range(idx[0], idx[-1] + 1)):
        raise RuntimeError("前提のトークンが連続していない")
    return enc["input_ids"], idx


def template(kind, question=None):
    if kind == "recon":
        return RECON_TMPL
    if kind == "distill":
        return DISTILL_TMPL
    return ANSWER_TMPL.format(question=question)


def receiver_parts(tok, kind, thinking, question=None, close=True):
    """目印の前と後のトークン id。kind = recon / answer。close = 思考を空で閉じる(学習と recon)。
    answer の評価(生成)は close=False で、受け手に考えさせる"""
    user = template(kind, question)
    s = chat(tok, user)
    if close:
        s = close_thinking(s, thinking)
    if s.count(MARK) != 1:
        raise RuntimeError("目印がプロンプトに 1 回だけ出てこない")
    pre, post = s.split(MARK)
    return tok(pre, add_special_tokens=False)["input_ids"], tok(post, add_special_tokens=False)["input_ids"]


def text_ids(tok, kind, thinking, premise, question=None, close=True):
    """目印をテキストの前提に置き換えたプロンプトを 1 回で tokenize したもの(自己点検用)"""
    user = template(kind, question).replace(MARK, premise)
    s = chat(tok, user)
    if close:
        s = close_thinking(s, thinking)
    return tok(s, add_special_tokens=False)["input_ids"]


# ---------------------------------------------------------------- 受け手の forward

def pos_ids(L, B, device, mrope=True):
    """連番の位置。Qwen3-VL(M-RoPE)は [3, B, L]、普通の LM は [B, L]"""
    p = torch.arange(L, device=device)
    return p.view(1, 1, L).expand(3, B, L) if mrope else p.view(1, L).expand(B, L)


def build_batch(emb, rows, device, dtype):
    """rows: [(pre_ids, slots [S, H] or None, post_ids, target_ids)] → 埋め込み・マスク・損失の位置。
    右詰め(causal なので後ろの詰め物は前の位置に影響しない)。
    返り値:E [B, L, H]、M [B, L]、tgt_pos [(b, pos)]、tgt_ids [n](pos の出力で tgt を予測する)、last [B](最後の位置)"""
    seqs, tps, tids, lasts = [], [], [], []
    def e(ids):
        return emb(torch.tensor(ids, device=device, dtype=torch.long))

    for b, (pre, slots, post, tgt) in enumerate(rows):
        parts = [e(pre)]
        if slots is not None and slots.shape[0] > 0:
            parts.append(slots.to(device=device, dtype=dtype))
        if post:
            parts.append(e(post))
        if tgt:
            parts.append(e(tgt))
        s = torch.cat(parts, 0)
        n_tgt = len(tgt) if tgt else 0
        start = s.shape[0] - n_tgt  # 目標の最初のトークンの位置
        for j in range(n_tgt):
            tps.append((b, start - 1 + j))
            tids.append(tgt[j])
        lasts.append(s.shape[0] - 1)
        seqs.append(s)
    L = max(s.shape[0] for s in seqs)
    H = seqs[0].shape[1]
    E = seqs[0].new_zeros(len(seqs), L, H)
    M = torch.zeros(len(seqs), L, dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        E[i, : s.shape[0]] = s
        M[i, : s.shape[0]] = 1
    return E, M, tps, torch.tensor(tids, device=device, dtype=torch.long), lasts


def target_loss(core, lm_head, E, M, tps, tids, mrope=True):
    """目標のトークンの交差エントロピー(平均)と、argmax が当たった割合。LM ヘッドは目標の位置だけに通す"""
    B, L, _ = E.shape
    out = core(inputs_embeds=E, attention_mask=M, position_ids=pos_ids(L, B, E.device, mrope), use_cache=False,
               return_dict=True)
    h = out.last_hidden_state
    bi = torch.tensor([b for b, _ in tps], device=E.device)
    pi = torch.tensor([p for _, p in tps], device=E.device)
    logits = lm_head(h[bi, pi]).float()
    loss = F.cross_entropy(logits, tids)
    acc = (logits.argmax(-1) == tids).float().mean()
    return loss, acc


def last_state(core, lm_head, E, M, lasts, mrope=True):
    """各列の最後の位置の最終層の状態 [B, H](float32)と次のトークンの log 確率 [B, V](float32)"""
    B, L, _ = E.shape
    out = core(inputs_embeds=E, attention_mask=M, position_ids=pos_ids(L, B, E.device, mrope), use_cache=False,
               return_dict=True)
    h = out.last_hidden_state[torch.arange(B, device=E.device), torch.tensor(lasts, device=E.device)]
    return h.float(), torch.log_softmax(lm_head(h).float(), -1)


def distill_loss(core, lm_head, E_t, M_t, last_t, E_s, M_s, last_s, mrope=True):
    """元の VW の自己蒸留と同じ形:先生(テキストを読んだ)と生徒(ベクトルを読んだ)の最後の位置の状態の MSE と、
    次のトークンの分布の KL(先生 ‖ 生徒)。先生は勾配なし"""
    with torch.no_grad():
        h_t, lp_t = last_state(core, lm_head, E_t, M_t, last_t, mrope)
    h_s, lp_s = last_state(core, lm_head, E_s, M_s, last_s, mrope)
    mse = F.mse_loss(h_s, h_t)
    kl = F.kl_div(lp_s, lp_t, log_target=True, reduction="batchmean")
    return mse, kl


# ---------------------------------------------------------------- 送り手

def interp(x, K):
    """VW の _resample_tokens と同じ線形補間で [N, H] → [K, H]"""
    return F.interpolate(x.float().t().unsqueeze(0), size=K, mode="linear", align_corners=False)[0].t()


@torch.no_grad()
def rollout(lm, lm_head, Ew, ids_list, T, feedback, im_end, emb_norm, soft_temp=1.0, trim=True):
    """latent rollout(noq_rollout_codec.py と同じ)。戻したベクトルの列 [n, H](float32)と argmax の列"""
    dev = Ew.device
    ids = torch.tensor([ids_list], device=dev)
    x0 = lm.get_input_embeddings()(ids)
    out = lm(inputs_embeds=x0, use_cache=True)
    past, h = out.past_key_values, out.last_hidden_state[:, -1:, :]
    fed, top = [], []
    for t in range(T):
        logits = lm_head(h)[0, 0].float()
        top.append(int(logits.argmax()))
        if feedback == "vw":
            x = h.float()
            x = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6) * emb_norm
        elif feedback == "soft":
            x = (torch.softmax(logits / soft_temp, -1) @ Ew).view(1, 1, -1)
        else:
            x = Ew[top[-1]].view(1, 1, -1)
        fed.append(x[0, 0])
        if t < T - 1:
            o = lm(inputs_embeds=x.to(x0.dtype), past_key_values=past, use_cache=True)
            past, h = o.past_key_values, o.last_hidden_state[:, -1:, :]
    n = top.index(im_end) if (trim and im_end in top) else len(top)
    n = max(1, n)
    return torch.stack(fed)[:n], top[:n]
