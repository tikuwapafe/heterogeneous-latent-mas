#!/usr/bin/env python
"""rollout が潰れるのはモデルの傾向か(モデル比較)

VW と同じ latent rollout(最終層の状態を、入力埋め込みの平均ノルムに大きさを揃えて
次の入力に戻す)を、同じ問題・同じプロンプトでモデルごとに回し、問題の間の
cos・変わる%・PR を層と step ごとに出す。judger は回さない。

あわせて、Thinking の書き出しが似る仮説の確認として、プロンプトの最後での次のトークンの
予測(top-1 が問題をまたいで同じか、エントロピー)と、tie_word_embeddings も出す。

指標の定義は repro/similarity_check.py と同じ:
  変わる% = 100 * Σ||x_i - x̄||² / Σ||x_i||²
  PR      = (Σλ)² / Σλ²(λ は平均を引いた X の特異値の 2 乗。上限は問題数)

使い方(1 モデル = 1 GPU で並列に回せる。結果は --out の下にモデルごとに保存され、
回すたびに --out の全モデルをまとめた report.txt を作り直す):

  CUDA_VISIBLE_DEVICES=0 python rollout_collapse.py --model Qwen/Qwen3-VL-2B-Thinking --out analysis/rollout_collapse
  CUDA_VISIBLE_DEVICES=1 python rollout_collapse.py --model Qwen/Qwen3-VL-2B-Instruct --out analysis/rollout_collapse
  CUDA_VISIBLE_DEVICES=2 python rollout_collapse.py --model HuggingFaceTB/SmolVLM2-2.2B-Instruct --out analysis/rollout_collapse
  CUDA_VISIBLE_DEVICES=3 python rollout_collapse.py --model Qwen/Qwen3-VL-4B-Thinking --out analysis/rollout_collapse

  # まとめだけ作り直す
  python rollout_collapse.py --report_only --out analysis/rollout_collapse

動作確認(数問・短い rollout):
  CUDA_VISIBLE_DEVICES=0 python rollout_collapse.py --model Qwen/Qwen3-VL-2B-Thinking --n 4 --steps 32 --out analysis/rollout_collapse_test

注意:
- 1 問ずつ回す(バッチにしない。padding の問題を避けるため)
- プロンプトの既定は LatentMAS 風の planner の文面。VW の planner の文面と同じにしたいときは
  --prompt_file に {question} を含む文面を書いたファイルを渡す。文面が違うと、既存の probe
  (similarity_check の qwen rollout L8 step0 0.12% など)と数値は一致しない。モデルの間の比較は
  同じ文面どうしなので成り立つ
- 画像は入れない(テキストだけ)。VW の rollout は白い画像つきのプロンプトなので、その点も既存の
  probe とは違う
"""
import argparse
import glob
import json
import math
import os
import random
import re
import sys
import time

import torch

DEFAULT_PROMPT = (
    "You are a Planner Agent. Given an input question, design a clear, step-by-step plan "
    "for how to solve the question.\n\n"
    "Question: {question}\n\n"
    "Your outline of how to solve the question:"
)

DEFAULT_SAVE_STEPS = [0, 1, 16, 128, 1024]
DEFAULT_LAYER_FRACS = [0.0, 0.29, 0.5, 1.0]


# ---------------------------------------------------------------- モデルまわり

def load_model(name, dtype, device):
    from transformers import AutoProcessor, AutoModelForImageTextToText
    proc = AutoProcessor.from_pretrained(name)
    try:
        model = AutoModelForImageTextToText.from_pretrained(name, dtype=dtype)
    except TypeError:
        model = AutoModelForImageTextToText.from_pretrained(name, torch_dtype=dtype)
    model.to(device).eval()
    return proc, model


def get_lm(model):
    """デコーダ本体(.layers を持つもの)を探す。Qwen3-VL は model.language_model、
    SmolVLM2(Idefics3)は model.text_model。"""
    for path in ["model.language_model", "language_model", "model.text_model", "text_model", "model"]:
        obj = model
        ok = True
        for p in path.split("."):
            if hasattr(obj, p):
                obj = getattr(obj, p)
            else:
                ok = False
                break
        if ok and hasattr(obj, "layers"):
            return obj, path
    raise RuntimeError("デコーダ本体が見つからない")


def tie_info(model, lm):
    cfg = model.config
    tie = getattr(cfg, "tie_word_embeddings", None)
    tc = getattr(cfg, "text_config", None)
    tie_text = getattr(tc, "tie_word_embeddings", None) if tc is not None else None
    win = lm.get_input_embeddings().weight
    wout = model.get_output_embeddings().weight
    same_ptr = win.data_ptr() == wout.data_ptr()
    same_val = bool(win.shape == wout.shape and torch.equal(win, wout))
    return {"config.tie_word_embeddings": tie, "text_config.tie_word_embeddings": tie_text,
            "同じテンソル": same_ptr, "値が同じ": same_val}


def build_prompt(proc, template, question):
    text = template.format(question=question)
    messages = [{"role": "user", "content": [{"type": "text", "text": text}]}]
    try:
        s = proc.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    except Exception:
        messages = [{"role": "user", "content": text}]
        s = proc.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    return s


def tokenize_with_span(tok, s, question):
    enc = tok(s, return_offsets_mapping=True, add_special_tokens=False, return_tensors="pt")
    ids = enc["input_ids"]
    offs = enc["offset_mapping"][0].tolist()
    cs = s.find(question)
    ce = cs + len(question)
    span = [i for i, (a, b) in enumerate(offs) if cs >= 0 and b > cs and a < ce]
    return ids, span


@torch.no_grad()
def rollout_one(lm, ids, span, layers, save_steps, target_norm, device):
    """1 問の latent rollout。返り値は {key: [d] の float32 テンソル}。

    step 0 = プロンプトの最後のトークン。step t(t>=1)= t 回目に戻した入力を処理した位置。
    layers の番号は hidden_states の番号(0 = 入力埋め込み、l = l 層目の出力)。
    'final' は最後の norm の後(rollout で戻す元の状態)。"""
    emb = lm.get_input_embeddings()
    ids = ids.to(device)
    x0 = emb(ids)
    out = lm(inputs_embeds=x0, use_cache=True, output_hidden_states=True)
    rec = {}
    hs = out.hidden_states
    for l in layers:
        rec[f"step0 L{l}"] = hs[l][0, -1].float().cpu()
        if span:
            rec[f"question L{l} mean"] = hs[l][0, span].float().mean(0).cpu()
            rec[f"question L{l} last"] = hs[l][0, span[-1]].float().cpu()
    rec["step0 final"] = out.last_hidden_state[0, -1].float().cpu()
    past = out.past_key_values
    h = out.last_hidden_state[:, -1:, :]
    fed_sum = None
    T = max(save_steps)
    for t in range(1, T + 1):
        x = h.float()
        x = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6) * target_norm
        fed_sum = x[0, 0] if fed_sum is None else fed_sum + x[0, 0]
        want = t in save_steps
        o = lm(inputs_embeds=x.to(x0.dtype), past_key_values=past, use_cache=True,
               output_hidden_states=want)
        past = o.past_key_values
        h = o.last_hidden_state[:, -1:, :]
        if want:
            for l in layers:
                rec[f"step{t} L{l}"] = o.hidden_states[l][0, -1].float().cpu()
            rec[f"step{t} final"] = o.last_hidden_state[0, -1].float().cpu()
            rec[f"latents mean(1..{t})"] = (fed_sum / t).float().cpu()
    return rec, out


# ---------------------------------------------------------------- 指標

def stats(X):
    X = X.double()
    n = X.shape[0]
    norms = X.norm(dim=1)
    Xn = X / norms.clamp_min(1e-12)[:, None]
    C = Xn @ Xn.T
    mask = ~torch.eye(n, dtype=torch.bool)
    off = C[mask]
    mu = X.mean(0)
    diff = (((X - mu) ** 2).sum() / (X ** 2).sum()).item() * 100
    s = torch.linalg.svdvals(X - mu)
    lam = s ** 2
    pr = (lam.sum() ** 2 / (lam ** 2).sum()).item() if lam.sum() > 0 else 0.0
    return {"n": n, "cos平均": off.mean().item(), "cos最小": off.min().item(),
            "変わる%": diff, "PR": pr, "ノルム": norms.mean().item()}


def key_order(k):
    m = re.match(r"(question|step)(\d*) ?(L(\d+)|final)?", k)
    kind = 0 if k.startswith("question") else (2 if k.startswith("latents") else 1)
    step = int(m.group(2)) if m and m.group(2) else (int(re.findall(r"\d+", k)[-1]) if kind == 2 else -1)
    layer = 10 ** 6 if (k.endswith("final")) else (int(m.group(4)) if m and m.group(4) else -1)
    return (kind, step, layer, k)


# ---------------------------------------------------------------- 本体

def model_tag(name):
    return name.rstrip("/").split("/")[-1]


def run_model(args):
    tag = model_tag(args.model)
    odir = os.path.join(args.out, tag)
    os.makedirs(odir, exist_ok=True)
    if os.path.exists(os.path.join(odir, "stats.json")) and not args.overwrite:
        print(f"[skip] {odir}/stats.json がある(--overwrite で回し直す)")
        return
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    device = args.device
    template = DEFAULT_PROMPT
    if args.prompt_file:
        template = open(args.prompt_file).read()
        assert "{question}" in template, "--prompt_file に {question} がない"

    questions = load_questions(args)
    print(f"[load] {args.model}({args.dtype})")
    proc, model = load_model(args.model, dtype, device)
    lm, path = get_lm(model)
    tok = proc.tokenizer
    n_layers = len(lm.layers)
    if args.layers:
        layers = [int(v) for v in args.layers.split(",")]
    else:
        # 最後の層は n_layers - 1(norm の前)。norm の後は 'final' で別に記録する
        # (transformers の版によって hidden_states[n_layers] が norm の前か後かが違うため使わない)
        layers = sorted(set(min(int(round(f * n_layers)), n_layers - 1) for f in DEFAULT_LAYER_FRACS))
    save_steps = sorted(set([0] + [int(v) for v in args.save_steps.split(",") if int(v) <= args.steps] + [args.steps]))
    target_norm = lm.get_input_embeddings().weight.float().norm(dim=-1).mean().item()
    info = {"model": args.model, "lm_path": path, "n_layers": n_layers, "layers": layers,
            "save_steps": save_steps, "target_norm": target_norm, "dtype": args.dtype,
            "prompt": template, "tie": tie_info(model, lm), "n": len(questions)}
    print(json.dumps(info, ensure_ascii=False, indent=1))

    lm_head = model.get_output_embeddings()
    recs = {}
    nexttok = []
    t0 = time.time()
    for i, q in enumerate(questions):
        s = build_prompt(proc, template, q)
        ids, span = tokenize_with_span(tok, s, q)
        if i == 0:
            print("---- 1 問目のプロンプト ----\n" + s + "\n---- 問題文のトークン数:", len(span), "/ 全体", ids.shape[1])
        if not span:
            print(f"[warn] {i}: 問題文の位置が見つからない")
        rec, out = rollout_one(lm, ids, span, layers, save_steps, target_norm, device)
        logits = lm_head(out.last_hidden_state[:, -1]).float()[0]
        p = torch.softmax(logits, -1)
        ent = -(p * torch.log2(p.clamp_min(1e-30))).sum().item()
        top = torch.topk(p, 5)
        nexttok.append({"i": i, "top1": tok.decode([top.indices[0].item()]),
                        "top1_p": top.values[0].item(), "entropy_bits": ent,
                        "top5": [tok.decode([j]) for j in top.indices.tolist()]})
        for k, v in rec.items():
            recs.setdefault(k, []).append(v)
        del out
        if (i + 1) % 10 == 0 or i == 0:
            el = time.time() - t0
            print(f"[{i+1}/{len(questions)}] {el/60:.1f} 分(1 問 {el/(i+1):.1f} 秒)", flush=True)

    X = {k: torch.stack(v) for k, v in recs.items()}
    st = {k: stats(v) for k, v in X.items()}
    from collections import Counter
    c = Counter(r["top1"] for r in nexttok)
    nt = {"top1 の最頻": c.most_common(5), "最頻の top1 の割合": c.most_common(1)[0][1] / len(nexttok),
          "top1 の種類の数": len(c), "平均エントロピー(bit)": sum(r["entropy_bits"] for r in nexttok) / len(nexttok),
          "平均 top1 確率": sum(r["top1_p"] for r in nexttok) / len(nexttok)}
    torch.save({k: v.half() for k, v in X.items()}, os.path.join(odir, "states.pt"))
    with open(os.path.join(odir, "nexttok.jsonl"), "w") as f:
        for r in nexttok:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(odir, "stats.json"), "w") as f:
        json.dump({"info": info, "stats": st, "nexttok": nt}, f, ensure_ascii=False, indent=1)
    print(f"[done] {odir}({(time.time()-t0)/60:.1f} 分)")


def load_questions(args):
    if args.questions_file:
        qs = []
        with open(args.questions_file) as f:
            for line in f:
                line = line.strip()
                if line:
                    d = json.loads(line)
                    qs.append(d.get("question") or d.get("text"))
    else:
        from datasets import load_dataset
        ds = load_dataset("openai/gsm8k", "main", split="test")
        qs = [ds[i]["question"] for i in range(min(args.n, len(ds)))]
    return qs[: args.n]


def report(out):
    rows = []
    for p in sorted(glob.glob(os.path.join(out, "*", "stats.json"))):
        d = json.load(open(p))
        rows.append((os.path.basename(os.path.dirname(p)), d))
    if not rows:
        print("stats.json がない")
        return
    lines = []
    lines.append("# rollout が潰れるのはモデルの傾向か")
    lines.append("")
    lines.append("## モデルの情報")
    for tag, d in rows:
        inf = d["info"]
        lines.append(f"- {tag}: 層 {inf['n_layers']}、記録した層 {inf['layers']}、step {inf['save_steps']}、"
                     f"n = {inf['n']}、戻すノルム {inf['target_norm']:.3f}、tie {inf['tie']}")
    lines.append("")
    lines.append("## プロンプトの最後での次のトークン(Thinking の書き出しの仮説)")
    for tag, d in rows:
        nt = d["nexttok"]
        lines.append(f"- {tag}: 最頻の top1 の割合 {nt['最頻の top1 の割合']:.2f}(種類 {nt['top1 の種類の数']})、"
                     f"平均 top1 確率 {nt['平均 top1 確率']:.3f}、平均エントロピー {nt['平均エントロピー(bit)']:.2f} bit、"
                     f"最頻 {nt['top1 の最頻']}")
    lines.append("")
    lines.append("## 問題の間の違い(層は hidden_states の番号。0 = 入力埋め込み、final = 最後の norm の後)")
    hdr = f"{'model':28s} {'key':26s} {'n':>4s} {'cos平均':>9s} {'cos最小':>9s} {'変わる%':>9s} {'PR':>7s} {'ノルム':>9s}"
    lines.append("```")
    lines.append(hdr)
    for tag, d in rows:
        for k in sorted(d["stats"], key=key_order):
            s = d["stats"][k]
            lines.append(f"{tag[:28]:28s} {k[:26]:26s} {s['n']:4d} {s['cos平均']:9.5f} {s['cos最小']:9.5f} "
                         f"{s['変わる%']:9.4f} {s['PR']:7.2f} {s['ノルム']:9.3f}")
        lines.append("")
    lines.append("```")
    txt = "\n".join(lines)
    with open(os.path.join(out, "report.txt"), "w") as f:
        f.write(txt + "\n")
    print(txt)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=100, help="問題数(GSM8K test の先頭から)。PR の上限になる")
    ap.add_argument("--steps", type=int, default=1024, help="rollout の長さ(VW の既定は 1024)")
    ap.add_argument("--save_steps", default=",".join(map(str, DEFAULT_SAVE_STEPS)))
    ap.add_argument("--layers", default="", help="記録する層(hidden_states の番号、カンマ区切り)。空なら 0・深さの 29%%・50%%・最後の 1 つ前(Qwen 2B なら 0,8,14,27)")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--prompt_file", default="")
    ap.add_argument("--questions_file", default="", help="jsonl({\"question\": ...})。空なら GSM8K test")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--report_only", action="store_true")
    args = ap.parse_args()
    if not args.report_only:
        assert args.model, "--model が要る"
        torch.manual_seed(0)
        run_model(args)
    report(args.out)


if __name__ == "__main__":
    main()
