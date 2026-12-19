#!/usr/bin/env python
"""Calibrated regime を、学習なしの通り道で受け手に解かせる(noq_hidden.py の Calibrated 版。12/9 夜に --image_pos・--image_layout・--image_wh を追加)

送り手の非公開情報 = 対応表(calibrated_pilot.py と同じデータ)。問題(対象の文字列と 4 つの選択肢)は
受け手にテキストで見せる。表のトークンの表現を、次の通り道で受け手に渡す:

  --path image_emb     表の各トークンの入力埋め込み(0 層目)を、受け手の白い画像の枠(0 層目)に置き換えて入れる
  --path layer         表の各トークンの第 l 層(--layer、既定 8)の hidden state を、受け手の第 l 層の同じ位置に
                       差し込む(activation patching)。受け手の入力では表の位置を穴埋めのトークン(--filler)にする。
                       位置は calibrated_pilot.py の text 条件とまったく同じ
  --path image_hidden  第 l 層の hidden state を、大きさだけ入力の埋め込みの平均ノルムに揃えて画像の枠に入れる
                       (VW と同じ揃え方。0 層目に別の層の表現を入れる陰性対照)

条件(--conds、既定 self,wrong,zero):
  self   自分の表
  wrong  同じ n の別の問題の表(calibrated_pilot.py の wrong と同じ。対象の文字列が表にない)
  zero   何も渡さない(image_* は白い画像だけ、layer は穴埋めのトークンだけで差し込みなし)

送り手の表現:calibrated_pilot.py の text(self・zero)/ wrong 条件のプロンプトを 1 回通したときの、表の部分の
トークン。causal なので、表の位置の状態は後ろにある問題文の影響を受けない(送り手は問題を見ていないのと同じ)。

採点:calibrated_pilot.py の logprob と同じ(思考を空で閉じ、「Answer:」の直後の A〜D の確率を 4 つの中で正規化)。
preds.jsonl の形も同じ(path・layer・画像の枠などの欄を足してある)。

画像の枠:Qwen3-VL は 32px 四方で 1 枠(patch 16 × merge 2)。--image_size 0(既定)なら、実行する全問の表の
トークン数の最大に足りる一番小さい正方形(32 の倍数、256px 以上)を 1 つ決め、全問で同じ大きさを使う
(n によって画像の大きさ・枠の並びが変わらないように)。表のトークンは枠の先頭から行ごとに置き、残りの枠は
白い画像のまま。generate と同じく inputs_embeds で渡し pixel_values は渡さない(DeepStack は通らない。VW と同じ)。
位置(M-RoPE)は input_ids と image_grid_thw から get_rope_index で計算して position_ids で渡す。

画像の入口で組の結びつきが失われる原因を切り分ける引数(12/9 夜に追加):
  --image_pos seq      枠に入れたまま、位置だけテキストと同じ連番にする(全体を 0, 1, 2, … にする)
  --image_layout row   表の 1 組(1 行)を画像の 1 行に置き、行の残りは白い画像のまま。画像の大きさは既定で
                       幅 = 1 組の最大のトークン数、高さ = 組の数の最大(全 n で同じ大きさ)

最初の問題で自己点検をする(--no_selfcheck で省く):
  image_*:text の 1 問を input_ids と inputs_embeds + position_ids の 2 通りで通し、4 択の確率が一致するか
          (位置の渡し方の確認)。白い画像だけの入力を pixel_values ありと埋め込みだけで比べた差も出す(DeepStack の分)
  layer  :表から最後までの全位置に text の第 l 層の状態を差し込むと、text と同じ確率になるか(フックの位置の確認)

使い方(リポジトリ直下で):
  python calibrated_paths.py --count_only --data data/calibrated/main.jsonl     # 表のトークン数と必要な枠(GPU なし)
  CUDA_VISIBLE_DEVICES=1 python calibrated_paths.py --path image_emb --data data/calibrated/main.jsonl \\
      --out analysis/calibrated_paths/img_emb
  CUDA_VISIBLE_DEVICES=2 python calibrated_paths.py --path layer --layer 8 --data data/calibrated/main.jsonl \\
      --out analysis/calibrated_paths/layer8
  python calibrated_paths.py --out analysis/calibrated_paths/img_emb --summary_only
"""
import argparse
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import calibrated_pilot as cp  # noqa: E402  (プロンプト・close_thinking・wilson を同じものにする)

PX = 32
INTRO = ("You are given a private lookup table. Each line maps a source string to a target string.\n\n"
         "Table:\n")
COND_ORDER = ["self", "wrong", "zero"]


# ---------------------------------------------------------------- 共通

def char_span_tokens(offsets, start, end):
    """文字の範囲 [start, end) と重なるトークンの番号(連続していることを確かめる)。noq_hidden.py と同じ"""
    idx = [i for i, (s, e) in enumerate(offsets) if e > s and s < end and e > start]
    if not idx:
        raise RuntimeError("no token overlaps the character span")
    if idx != list(range(idx[0], idx[-1] + 1)):
        raise RuntimeError("tokens overlapping the span are not contiguous")
    return idx


def select_items(items, only_n, limit):
    if only_n:
        keep = {int(v) for v in only_n.split(",")}
        items = [it for it in items if it["n_pairs"] in keep]
    if limit:
        cnt, sel = Counter(), []
        for it in items:
            if cnt[it["n_pairs"]] < limit:
                sel.append(it)
                cnt[it["n_pairs"]] += 1
        items = sel
    return items


def sender_prompt(proc, it, cond, id2item, thinking):
    """送り手のプロンプト(= calibrated_pilot.py の text / wrong 条件と同じ文字列)と、渡す表"""
    src = "wrong" if cond == "wrong" else "text"
    tab = id2item[it["wrong_from"]]["table"] if src == "wrong" else it["table"]
    return cp.close_thinking(cp.chat(proc, cp.user_prompt(it, src, id2item)), thinking), tab


def table_span(tok, s, tab):
    """プロンプト s を calibrated_pilot.py と同じく tokenize し、表の部分のトークンの番号を返す"""
    t = cp.table_text(tab)
    key = "Table:\n" + t
    i = s.find(key)
    if i < 0 or s.find(key, i + 1) >= 0:
        raise RuntimeError("table text not found exactly once in the prompt")
    a = i + len("Table:\n")
    enc = tok(s, add_special_tokens=False, return_offsets_mapping=True)
    return enc["input_ids"], char_span_tokens(enc["offset_mapping"], a, a + len(t))


def table_lines(tok, s, tab):
    """table_span と同じトークンについて、各トークンが表の何行目(何組目)かを返す。
    行の範囲は「行の先頭の文字 〜 次の行の先頭の文字の手前」(行末の改行はその行に入る)。
    トークンの最初の文字がどの行にあるかで決める"""
    import bisect
    t = cp.table_text(tab)
    a = s.find("Table:\n" + t) + len("Table:\n")
    ids, span = table_span(tok, s, tab)
    offs = tok(s, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    starts = [a] + [a + j + 1 for j, ch in enumerate(t) if ch == "\n"]
    line_of = [max(0, bisect.bisect_right(starts, offs[i][0]) - 1) for i in span]
    if len(starts) != len(tab) or line_of != sorted(line_of):
        raise RuntimeError("表の行の割り当てがおかしい")
    return ids, span, line_of


def resample(x, n):
    """VW の _resample_tokens と同じ線形補間(noq_hidden.py と同じ)"""
    import torch.nn.functional as F
    y = F.interpolate(x.float().t().unsqueeze(0), size=n, mode="linear", align_corners=False)
    return y[0].t().to(dtype=x.dtype)


# ---------------------------------------------------------------- 集計

def summarize(out):
    rows = [json.loads(l) for l in open(os.path.join(out, "preds.jsonl")) if l.strip()]
    g = defaultdict(list)
    for r in rows:
        g[(r["cond"], r["n_pairs"])].append(r)
    r0 = rows[0]
    lines = [f"# {out}", "",
             f"モデル {r0.get('model')}、通り道 {r0.get('path')}、層 {r0.get('layer')}、"
             f"画像 {r0.get('image_size')}px({r0.get('image_slots')} 枠、fit {r0.get('image_fit')}、"
             f"並べ方 {r0.get('image_layout')}、位置 {r0.get('image_pos')})、採点 logprob", "",
             f"{'cond':6s} {'n':>3s} {'問題':>4s} {'正答率':>7s} {'95%区間':>15s} {'p(正解)':>8s} {'bit':>6s} "
             f"{'表のトークン':>8s}  予測の分布"]
    key = lambda x: (COND_ORDER.index(x[0]) if x[0] in COND_ORDER else 9, x[1])
    for (cond, n) in sorted(g, key=key):
        rs = g[(cond, n)]
        k = sum(r["correct"] for r in rs)
        lo, hi = cp.wilson(k, len(rs))
        pc = [r["p_correct"] for r in rs]
        bits = 2 + sum(math.log2(max(p, 1e-12)) for p in pc) / len(pc)
        nt = [r["n_table_tokens"] for r in rs if r.get("n_table_tokens")]
        nts = f"{sum(nt)/len(nt):8.0f}" if nt else f"{'-':>8s}"
        dist = Counter(r["pred"] for r in rs)
        dist_s = " ".join(f"{L}:{dist.get(L, 0)}" for L in cp.LETTERS)
        lines.append(f"{cond:6s} {n:3d} {len(rs):4d} {100*k/len(rs):6.1f}% [{100*lo:5.1f}, {100*hi:5.1f}] "
                     f"{sum(pc)/len(pc):8.3f} {bits:6.2f} {nts}  {dist_s}")
    lines += ["", "bit = 2 + 平均 log2 p(正解)。偶然 0、完全 2。外れに自信があると負"]
    txt = "\n".join(lines)
    with open(os.path.join(out, "summary.txt"), "w") as f:
        f.write(txt + "\n")
    print(txt)


# ---------------------------------------------------------------- 本体

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--path", choices=["image_emb", "layer", "image_hidden"])
    ap.add_argument("--model", default="Qwen/Qwen3-VL-2B-Thinking")
    ap.add_argument("--data", default="data/calibrated/main.jsonl")
    ap.add_argument("--out")
    ap.add_argument("--conds", default="self,wrong,zero")
    ap.add_argument("--layer", type=int, default=8, help="layer / image_hidden の層(hidden_states の番号)")
    ap.add_argument("--filler", default=".", help="layer で表の位置に入れる穴埋めのトークン(1 トークン)")
    ap.add_argument("--image_size", type=int, default=0, help="白い画像の一辺(0 = 全問の最大に足りる大きさを自動)")
    ap.add_argument("--image_fit", default="error", choices=["error", "truncate", "resample"],
                    help="表のトークンが枠より多いとき:止める / 先頭だけ / VW と同じ線形補間で枠の数に揃える"
                         "(resample は少ないときも枠の数に伸ばす)")
    ap.add_argument("--image_pos", default="mrope", choices=["mrope", "seq"],
                    help="mrope:画像の枠に普通の 2 次元の位置(既定)/ seq:位置だけテキストと同じ連番にする"
                         "(画像の枠のトークンも文字列のトークンと同じく 1 つずつ進む)")
    ap.add_argument("--image_layout", default="flat", choices=["flat", "row"],
                    help="flat:表のトークンを枠の先頭から行ごとに詰める(既定)/ row:表の 1 組(1 行)を画像の 1 行に置き、"
                         "行の残りは白い画像のまま")
    ap.add_argument("--image_wh", default="", help="画像の幅 x 高さ(例 384x2048)。指定すると --image_size より優先")
    ap.add_argument("--only_n", default="")
    ap.add_argument("--limit_per_n", type=int, default=0)
    ap.add_argument("--thinking", default="auto", choices=["auto", "yes", "no"])
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--count_only", action="store_true", help="表のトークン数と必要な枠だけ出す(GPU なし)")
    ap.add_argument("--summary_only", action="store_true")
    ap.add_argument("--no_selfcheck", action="store_true")
    args = ap.parse_args()

    if args.summary_only:
        summarize(args.out)
        return

    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(args.model)
    tok = proc.tokenizer
    thinking = ("thinking" in args.model.lower()) if args.thinking == "auto" else (args.thinking == "yes")

    all_items = [json.loads(l) for l in open(args.data) if l.strip()]
    id2item = {it["id"]: it for it in all_items}
    items = select_items(all_items, args.only_n, args.limit_per_n)
    conds = args.conds.split(",")
    for c in conds:
        if c not in COND_ORDER:
            sys.exit(f"--conds に知らない条件:{c}")
    if not cp.user_prompt(items[0], "text", id2item).startswith(INTRO):
        sys.exit("calibrated_pilot.py の文面が INTRO と違う。INTRO を合わせる")

    # 表のトークン数(送り手のプロンプトの中で数える。self は自分の表、wrong は donor の表)
    ntab = {}
    nline_max, pairs_max = 0, 0
    for it in items:
        for c in conds:
            if c == "zero" and args.path != "layer":
                continue
            s, tab = sender_prompt(proc, it, c, id2item, thinking)
            _, span_c, line_c = table_lines(tok, s, tab)
            ntab[(it["id"], c)] = len(span_c)
            nline_max = max(nline_max, max(Counter(line_c).values()))
            pairs_max = max(pairs_max, len(tab))
    n_max = max(ntab.values()) if ntab else 1
    side = args.image_size or max(256, PX * math.ceil(math.sqrt(n_max)))
    if args.image_wh:
        wh = tuple(int(v) for v in args.image_wh.lower().split("x"))
    elif args.image_layout == "row" and not args.image_size:
        # 1 組 = 1 行:幅は 1 組の最大のトークン数、高さは組の数の最大(どちらも 8 枠以上)
        wh = (PX * max(8, nline_max), PX * max(8, pairs_max))
    else:
        wh = (side, side)

    if args.count_only:
        by_n = defaultdict(list)
        for it in items:
            v = ntab.get((it["id"], "self"))
            if v is not None:
                by_n[it["n_pairs"]].append(v)
        print(f"{'n':>3s} {'問題':>4s} {'表のトークン 最小/平均/最大':>24s} {'足りる一辺':>8s} {'その枠':>6s}")
        for n in sorted(by_n):
            v = by_n[n]
            sd = max(256, PX * math.ceil(math.sqrt(max(v))))
            print(f"{n:3d} {len(v):4d} {min(v):8d} / {sum(v)/len(v):6.1f} / {max(v):5d} {sd:8d}px {(sd // PX) ** 2:6d}")
        print(f"\n全問(wrong の donor も含む)の最大 {n_max} トークン → 既定の画像 {side}px({(side // PX) ** 2} 枠のはず)")
        print("VW の既定 224px は 64 枠(256px に拡大される)")
        print(f"1 組(1 行)のトークンの最大 {nline_max}、組の数の最大 {pairs_max} → --image_layout row の既定の画像 "
              f"{PX * max(8, nline_max)}x{PX * max(8, pairs_max)}px")
        return

    if not args.out:
        sys.exit("--out が要る")
    if args.path is None:
        sys.exit("--path が要る")
    os.makedirs(args.out, exist_ok=True)
    lock = os.path.join(args.out, ".lock")
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        sys.exit(f"{lock} がある。別のプロセスが同じ --out に書いている可能性がある(違うなら消してやり直す)")
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    try:
        run(args, proc, tok, thinking, items, id2item, conds, ntab, wh, nline_max, pairs_max)
    finally:
        os.remove(lock)
    summarize(args.out)


def run(args, proc, tok, thinking, items, id2item, conds, ntab, wh, nline_max, pairs_max):
    from transformers import AutoModelForImageTextToText
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    try:
        model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=dtype)
    except TypeError:
        model = AutoModelForImageTextToText.from_pretrained(args.model, torch_dtype=dtype)
    model.to(args.device).eval()
    dev = torch.device(args.device)
    emb_layer = model.get_input_embeddings()

    cands = [tok(" " + L, add_special_tokens=False)["input_ids"] for L in cp.LETTERS]
    if not all(len(c) == 1 for c in cands):
        raise RuntimeError(f"選択肢の文字が 1 トークンでない:{cands}")
    cand_ids = [c[0] for c in cands]

    def p4_of(logits_last):
        lp = torch.log_softmax(logits_last.float(), -1)
        return torch.softmax(torch.stack([lp[c] for c in cand_ids]), -1).cpu().tolist()

    holders = [m for m in (model, getattr(model, "model", None)) if m is not None and hasattr(m, "rope_deltas")]
    core = next(m for m in (getattr(model, "model", None), model) if m is not None and hasattr(m, "get_rope_index"))

    def rope(ids, thw, am):
        for m in holders:
            m.rope_deltas = None
        return core.get_rope_index(ids, thw, None, am)[0]

    with torch.no_grad():
        n_hs = len(model(input_ids=torch.tensor([[tok("a")["input_ids"][0]]], device=dev),
                         output_hidden_states=True, use_cache=False, return_dict=True).hidden_states)
    n_layers = n_hs - 1
    if args.path in ("layer", "image_hidden") and not (1 <= args.layer < n_layers):
        raise RuntimeError(f"--layer は 1〜{n_layers - 1}(最後の hidden_states は norm の後の値になることがあるので使わない)")

    @torch.no_grad()
    def hidden_at(ids_list, span, layer):
        ids = torch.tensor([ids_list], device=dev)
        hs = model(input_ids=ids, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states
        return hs[layer][0]  # [L, H](全位置。呼び出し側で span を取る)

    # ---- layer:第 l 層の出力を書き換えるフック(受け手の forward のときだけ有効)
    patch = {"on": False, "pos": None, "vecs": None}
    filler_id = None
    if args.path == "layer":
        fid = tok(args.filler, add_special_tokens=False)["input_ids"]
        if len(fid) != 1:
            raise RuntimeError(f"--filler は 1 トークンにする(got {fid})")
        filler_id = fid[0]
        cands_l = [(name, mod) for name, mod in model.named_modules()
                   if isinstance(mod, torch.nn.ModuleList) and name.endswith("layers")
                   and "visual" not in name and "vision" not in name and len(mod) == n_layers]
        if len(cands_l) != 1:
            raise RuntimeError(f"テキストの decoder の層が 1 つに決まらない:{[c[0] for c in cands_l]}")
        lname, layers = cands_l[0]
        print(f"[paths] {lname}[{args.layer - 1}] の出力(= hidden_states[{args.layer}])を書き換える。"
              f"穴埋め {args.filler!r}", flush=True)

        def _hook(module, inputs, output):
            if not patch["on"]:
                return output
            hs = output[0] if isinstance(output, tuple) else output
            hs[0, patch["pos"]] = patch["vecs"].to(device=hs.device, dtype=hs.dtype)
            return output

        layers[args.layer - 1].register_forward_hook(_hook)

    @torch.no_grad()
    def forward_layer(ids_list, span, vecs, patch_pos=None):
        ids = torch.tensor([ids_list], device=dev)
        ids[0, span] = filler_id
        if vecs is not None:
            patch.update(on=True, pos=torch.tensor(patch_pos if patch_pos is not None else span, device=dev),
                         vecs=vecs)
        try:
            out = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, return_dict=True)
        finally:
            patch.update(on=False, pos=None, vecs=None)
        return p4_of(out.logits[0, -1])

    # ---- image_*:白い画像の枠
    img = {}
    if args.path in ("image_emb", "image_hidden"):
        from PIL import Image
        pad_id = tok.convert_tokens_to_ids("<|image_pad|>")
        white = Image.new("RGB", wh, (255, 255, 255))
        emb_norm = emb_layer.weight.float().norm(dim=-1).mean().item()

        def image_inputs(it):
            msgs = [{"role": "user", "content": [{"type": "text", "text": INTRO}, {"type": "image"},
                                                  {"type": "text", "text": "\n\n" + cp.question_text(it)}]}]
            s = cp.close_thinking(proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False), thinking)
            enc = proc(text=[s], images=[white], return_tensors="pt")
            return s, {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in enc.items()}

        s0, enc0 = image_inputs(items[0])
        pos0 = (enc0["input_ids"][0] == pad_id).nonzero().flatten()
        with torch.no_grad():
            out0 = model(**enc0, output_hidden_states=True, use_cache=False, return_dict=True)
        _, gh, gw = [int(v) for v in enc0["image_grid_thw"][0].tolist()]
        rows, cols = gh // 2, gw // 2  # merge 2 × 2 の後の枠の行・列(枠は行ごとに並ぶ)
        if rows * cols != len(pos0):
            raise RuntimeError(f"枠の数 {len(pos0)} が行 {rows} × 列 {cols} と合わない")
        img.update(white_feats=out0.hidden_states[0][0, pos0].detach(), P=len(pos0), rows=rows, cols=cols,
                   p4_pixel=p4_of(out0.logits[0, -1]))
        print(f"[paths] 画像 {wh[0]}x{wh[1]}px:{img['P']} 枠(行 {rows} × 列 {cols})、fit {args.image_fit}、"
              f"並べ方 {args.image_layout}、位置 {args.image_pos}、表のトークンの最大 {max(ntab.values())}、"
              f"1 組の最大 {nline_max}、組の数の最大 {pairs_max}", flush=True)
        print("[paths] 受け手の入力(1 問目):\n" +
              s0.replace("<|image_pad|>", f"<|image_pad|>×{img['P']}", 1), flush=True)
        if args.image_layout == "row":
            if args.image_fit != "error":
                raise RuntimeError("--image_layout row は --image_fit error だけ")
            if rows < pairs_max or cols < nline_max:
                raise RuntimeError(f"1 組 1 行に入らない:行 {rows} < 組 {pairs_max} か、列 {cols} < 1 組のトークン {nline_max}。"
                                   "--image_wh を大きくする")
        elif max(ntab.values()) > img["P"] and args.image_fit == "error":
            raise RuntimeError(f"表のトークン(最大 {max(ntab.values())})が枠({img['P']})に入らない。"
                               "--image_size を大きくするか --image_fit を変える")

        def row_slots(line_of):
            """1 組 = 1 行:r 行目の組の j 番目のトークン → 枠の番号 r × 列 + j"""
            slots, j, prev = [], 0, None
            for r in line_of:
                j = j + 1 if r == prev else 0
                prev = r
                slots.append(r * img["cols"] + j)
            return slots

        @torch.no_grad()
        def forward_image(it, vecs, line_of=None):
            _, enc = image_inputs(it)
            ids, am, thw = enc["input_ids"], enc["attention_mask"], enc["image_grid_thw"]
            pos = (ids[0] == pad_id).nonzero().flatten()
            if len(pos) != img["P"]:
                raise RuntimeError(f"枠の数が変わった:{len(pos)} vs {img['P']}")
            emb = emb_layer(ids).clone()
            emb[0, pos] = img["white_feats"].to(emb.dtype)
            k = 0
            if vecs is not None:
                v = vecs.to(device=dev, dtype=emb.dtype)
                if args.image_layout == "row":
                    slots = torch.tensor(row_slots(line_of), device=dev)
                else:
                    if args.image_fit == "resample":
                        v = resample(v, img["P"])
                    elif v.shape[0] > img["P"]:
                        if args.image_fit == "error":
                            raise RuntimeError(f"{v.shape[0]} 個が {img['P']} 枠に入らない")
                        v = v[: img["P"]]
                    slots = torch.arange(v.shape[0], device=dev)
                k = v.shape[0]
                emb[0, pos[slots]] = v
            if args.image_pos == "seq":
                L = ids.shape[1]
                pid = torch.arange(L, device=dev).view(1, 1, L).expand(3, 1, L)
            else:
                pid = rope(ids, thw, am)
            out = model(inputs_embeds=emb, attention_mask=am, position_ids=pid, use_cache=False, return_dict=True)
            return p4_of(out.logits[0, -1]), k

    # ---- 自己点検
    if not args.no_selfcheck:
        it = items[0]
        s, tab = sender_prompt(proc, it, "self", id2item, thinking)
        ids_list, span = table_span(tok, s, tab)
        ids = torch.tensor([ids_list], device=dev)
        with torch.no_grad():
            p_text = p4_of(model(input_ids=ids, use_cache=False, return_dict=True).logits[0, -1])
        print(f"[selfcheck] text(input_ids)の 4 択の確率 {[round(p, 4) for p in p_text]}(正解 {it['answer']})")
        if args.path in ("image_emb", "image_hidden"):
            am = torch.ones_like(ids)
            with torch.no_grad():
                p_emb = p4_of(model(inputs_embeds=emb_layer(ids), attention_mask=am, position_ids=rope(ids, None, am),
                                    use_cache=False, return_dict=True).logits[0, -1])
            d = max(abs(a - b) for a, b in zip(p_text, p_emb))
            print(f"[selfcheck] inputs_embeds + position_ids との差 {d:.2e}(0 に近いはず)")
            if d > 0.02:
                raise RuntimeError("inputs_embeds の経路が input_ids と一致しない。位置の渡し方を確かめる")
            p_white, _ = forward_image(it, None)
            d2 = max(abs(a - b) for a, b in zip(img["p4_pixel"], p_white))
            print(f"[selfcheck] 白い画像だけ:pixel_values あり {[round(p, 3) for p in img['p4_pixel']]}、"
                  f"埋め込みだけ {[round(p, 3) for p in p_white]}(差 {d2:.3f}。DeepStack の分なので 0 でなくてよい)")
        if args.path == "layer":
            hs = hidden_at(ids_list, span, args.layer)
            tail = list(range(span[0], len(ids_list)))
            p_full = forward_layer(ids_list, span, hs[tail], patch_pos=tail)
            d = max(abs(a - b) for a, b in zip(p_text, p_full))
            print(f"[selfcheck] 表から最後までの全位置に text の第 {args.layer} 層を差し込んだときの差 {d:.2e}(0 に近いはず)")
            if d > 0.02:
                raise RuntimeError("フックの位置か層の番号がずれている")

    # ---- 本番
    path = os.path.join(args.out, "preds.jsonl")
    done = set()
    if os.path.exists(path):
        for l in open(path):
            if l.strip():
                r = json.loads(l)
                done.add((r["id"], r["cond"]))
    todo = [(it, c) for c in conds for it in items if (it["id"], c) not in done]
    print(f"[paths] 通り道 {args.path}、残り {len(todo)}(済み {len(done)})", flush=True)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump({**vars(args), "image_wh_used": list(wh) if img else None, "image_slots": img.get("P"),
                   "image_rows": img.get("rows"), "image_cols": img.get("cols")},
                  f, ensure_ascii=False, indent=1)

    t0 = time.time()
    with open(path, "a") as f:
        for i, (it, c) in enumerate(todo):
            s, tab = sender_prompt(proc, it, c, id2item, thinking)
            ids_list, span, line_of = table_lines(tok, s, tab)
            k = None
            if args.path == "layer":
                vecs = None if c == "zero" else hidden_at(ids_list, span, args.layer)[span]
                p4 = forward_layer(ids_list, span, vecs)
            else:
                if c == "zero":
                    vecs = None
                elif args.path == "image_emb":
                    with torch.no_grad():
                        vecs = emb_layer(torch.tensor([ids_list], device=dev))[0, span]
                else:
                    h = hidden_at(ids_list, span, args.layer)[span].float()
                    vecs = h / h.norm(dim=-1, keepdim=True).clamp_min(1e-6) * emb_norm
                p4, k = forward_image(it, vecs, line_of)
            pred = cp.LETTERS[max(range(4), key=lambda j: p4[j])]
            rec = {"id": it["id"], "cond": c, "n_pairs": it["n_pairs"], "answer": it["answer"],
                   "model": args.model, "mode": "logprob", "path": args.path,
                   "layer": args.layer if args.path != "image_emb" else 0,
                   "p4": p4, "p_correct": p4[cp.LETTERS.index(it["answer"])], "pred": pred,
                   "think_done": None, "correct": int(pred == it["answer"]),
                   "n_table_tokens": 0 if c == "zero" else len(span), "n_placed": k,
                   "image_size": (f"{wh[0]}x{wh[1]}" if img else None), "image_slots": img.get("P"),
                   "image_fit": args.image_fit if img else None,
                   "image_layout": args.image_layout if img else None, "image_pos": args.image_pos if img else None}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if (i + 1) % 20 == 0 or i == 0:
                el = time.time() - t0
                print(f"[{i + 1}/{len(todo)}] {el / 60:.1f} 分(1 問 {el / (i + 1):.2f} 秒)", flush=True)


if __name__ == "__main__":
    main()
