#!/usr/bin/env python
"""アンカー文のうち、codec の学習とアライメントに使われた文を、学習の乱数を再現して特定する (GPU 不要)。

学習 (train_vision_latent_mas_codec_new.py) では:
  random.seed(--seed) のあと、各 step で random.sample(anchor_texts, k=batch) を 1 回呼ぶ (400 step × 2 文)。
  random.sample の結果は母集団の長さと k だけで決まるので、random.sample(range(n), k) で同じ位置を再現できる。
  ただし、seed から学習ループまでの間に、別のところで Python の random が使われていると再現はずれる。
  --verify で、実際の学習スクリプトを数 step だけ動かして、最初の数 batch が一致するかを確かめられる (GPU を使う)。

アライメント (ridge) のアンカーは、マージスクリプト (merge_vision_codec_checkpoints.py、2B・4B ペアで使用) では
  rng = random.Random(--vision_codec_align_seed); idx = list(range(n)); rng.shuffle(idx); sel = sorted(idx[:300])
  で選ばれる (--align_rule merge_script、既定)。ログの "[merge] Shuffled+sampled anchors: 300/3000 (seed=42)" と対応する。
  学習スクリプトの main で当てはめる場合の選び方は --align_rule train_script。

使い方:
  python repro/anchor_usage.py --anchors <学習に使ったアンカー文のファイル> --train_seeds 42 --align_n 300
  # 出力: analysis/codec_transfer/texts.jsonl (group = heldout / align / train) と、件数の表示
"""
import argparse
import json
import os
import random
import shlex
import sys

ROOT = os.getcwd()
sys.path.insert(0, ROOT)


def load_anchors(path):
    import train_vision_latent_mas_codec_new as T  # 学習と同じ読み込み方を使う
    texts = T._load_anchor_texts(path)
    default = T._load_anchor_texts("")
    return texts, (texts == default)


def train_used(n, seed, steps, bs):
    """学習で使われた位置。step ごとの batch も返す (verify 用)。"""
    rng = random.Random()
    rng.seed(seed)  # random.seed(seed) と同じ状態
    batches = [rng.sample(range(n), k=min(bs, n)) for _ in range(steps)]
    return sorted({i for b in batches for i in b}), batches


def align_used(n, seed, k, rule):
    if rule == "none" or k <= 0:
        return []
    if rule == "all" or k >= n:
        return list(range(n))
    if rule == "merge_script":
        rng = random.Random(int(seed))
        idx = list(range(n))
        rng.shuffle(idx)
        return sorted(idx[:k])
    if rule == "train_script":
        return sorted(random.Random(int(seed) + 314159).sample(range(n), k=k))
    raise ValueError(rule)


def verify(anchors_path, model_name, train_flags, n_steps, expect_batches):
    """学習スクリプトを n_steps だけ動かし、random.sample で選ばれた位置を記録して、再現と比べる。"""
    import train_vision_latent_mas_codec_new as T
    texts = T._load_anchor_texts(anchors_path)
    pos = {}
    for i, t in enumerate(texts):
        pos.setdefault(t, i)
    if len(pos) != len(texts):
        print(f"[verify][注意] 同じ文が {len(texts) - len(pos)} 個重複しています。重複した文の位置は最初のものとして比べます")
    got = []
    orig = random.sample

    def logged(pop, k, *a, **kw):
        out = orig(pop, k, *a, **kw)
        if isinstance(pop, list) and len(pop) == len(texts) and all(isinstance(x, str) and x in pos for x in out):
            got.append([pos[x] for x in out])
        return out

    random.sample = logged
    argv = sys.argv
    sys.argv = ["train", "--model_name", model_name, "--vision_codec_path", "/tmp/_anchor_verify_codec.pt",
                "--vision_codec_anchor_texts_path", anchors_path] + shlex.split(train_flags) + \
               ["--vision_codec_train_steps", str(n_steps), "--vision_codec_save_per_model", "0"]
    try:
        T.main()
    finally:
        random.sample = orig
        sys.argv = argv
    print("\n[verify] 学習スクリプトが選んだ位置:", got[:n_steps])
    print("[verify] 再現した位置          :", expect_batches[:n_steps])
    # 重複した文は最初の位置に置き換わるので、位置ではなく文そのもので比べる
    same = [[texts[i] for i in b] for b in got[:n_steps]] == [[texts[i] for i in b] for b in expect_batches[:n_steps]]
    pos_same = got[:n_steps] == expect_batches[:n_steps]
    if same and not pos_same:
        print("[verify] 一致 (位置の違いは、同じ文が別の位置にも入っているため。文としては同じ)")
    else:
        print("[verify] 一致" if same else "[verify] 不一致 (seed から学習までの間に random が使われている可能性)")
    return same


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--anchors", required=True, help="学習に使ったアンカー文のファイル (--vision_codec_anchor_texts_path)")
    ap.add_argument("--train_seeds", default="42", help="codec の学習 seed (モデルごとに違えばカンマ区切り。和集合を取る)")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--align_n", type=int, default=300, help="アライメントに使ったアンカーの数")
    ap.add_argument("--align_seed", type=int, default=42)
    ap.add_argument("--align_rule", default="merge_script", choices=["merge_script", "train_script", "all", "none"],
                    help="アライメントのアンカーの選び方 (2B・4B ペアはマージスクリプト)")
    ap.add_argument("--max_chars", type=int, default=4000,
                    help="実験に選ぶ文の長さの上限 (文字)。長い文は rollout の attention で OOM になりやすいので除く。0 = 制限なし")
    ap.add_argument("--n_heldout", type=int, default=150)
    ap.add_argument("--n_align", type=int, default=75)
    ap.add_argument("--n_train", type=int, default=75)
    ap.add_argument("--pick_seed", type=int, default=0, help="各グループから文を選ぶときの乱数")
    ap.add_argument("--out", default="analysis/codec_transfer/texts.jsonl")
    ap.add_argument("--verify", action="store_true", help="学習スクリプトを数 step 動かして再現を確かめる (GPU)")
    ap.add_argument("--verify_model", default="")
    ap.add_argument("--verify_flags", default="", help="run_smol_qwen.sh の学習コマンドと同じ追加の引数")
    ap.add_argument("--verify_steps", type=int, default=3)
    args = ap.parse_args()

    texts, is_default = load_anchors(args.anchors)
    n = len(texts)
    print(f"アンカー文: {n} 文 ({args.anchors})")
    if is_default:
        print("[注意] 既定の 10 文と同じです。ファイルが見つからないか、読み込めていません。学習も既定の 10 文で行われた可能性があります。")

    used, batches = set(), None
    for s in [int(x) for x in args.train_seeds.split(",") if x]:
        u, b = train_used(n, s, args.steps, args.bs)
        batches = batches or b
        print(f"学習 seed {s}: {len(u)} 文を使用 ({args.steps} step × {args.bs})")
        used |= set(u)
    al = set(align_used(n, args.align_seed, args.align_n, args.align_rule))
    print(f"アライメント: {len(al)} 文 (rule={args.align_rule})、うち学習にも使われた文 {len(al & used)}")
    used_txt = {texts[i] for i in used}
    al_txt = {texts[i] for i in al}
    n_dup = n - len(set(texts))
    heldout = [i for i in range(n) if i not in used and i not in al and texts[i] not in used_txt and texts[i] not in al_txt]
    print(f"同じ文の重複: {n_dup} 個 (同じ文が学習・アライメントに使われていれば、別の位置のものも使われたとみなす)")
    print(f"どちらにも使われていない文: {len(heldout)}")

    if args.verify:
        if not args.verify_model:
            sys.exit("--verify には --verify_model が必要です")
        verify(args.anchors, args.verify_model, args.verify_flags, args.verify_steps, batches)

    if args.max_chars > 0:
        long_ = {i for i in range(n) if len(texts[i]) > args.max_chars}
        print(f"{args.max_chars} 字を超える文 {len(long_)} 個を、実験に選ぶ候補から除きます (学習・アライメントの判定には使う)")
        heldout = [i for i in heldout if i not in long_]
        used_c, al_c = used - long_, al - long_
    else:
        used_c, al_c = used, al
    rng = random.Random(args.pick_seed)
    pick = lambda pool, k: sorted(rng.sample(sorted(pool), k=min(k, len(pool))))
    # heldout 内でも同じ文は 1 つだけにする
    seen, heldout_u = set(), []
    for i in heldout:
        if texts[i] not in seen:
            seen.add(texts[i]); heldout_u.append(i)
    groups = {"heldout": pick(heldout_u, args.n_heldout),
              "align": pick({i for i in al_c - used if texts[i] not in used_txt}, args.n_align),
              "train": pick({i for i in used_c - al if texts[i] not in al_txt}, args.n_train)}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        for g, idx in groups.items():
            for i in idx:
                f.write(json.dumps({"idx": i, "group": g, "text": texts[i]}, ensure_ascii=False) + "\n")
    print("書き出し:", args.out, {g: len(v) for g, v in groups.items()})
    L = sorted(len(texts[i]) for i in range(n))
    print(f"文の長さ (文字): 中央値 {L[n // 2]}、最大 {L[-1]}")


if __name__ == "__main__":
    main()
