#!/usr/bin/env python3
"""主な条件の受け手の回答を、乱数(seed)を変えて増やし、Pass@1 を出す(2027/1/1 作成)。ふつうは launch_role.sh samples から使う

  python role_samples.py run --list         # 何を回すかだけ出す
  python role_samples.py run                # seed 43〜46 を GPU に割り振って回す。止まっても同じコマンドで続きから
  python role_samples.py summary            # seed 42(本番の結果)と合わせて集計。終わった seed だけを使うので途中でも見られる

送り手はサンプリングをしない(毎回同じ rollout になる)ので、本番の send/ をそのまま使い、受け手だけを回す。
保存先は repro_runs/role_samples/s<seed>/recv/<条件>/。メッセージなしは上限 4,096(ほかは 2,048)。

Pass@1 = 問題ごとの「正解した回数 / 回答した回数」の平均(Soft Thinking, arXiv 2505.15778 の c/n と同じ)。
区間と検定は問題を単位にする:区間は問題のブートストラップ、p は問題ごとの差の符号を入れ替える並べ替え検定(両側、補正なし)。
"""
import argparse
import os
import shlex
import subprocess
import sys
import time

ZERO = "q__zero"  # 上限 4,096
CONDS = [(ZERO, "メッセージなし(上限 4,096)", 4096)]
CONDS += [(f"q__solve_{s}__{n}__self", f"q・考える {t}・{l}", 2048)
          for s, t in (("hard", "hard"), ("soft_t1_top10", "soft 1.0")) for n, l in (("256", "256 step"), ("2048", "全体"))]
CONDS += [(f"noq__{p}_{s}__{n}__self", f"noq・{pt} {t}", 2048) for p, pt, n in (("solve", "考える", "2048"), ("copy", "運ぶ", "end"))
          for s, t in (("hard", "hard"), ("soft_t1_top10", "soft 1.0"))]
H, S = "hard", "soft_t1_top10"
PAIRS = [(f"q__solve_{H}__256__self", f"q__solve_{S}__256__self"), (f"q__solve_{H}__2048__self", f"q__solve_{S}__2048__self"),
         (f"noq__solve_{H}__2048__self", f"noq__solve_{S}__2048__self"), (f"noq__copy_{H}__end__self", f"noq__copy_{S}__end__self")]
PAIRS += [(ZERO, f"q__solve_{s}__{n}__self") for s in (H, S) for n in ("256", "2048")]
PAIRS += [(f"q__solve_{s}__256__self", f"q__solve_{s}__2048__self") for s in (H, S)]


def recv_args(name, cap):
    if name == ZERO:
        a = ["--view", "q", "--cond", "zero"]
    else:
        view, sender, steps, cond = name.split("__")
        a = ["--view", view, "--sender", sender, "--steps", "0" if steps == "end" else steps, "--cond", cond]
    return ["recv", *a, "--max_new_tokens", str(cap)]


def run(a):
    J = [(s, n, recv_args(n, cap)) for s in a.seeds.split() for n, _, cap in CONDS]
    print(f"{len(J)} 件(条件 {len(CONDS)} × seed {a.seeds})", flush=True)
    if a.list:
        for s, n, x in J:
            print(f"  seed {s}  {n:<42}{' '.join(x)}")
        return
    send = os.path.abspath(os.path.join(a.main, "send"))
    if not os.path.isdir(send):
        sys.exit(f"{send} がない")
    for s in a.seeds.split():
        os.makedirs(os.path.join(a.out, f"s{s}"), exist_ok=True)
        link = os.path.join(a.out, f"s{s}", "send")
        if not os.path.exists(link):
            os.symlink(send, link)
    os.makedirs(a.logs, exist_ok=True)
    free, live, bad = a.gpus.split(), {}, []
    while J or live:
        for g, (p, label, t0, f) in list(live.items()):
            if p.poll() is not None:
                f.close()
                del live[g]
                free.append(g)
                if p.returncode:
                    bad.append(label)
                print(f"{time.strftime('%m/%d %H:%M')} {'失敗' if p.returncode else '終了'} GPU{g} {label} "
                      f"{(time.time() - t0) / 60:.0f} 分(残り {len(J)} + 実行中 {len(live)})", flush=True)
        while J and free:
            s, n, x = J.pop(0)
            g, label = free.pop(0), f"s{s}_{n}"
            f = open(os.path.join(a.logs, label + ".log"), "a", encoding="utf-8")
            cmd = [sys.executable, "-u", "rollout_role.py", *x, "--seed", s, "--n", str(a.n), "--root",
                   os.path.join(a.out, f"s{s}"), *shlex.split(a.extra)]
            live[g] = (subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env={**os.environ, "CUDA_VISIBLE_DEVICES": g}),
                       label, time.time(), f)
            print(f"{time.strftime('%m/%d %H:%M')} 開始 GPU{g} {label}", flush=True)
        time.sleep(2)
    print("全部終わりました" if not bad else "失敗あり(同じコマンドで続きから回せます):\n  " + "\n  ".join(bad), flush=True)
    sys.exit(bool(bad))


def boot(x, rng, B=10000):
    import numpy as np
    m = np.concatenate([x[rng.integers(0, len(x), (1000, len(x)))].mean(1) for _ in range(B // 1000)])
    return np.percentile(m, [2.5, 97.5])


def signflip(d, rng, B=100000):
    """問題ごとの差 d の符号をでたらめに入れ替えたとき、平均の差が今以上に大きくなる割合"""
    import numpy as np
    d = d[d != 0]
    if not len(d):
        return 1.0
    obs, k = abs(d.sum()) - 1e-9, 0
    for _ in range(B // 1000):
        k += int((abs((rng.integers(0, 2, (1000, len(d))) * 2 - 1) @ d) >= obs).sum())
    return (k + 1) / (B + 1)


def summary(a):
    import numpy as np
    from role_pairs import strict
    from rollout_role import read_jsonl
    R, short = {}, []
    for n, _, _ in CONDS:
        R[n] = {}
        for s in ["42"] + [s for s in a.seeds.split() if s != "42"]:
            root = (a.zero if n == ZERO else a.main) if s == "42" else os.path.join(a.out, f"s{s}")
            d = {x["problem_idx"]: x for x in read_jsonl(os.path.join(root, "recv", n, "preds.jsonl")) if x["problem_idx"] < a.n}
            if len(d) == a.n:
                v = [d[i] for i in range(a.n)]
                R[n][s] = {"ok": np.array([bool(x["ok"]) for x in v], float), "strict": np.array([strict(x) for x in v], float),
                           "t": np.array([x["t_sender"] + x["t_receiver"] for x in v]), "gen": np.array([x["gen_tokens"] for x in v])}
            else:
                short.append(f"{n} seed {s}:{len(d)}/{a.n} 問")
    label, rng = {n: t for n, t, _ in CONDS}, np.random.default_rng(0)
    p1 = lambda x: f"{100 * x:.1f}"  # noqa: E731
    print("## Pass@1(問題ごとの「正解した回数 / 回答した回数」の平均)\n\n"
          "| 条件 | 回数 | Pass@1 | 95% 区間 | 厳しい採点 | seed ごとの正答% | 毎回正解% | 1 回も正解なし% | 生成(平均) | 合計 秒 |\n"
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for n in R:
        if R[n]:
            A = np.stack([x["ok"] for x in R[n].values()])
            lo, hi = boot(A.mean(0), rng)
            print(f"| {label[n]} | {len(A)} | {p1(A.mean())} | {p1(lo)}–{p1(hi)} | {p1(np.mean([x['strict'] for x in R[n].values()]))} "
                  f"| {' / '.join(p1(x) for x in A.mean(1))} | {p1((A.mean(0) == 1).mean())} | {p1((A.mean(0) == 0).mean())} "
                  f"| {np.mean([x['gen'] for x in R[n].values()]):.0f} | {np.mean([x['t'] for x in R[n].values()]):.1f} |")
    print("\n## 差(両方で終わっている seed だけを使う)\n\n| A | B | 回数 | A | B | B − A(95% 区間) | p | 厳しい:B − A(95% 区間) | 厳しい:p |\n"
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for A, B in PAIRS:
        ss = [s for s in R[A] if s in R[B]]
        if not ss:
            continue
        cell = []
        for key in ("ok", "strict"):
            x, y = (np.stack([R[c][s][key] for s in ss]).mean(0) for c in (A, B))
            d = y - x
            lo, hi = boot(d, rng)
            p = signflip(d, rng)
            cell.append((x.mean(), y.mean(), f"{100 * d.mean():+.1f}({100 * lo:+.1f}〜{100 * hi:+.1f})", "< 0.001" if p < 0.001 else f"{p:.3f}"))
        o, t = cell
        print(f"| {label[A]} | {label[B]} | {len(ss)} | {p1(o[0])} | {p1(o[1])} | {o[2]} | {o[3]} | {t[2]} | {t[3]} |")
    if short:
        print("\nまだ使っていないもの(途中か未実行):" + "、".join(short))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "summary"])
    ap.add_argument("--seeds", default="43 44 45 46")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--gpus", default="0 1 2 3")
    ap.add_argument("--main", default="repro_runs/role_main_cap2048", help="本番の結果(send と seed 42)")
    ap.add_argument("--zero", default="repro_runs/role_zero4096", help="メッセージなし・上限 4,096 の seed 42")
    ap.add_argument("--out", default="repro_runs/role_samples")
    ap.add_argument("--logs", default="logs_role/samples")
    ap.add_argument("--extra", default="", help="rollout_role.py に足す引数")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    (run if a.cmd == "run" else summary)(a)


if __name__ == "__main__":
    main()
