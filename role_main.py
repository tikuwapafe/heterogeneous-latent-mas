#!/usr/bin/env python3
"""rollout_role.py の本番(200 問、33 条件)を GPU に割り振って回す(12/29 作成)。ふつうは launch_role.sh main から使う

  python role_main.py --cap 1024 --list     # 条件の一覧だけ出す
  python role_main.py --cap 1024            # 回す。止まっても同じコマンドで続きから

--cap は「考える」の rollout の上限。1024 なら 33 条件、2048 なら hard を最後まで渡す 2 条件が重なるので 31 条件。
空いた GPU から順に始め、受け手は使う送り手が終わってから始める。失敗した仕事は飛ばして最後に一覧を出す。
"""
import argparse
import os
import shlex
import subprocess
import sys
import time

SOFT = {"0.6": "soft_t0.6_top10", "1": "soft_t1_top10", "2": "soft_t2_top10"}


def jobs(cap):
    """(名前, 引数, 待つ送り手, 受け手か)。上にあるものから始める"""
    J = []

    def send(prompt, fb, steps):
        if fb in SOFT:
            name, x = f"{prompt}_{SOFT[fb]}", ["--feedback", "soft", "--temp", fb]
        elif fb == "all":
            name, x = f"{prompt}_soft_t1_all", ["--feedback", "soft", "--temp", "1", "--topn", "0"]
        else:
            name, x = f"{prompt}_{fb}", ["--feedback", fb]
        J.append((f"send_{name}", ["send", "--prompt", prompt, *x, "--max_steps", str(steps)], None, False))

    def recv(view, sender, steps=0, cond="self"):
        x = ["recv", "--view", view, "--cond", cond]
        if sender:
            x += ["--sender", sender, "--steps", str(steps)]
        name = f"recv_{view}_zero" if cond == "zero" else f"recv_{view}_{sender}_{steps or 'end'}_{cond}"
        J.append((name, x, f"send_{sender}" if sender else None, True))

    send("solve", "hard", 2048)  # 最後まで渡す条件にも使うので、いつも 2048 まで作る
    for fb in ("1", "vw", "0.6", "2"):
        send("solve", fb, cap)
    for fb in ("hard", "vw", "0.6", "1", "2"):
        send("copy", fb, cap)  # 本数は問題文の長さで決まる
    main3 = ["solve_hard", "solve_" + SOFT["1"], "solve_vw"]
    for v in ("q", "noq"):
        recv(v, "", cond="zero")
        for s in main3:
            recv(v, s, cap)
    for s in ["copy_hard", "copy_vw"] + ["copy_" + SOFT[t] for t in SOFT]:
        recv("noq", s)
    for v in ("q", "noq"):
        for s in main3:
            recv(v, s, 80)
    for s in main3[:2]:
        recv("noq", s, cap, "shuf")
    for v in ("q", "noq"):
        for t in ("0.6", "2"):
            recv(v, "solve_" + SOFT[t], cap)
        if cap < 2048:
            recv(v, "solve_hard", 2048)
    for v in ("q", "noq"):
        for s in main3:
            recv(v, s, 256)
    send("solve", "all", cap)  # 送り手の分析だけに使う
    return J


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cap", type=int, required=True, choices=[1024, 2048])
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--gpus", default="0 1 2 3")
    ap.add_argument("--root", default="")
    ap.add_argument("--logs", default="logs_role/main")
    ap.add_argument("--extra", default="", help="全部の仕事に足す引数")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    root = a.root or f"repro_runs/role_main_cap{a.cap}"
    J = jobs(a.cap)
    assert len({j[0] for j in J}) == len(J)
    print(f"送り手 {sum(not j[3] for j in J)}、受け手の条件 {sum(j[3] for j in J)}、保存先 {root}", flush=True)
    if a.list:
        for name, args, _, _ in J:
            print(f"  {name:<44}{' '.join(args)}")
        return
    os.makedirs(a.logs, exist_ok=True)
    wait, run, state, free = list(J), {}, {}, a.gpus.split()
    if not free:
        sys.exit("--gpus が空")
    while wait or run:
        for g, (p, name, t0, f) in list(run.items()):
            if p.poll() is not None:
                f.close()
                state[name] = p.returncode == 0
                print(f"{time.strftime('%m/%d %H:%M')} {'終了' if state[name] else '失敗'} GPU{g} {name} "
                      f"{(time.time() - t0) / 60:.0f} 分(残り {len(wait)} + 実行中 {len(run) - 1})", flush=True)
                del run[g]
                free.append(g)
        for j in [j for j in wait if j[2] and state.get(j[2]) is False]:
            wait.remove(j)
            state[j[0]] = False
            print(f"{time.strftime('%m/%d %H:%M')} 飛ばす {j[0]}(送り手が失敗)", flush=True)
        for j in list(wait):
            if not free:
                break
            name, args, dep, _ = j
            if dep and not state.get(dep):
                continue
            wait.remove(j)
            g = free.pop(0)
            f = open(os.path.join(a.logs, name + ".log"), "a", encoding="utf-8")
            cmd = [sys.executable, "-u", "rollout_role.py", *args, "--root", root, "--n", str(a.n), *shlex.split(a.extra)]
            run[g] = (subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env={**os.environ, "CUDA_VISIBLE_DEVICES": g}),
                      name, time.time(), f)
            print(f"{time.strftime('%m/%d %H:%M')} 開始 GPU{g} {name}", flush=True)
        time.sleep(2)
    bad = [k for k, v in state.items() if not v]
    print("全部終わりました" if not bad else "失敗あり(同じコマンドで続きから回せます):\n  " + "\n  ".join(bad), flush=True)
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
