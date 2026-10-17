import json, sys
from collections import defaultdict
from pathlib import Path

ROLE = {1: "critic(1通)", 2: "refiner(2通)", 3: "judger(3通)"}


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * (len(xs) - 1) + 0.5))]


print(f"{'file':28s} {'受け手':22s} {'役割':14s} {'回数':>5s} | {'gate 中央値 [10%,90%]':>26s} | {'注入÷画像 中央値 [10%,90%]':>28s}")
for path in sys.argv[1:]:
    groups = defaultdict(list)
    for line in Path(path).open():
        if line.strip():
            r = json.loads(line)
            n_msg = max(1, round(r["mem_tokens"] / 1026))
            groups[(r["model"].split("/")[-1], n_msg)].append(r)
    for (model, n_msg), rs in sorted(groups.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        g = [r["gate"] for r in rs]
        ratio = [r["inj_over_base"] for r in rs]
        print(f"{Path(path).stem:28s} {model:22s} {ROLE.get(n_msg, str(n_msg)):14s} {len(rs):5d} | "
              f"{q(g, .5):9.4f} [{q(g, .1):.4f}, {q(g, .9):.4f}] | "
              f"{q(ratio, .5):9.4f} [{q(ratio, .1):.4f}, {q(ratio, .9):.4f}]")
