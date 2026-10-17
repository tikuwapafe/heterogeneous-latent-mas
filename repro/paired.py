import json, sys
from math import comb
def load(p):
    d = {}
    for l in open(p):
        if l.strip():
            r = json.loads(l); d[r["problem_idx"]] = bool(r.get("ok"))
    return d
def mcnemar_p(b, c):
    n = b + c
    if n == 0: return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
for arg in sys.argv[1:]:
    name, paths = arg.split("=")
    pa, pb = paths.split(",")
    A, B = load(pa), load(pb)
    ids = sorted(set(A) & set(B)); n = len(ids)
    both = sum(A[i] and B[i] for i in ids); a_only = sum(A[i] and not B[i] for i in ids); b_only = sum(B[i] and not A[i] for i in ids)
    print(f"{name:28s} n={n} A={100*sum(A[i] for i in ids)/n:5.1f}% B={100*sum(B[i] for i in ids)/n:5.1f}%  両方正解={both} Aだけ={a_only} Bだけ={b_only}  McNemar p={mcnemar_p(a_only, b_only):.3g}")
