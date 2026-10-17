import json, re, sys
from pathlib import Path
NUM = r"[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?|[-+]?\d+(?:\.\d+)?"
HASH_RE = re.compile(rf"^####\s*\$?\s*({NUM})\s*\.?\s*$", re.MULTILINE)
BOXED_RE = re.compile(r"\\boxed\{([^}]*)\}")
NUM_RE = re.compile(NUM)
def extract(text):
    text = text or ""
    m = list(HASH_RE.finditer(text))
    if m: return m[-1].group(1)
    b = list(BOXED_RE.finditer(text))
    if b:
        nums = NUM_RE.findall(b[-1].group(1))
        if nums: return nums[-1]
    nums = NUM_RE.findall(text)
    return nums[-1] if nums else None
def to_num(s):
    try: return float(s.replace(",", "")) if s is not None else None
    except ValueError: return None
for root in sys.argv[1:]:
    for p in sorted(Path(root).glob("*_gsm8k/preds.jsonl")):
        rows = {}
        for line in p.open():
            if line.strip():
                r = json.loads(line); rows[r["problem_idx"]] = r
        rows = list(rows.values()); n = len(rows)
        orig = sum(1 for r in rows if r.get("ok"))
        fixed = no_digit = changed = short = 0; lens = []
        for r in rows:
            resp = r.get("llm_resp") or ""; lens.append(len(resp))
            short += len(resp.strip()) < 40
            pred = extract(resp); no_digit += pred is None
            try: gold = float(str(r.get("gold")).replace(",", ""))
            except ValueError: gold = None
            pv = to_num(pred)
            ok = pv is not None and gold is not None and abs(pv - gold) < 1e-6
            fixed += ok; changed += ok != bool(r.get("ok"))
        lens.sort()
        print(f"{str(p.parent):55s} n={n:3d} 元={100*orig/n:5.1f}% カンマ対応={100*fixed/n:5.1f}% 判定変化={changed} 数字なし={no_digit} 40字未満={short} 長さ中央値={lens[n//2]}")
