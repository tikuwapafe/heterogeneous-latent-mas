import re, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NUM = r"([-\d.eE+naif]+)"
PAT = re.compile(rf"\[codec-train\]\[([^\]]+)\] step=(\d+)/(\d+) loss={NUM} mse={NUM} kl={NUM} stats={NUM}"
                 rf"(?: gate={NUM} inj_rms={NUM} base_rms={NUM})?")
SKIP = re.compile(r"Non-finite grad norm at step (\d+)")


def smooth(xs, k=5):
    return [sum(xs[max(0, i - k + 1): i + 1]) / len(xs[max(0, i - k + 1): i + 1]) for i in range(len(xs))]


runs = {}
for path in sys.argv[1:]:
    text = Path(path).read_text(errors="ignore")
    rows = {}
    name = ""
    for m in PAT.finditer(text):
        name = m.group(1)
        vals = [float(m.group(i)) for i in range(4, 8)]
        extra = [float(m.group(i)) if m.group(i) else None for i in range(8, 11)]
        rows[int(m.group(2))] = vals + extra  # loss, mse, kl, stats, gate, inj_rms, base_rms
    if not rows:
        print(f"{path}: loss の行が見つかりません"); continue
    runs[f"{Path(path).stem} ({name.split('/')[-1]})"] = (sorted(rows.items()), len(set(SKIP.findall(text))))

with open("codec_loss.csv", "w") as f:
    f.write("run,step,loss,mse,kl,stats,gate,inj_rms,base_rms\n")
    for label, (rows, _) in runs.items():
        for step, v in rows:
            f.write(label + f",{step}," + ",".join("" if x is None else str(x) for x in v) + "\n")


def avg(vals, i):
    xs = [v[i] for v in vals if v[i] is not None]
    return sum(xs) / len(xs) if xs else None


fmt = lambda x: "  -  " if x is None else f"{x:.3f}"
print(f"{'run':40s} 記録数 skip | 最初の5点 loss/mse/kl/gate/注入÷画像 | 最後の5点 loss/mse/kl/gate/注入÷画像")
for label, (rows, skips) in runs.items():
    vals = [v for _, v in rows]
    out = []
    for part in (vals[:5], vals[-5:]):
        ratio = None
        if avg(part, 5) is not None and avg(part, 6):
            ratio = avg(part, 5) / avg(part, 6)
        out.append(" / ".join(fmt(x) for x in (avg(part, 0), avg(part, 1), avg(part, 2), avg(part, 4), ratio)))
    print(f"{label:40s} {len(rows):5d} {skips:4d} | {out[0]} | {out[1]}")

has_gate = any(v[4] is not None for rows, _ in runs.values() for _, v in rows)
panels = [(0, "total loss"), (1, "hidden-state MSE (weight 1.0)"), (2, "KL (weight 0.25)")]
if has_gate:
    panels.append(("gate", "gate (solid) / injection RMS ÷ image RMS (dashed)"))
fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4))
color_of = {label: f"C{i}" for i, label in enumerate(runs)}  # 学習ごとに色を固定
for ax, (idx, title) in zip(axes, panels):
    for label, (rows, _) in runs.items():
        steps = [s for s, _ in rows]
        if idx == "gate":
            g = [(s, v[4]) for s, v in rows if v[4] is not None]
            r = [(s, v[5] / v[6]) for s, v in rows if v[5] is not None and v[6]]
            if not g:
                continue
            ax.plot([s for s, _ in g], [x for _, x in g], color=color_of[label], label=label, marker="o" if len(g) == 1 else None)
            ax.plot([s for s, _ in r], [x for _, x in r], color=color_of[label], linestyle="--")
            ax.set_yscale("log")
        else:
            ys = [v[idx] for _, v in rows]
            ax.plot(steps, ys, color=color_of[label], alpha=0.25)
            ax.plot(steps, smooth(ys), color=color_of[label], label=label,
                    marker="o" if len(steps) == 1 else None)
            ax.set_yscale("log")
    ax.set_title(title); ax.set_xlabel("step"); ax.grid(alpha=0.3)
axes[0].legend(fontsize=8)
fig.suptitle("codec training (logged every 10 steps, batch of 2; bold = moving average of 5 points)")
fig.tight_layout(); fig.savefig("codec_loss.png", dpi=120)
print("wrote codec_loss.png and codec_loss.csv")
