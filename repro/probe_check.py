#!/usr/bin/env python
"""VW_PROBE_DIR で保存したファイルの確認と、保存ありの実行が保存なしと同じ結果かの確認。

    python repro/probe_check.py probe/<TAG>/<task>
    python repro/probe_check.py probe/<TAG>/<task> --same <保存ありの preds.jsonl> <保存なしの preds.jsonl>
"""
import argparse
import json
import os

import torch


def shape(x):
    return tuple(x.shape) if torch.is_tensor(x) else x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("probe_dir")
    ap.add_argument("--same", nargs=2, metavar=("WITH_PROBE", "WITHOUT_PROBE"))
    args = ap.parse_args()

    man = [json.loads(l) for l in open(os.path.join(args.probe_dir, "manifest.jsonl"))]
    keys = list(dict.fromkeys(m["key"] for m in man))
    bases = sorted(f for f in os.listdir(args.probe_dir) if f.startswith("base_"))
    n_err = sum(m["errors"] for m in man)
    size = sum(os.path.getsize(os.path.join(args.probe_dir, f"{k}.pt")) for k in keys)
    print(f"files: {len(keys)}   errors: {n_err}   total size: {size/1e6:.1f} MB ({size/1e6/max(len(keys),1):.2f} MB/問)")
    print(f"共通の白い画像の埋め込み: {bases}")

    rec = torch.load(os.path.join(args.probe_dir, f"{keys[0]}.pt"), map_location="cpu", weights_only=False)
    print(f"\n例: key={rec['key']} ctx={rec['ctx']} inject_scale={rec['inject_scale']}")
    for role, e in rec["senders"].items():
        print(f"  sender {role:<8} {e['model']:<40} " + "  ".join(f"{k}={shape(v)}" for k, v in e.items()
                                                              if k not in ("model", "layer_steps")))
        if "layer_steps" in e:
            print(f"         layer_steps={e['layer_steps']}")
    for role, e in rec["injections"].items():
        base = e.get("base_file") or shape(e.get("base"))
        print(f"  inject {role:<8} {e['model']:<40} gate={e['gate']} scale={e['scale']} "
              f"delta={shape(e['delta']) if e['delta'] is not None else None} base={base}")
    j = rec["judger"]
    if j:
        print(f"  judger {j['model']}  prompt_len={j['prompt_len']}  img_pos={len(j['img_pos'])} 個  layers={j.get('img_layers')}")
        print("         " + "  ".join(f"{k}={shape(v)}" for k, v in j.items() if torch.is_tensor(v)))
    if rec["errors"]:
        print("  errors:", rec["errors"][:3])

    if args.same:
        def load(p):
            return {r["problem_idx"]: r for r in map(json.loads, open(p))}
        a, b = load(args.same[0]), load(args.same[1])
        common = sorted(set(a) & set(b))
        diff = [i for i in common if (a[i].get("llm_resp") or "") != (b[i].get("llm_resp") or "")]
        print(f"\n保存あり vs なし: {len(common)} 問を比較、応答が違う問題 {len(diff)} 問 {diff[:10]}")


if __name__ == "__main__":
    main()
