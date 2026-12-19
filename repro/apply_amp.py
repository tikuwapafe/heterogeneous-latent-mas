#!/usr/bin/env python3
"""repro patch (apply_amp.py, 12/14):VW の注入の「問題で変わる部分」を k 倍にする / 同じ大きさの乱数に替える

methods/vision_latent_mas_codec_new.py に、次の環境変数で動く処理を足す(設定しなければ元の動作のまま):
  VW_AMP_DUMP=<dir>     注入 inj = gate * delta(倍率をかける前)を <dir>/<key>_<role>.pt に保存する(変換の前の値)
  VW_AMP_K=<k>          注入を inj' = m + k * (inj - m) にする。m = VW_AMP_MEAN の受け手ごとの全問題の平均
  VW_AMP_MEAN=<path>    amp_mean.py が作る平均({role: [P, H]})
  VW_AMP_PART=orth|all  orth(既定):違い inj - m のうち、平均と同じ向きの成分(トークンごと。注入の大きさの違い)は
                        そのまま残し、直交する成分(向きの違い)だけを変える。all:違い全体を変える(12/14 未明の最初の版)
  VW_AMP_MODE=orig|rand orig:変える成分を k 倍(既定)/ rand:k 倍したものと同じ大きさ(トークンごとのノルム)の乱数に替える
                        (orth では平均に直交する乱数。orig と rand で問題ごとの注入の大きさがそろう)
                        (乱数は問題ごとに key から決まる。VW_AMP_SEED で変えられる)
  VW_AMP_ROLES=all|judger,critic,...  かける受け手(既定 all。self・shuf の memory 読み込みの実行では judger だけが注入を受ける)
  VW_AMP_VERBOSE=<n>    最初の n 回の変換で、違いの割合などを標準エラーに出す(既定 3)

使い方(リポジトリ直下で):
  python repro/apply_amp.py            # パッチを当てる(元は methods/vision_latent_mas_codec_new.py.bak_amp)
  python repro/apply_amp.py --check    # 当たっているかだけ見る
  python repro/apply_amp.py --reapply  # 当たっている版を .bak_amp から元に戻して、この版を当て直す
"""
import os
import re
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH = os.path.join(ROOT, "methods", "vision_latent_mas_codec_new.py")
TAG = "# repro patch (apply_amp.py)"

FUNC = '''
# --- repro patch (apply_amp.py): 注入の「問題で変わる部分」を k 倍 / 同じ大きさの乱数に ---
_REPRO_AMP_STATE = {"mean": None, "n": 0}


def _repro_amplify_delta(dlt: torch.Tensor, g: Any, ctx: Dict[str, Any]) -> torch.Tensor:
    """注入 inj = g * dlt を変換し、g * dlt' = 変換後の注入 になる dlt' を返す。環境変数がなければ dlt のまま。"""
    dump = os.environ.get("VW_AMP_DUMP", "")
    k_raw = os.environ.get("VW_AMP_K", "")
    if not dump and not k_raw:
        return dlt
    key = str((ctx or {}).get("key", ""))
    role = str((ctx or {}).get("role", "") or "unknown")
    gt = g if torch.is_tensor(g) else torch.tensor(float(g))
    gt = gt.detach().float().to(device=dlt.device)
    inj = gt * dlt.detach().float()
    if dump:
        os.makedirs(dump, exist_ok=True)
        torch.save({"key": key, "role": role, "inj": inj.half().cpu(), "gate": float(gt.mean())},
                   os.path.join(dump, f"{key}_{role}.pt"))
    if not k_raw:
        return dlt
    roles = os.environ.get("VW_AMP_ROLES", "all")
    if roles != "all" and role not in roles.split(","):
        return dlt
    st = _REPRO_AMP_STATE
    if st["mean"] is None:
        mp = os.environ.get("VW_AMP_MEAN", "")
        if not mp:
            raise RuntimeError("VW_AMP_K を使うには VW_AMP_MEAN(amp_mean.py の出力)が要る")
        st["mean"] = torch.load(mp, map_location="cpu")
    means = st["mean"]
    m = means.get(role)
    if m is None:
        if len(means) == 1:
            m = next(iter(means.values()))
        else:
            raise RuntimeError(f"VW_AMP_MEAN に受け手 {role!r} の平均がない(あるのは {list(means)})")
    m = m.float().to(device=dlt.device)
    if m.shape != inj.shape:
        raise RuntimeError(f"平均の形 {tuple(m.shape)} と注入の形 {tuple(inj.shape)} が違う")
    k = float(k_raw)
    d = inj - m
    part = os.environ.get("VW_AMP_PART", "orth")
    if part == "orth":
        # 平均と同じ向きの成分(トークンごと)はそのまま残し、直交する成分(向きの違い)だけを変える
        mh = m / m.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        d_par = (d * mh).sum(-1, keepdim=True) * mh
        d_ort = d - d_par
    elif part == "all":
        d_par = torch.zeros_like(d)
        d_ort = d
    else:
        raise ValueError(f"VW_AMP_PART must be orth or all, got {part!r}")
    d2 = k * d_ort
    mode = os.environ.get("VW_AMP_MODE", "orig")
    if mode == "rand":
        gen = torch.Generator(device="cpu")
        gen.manual_seed((int(key, 16) if key else 0) ^ int(os.environ.get("VW_AMP_SEED", "0")))
        z = torch.randn(tuple(d2.shape), generator=gen).to(device=d2.device)
        if part == "orth":
            z = z - (z * mh).sum(-1, keepdim=True) * mh  # 平均の向きを除く
        d2 = z / z.norm(dim=-1, keepdim=True).clamp_min(1e-12) * d2.norm(dim=-1, keepdim=True)
    elif mode != "orig":
        raise ValueError(f"VW_AMP_MODE must be orig or rand, got {mode!r}")
    d = d_par + d2
    new = m + d
    st["n"] += 1
    if st["n"] <= int(os.environ.get("VW_AMP_VERBOSE", "3")):
        f0 = float((d_ort ** 2).sum() / (inj ** 2).sum().clamp_min(1e-12))
        f1 = float((d2 ** 2).sum() / (new ** 2).sum().clamp_min(1e-12))
        print(f"[amp] role={role} key={key} k={k} mode={mode} gate={float(gt.mean()):.4f} "
              f"part={part} 直交する違いの割合 {100 * f0:.4f}% → {100 * f1:.4f}%、ノルム {float(inj.norm()):.3f} → {float(new.norm()):.3f}",
              file=sys.stderr, flush=True)
    _repro_log({"event": "amp", "role": role, "key": key, "k": k, "mode": mode, "part": part,
                "ort_frac": float((d_ort ** 2).sum() / (inj ** 2).sum().clamp_min(1e-12)),
                "inj_norm": float(inj.norm()), "new_norm": float(new.norm())})
    return (new / gt.clamp_min(1e-6)).to(dtype=dlt.dtype)

'''


def main():
    src = open(PATH, encoding="utf-8").read()
    if "_repro_amplify_delta" in src:
        if "--reapply" in sys.argv and os.path.exists(PATH + ".bak_amp"):
            shutil.copy(PATH + ".bak_amp", PATH)
            src = open(PATH, encoding="utf-8").read()
            print("元に戻してから当て直す(.bak_amp から)")
        else:
            print("当たっている(_repro_amplify_delta がある)。新しい版に替えるときは --reapply")
            return
    if "--check" in sys.argv:
        print("まだ当たっていない")
        sys.exit(1)
    lines = src.split("\n")
    # 1) 関数を _repro_log の定義の前に入れる
    i_log = next(i for i, l in enumerate(lines) if l.startswith("def _repro_log("))
    # 2) 呼び出しを、_repro_randomize_delta の行の後にある「base_img + _repro_inject_scale() * g * dlt」の行の直前に入れる
    i_rand = [i for i, l in enumerate(lines) if "dlt = _repro_randomize_delta(dlt" in l]
    if len(i_rand) != 1:
        sys.exit(f"_repro_randomize_delta の呼び出しが 1 つに決まらない:{i_rand}")
    i_use = next((i for i in range(i_rand[0] + 1, min(i_rand[0] + 10, len(lines)))
                  if "base_img + _repro_inject_scale() * g * dlt" in lines[i]), None)
    if i_use is None:
        sys.exit("_repro_randomize_delta の後 10 行以内に注入の行がない")
    indent = re.match(r"\s*", lines[i_use]).group(0)
    call = (f'{indent}dlt = _repro_amplify_delta(dlt, g, getattr(self, "_repro_ctx", None) or {{}})  {TAG}')
    shutil.copy(PATH, PATH + ".bak_amp")
    new_lines = lines[:i_use] + [call] + lines[i_use:]
    new_lines = new_lines[:i_log] + FUNC.split("\n") + new_lines[i_log:]
    out = "\n".join(new_lines)
    if not re.search(r"^import sys\b", out, flags=re.M):
        out = out.replace("import os\n", "import os\nimport sys\n", 1)
    open(PATH, "w", encoding="utf-8").write(out)
    print(f"当てた:関数を {i_log + 1} 行目の前に、呼び出しを元の {i_use + 1} 行目の前に入れた(元は .bak_amp)")
    print("入れた呼び出し:" + call.strip())
    print("前後:\n" + "\n".join(lines[i_rand[0]: i_use + 1]))


if __name__ == "__main__":
    main()
