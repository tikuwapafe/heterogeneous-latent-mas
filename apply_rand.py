#!/usr/bin/env python3
"""repro patch: 注入の delta を、大きさを揃えた乱数の向きに置き換える条件を足す (methods/vision_latent_mas_codec_new.py)。

  VW_INJECT_RANDOM=norm      トークンごとに、ランダムな向き (正規乱数) を本物の delta と同じノルムにしたもの
  VW_INJECT_RANDOM=moment    トークンごとに、本物の delta の要素の平均・標準偏差を持つ正規乱数
  VW_INJECT_RANDOM_PER=fixed (既定) どの問題でも同じ乱数 (本物の注入が問題によらずほぼ一定なのに合わせる)
                     problem 問題ごとに違う乱数 (問題文の sha1 キーから seed を作る)
  VW_INJECT_RANDOM_SEED=<n>  乱数の seed (既定 0)

gate は本物の値をそのまま使う (大きさは本物と同じで、向きだけが変わる)。
環境変数がなければ元の動作。Qwen など標準の経路 (InternVL・MiniCPM 以外) だけに効く。
probe の injections.<役割>.delta と gate log には、置き換えた後の delta が記録される (inject_random の欄も足す)。
元のファイルは .bak_rand に残す。

使い方 (リポジトリ直下で):
    python apply_rand.py --dry-run   # 変更箇所を表示するだけ
    python apply_rand.py
"""
import argparse
import shutil
import sys

PATH = "methods/vision_latent_mas_codec_new.py"

HELPER = '''# --- repro patch (apply_rand.py): 大きさを揃えた乱数の注入 ---
def _repro_randomize_delta(dlt: torch.Tensor, key: str) -> torch.Tensor:
    """VW_INJECT_RANDOM が設定されていれば、dlt [P, H] を同じ大きさの乱数に置き換える。"""
    mode = os.environ.get("VW_INJECT_RANDOM", "")
    if not mode:
        return dlt
    seed = int(os.environ.get("VW_INJECT_RANDOM_SEED", "0"))
    per = os.environ.get("VW_INJECT_RANDOM_PER", "fixed")
    if per == "problem":
        seed = (int(key, 16) if key else 0) ^ seed
    elif per != "fixed":
        raise ValueError(f"VW_INJECT_RANDOM_PER must be fixed or problem, got {per!r}")
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    x = dlt.detach().float().cpu()
    z = torch.randn(x.shape, generator=gen)
    if mode == "norm":
        z = z / z.norm(dim=-1, keepdim=True).clamp_min(1e-12) * x.norm(dim=-1, keepdim=True)
    elif mode == "moment":
        z = x.mean(dim=-1, keepdim=True) + x.std(dim=-1, keepdim=True) * z
    else:
        raise ValueError(f"VW_INJECT_RANDOM must be norm or moment, got {mode!r}")
    return z.to(device=dlt.device, dtype=dlt.dtype)


'''


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    src = open(PATH, encoding="utf-8").read()
    if "_repro_randomize_delta" in src:
        sys.exit("already patched (_repro_randomize_delta exists)")
    lines = src.split("\n")
    changes = []

    # 1. 関数を _repro_log の前に足す
    i_log = [i for i, l in enumerate(lines) if l.startswith("def _repro_log(")]
    if len(i_log) != 1:
        sys.exit(f"def _repro_log( found {len(i_log)} times")
    # 2. 標準の経路の dlt の行の直後に置き換えを足す (probe を記録する行の 1〜4 行前にある dlt の行)
    i_probe = [i for i, l in enumerate(lines) if "self._probe_add_injection(wrapper, g, dlt, base_img)" in l]
    if len(i_probe) != 1:
        sys.exit(f"_probe_add_injection(wrapper, g, dlt, base_img) found {len(i_probe)} times")
    cand = [i for i in range(i_probe[0] - 4, i_probe[0]) if "dlt = _resample_tokens(delta[b]" in lines[i]]
    if len(cand) != 1:
        sys.exit("dlt = _resample_tokens(delta[b] ... not found just above the probe line")
    i_dlt = cand[0]
    ind = lines[i_dlt][: len(lines[i_dlt]) - len(lines[i_dlt].lstrip())]
    new_dlt = (f"{ind}dlt = _repro_randomize_delta(dlt, (getattr(self, \"_repro_ctx\", None) or {{}}).get(\"key\", \"\"))"
               f"  # repro patch (apply_rand.py)")
    # 3. gate log と probe に inject_random を足す
    i_gl = [i for i, l in enumerate(lines) if '_rec["inject_scale"] = _repro_inject_scale()' in l]
    i_pf = [i for i, l in enumerate(lines) if 'rec["inject_scale"] = _repro_inject_scale()' in l and "_rec[" not in l]
    if len(i_gl) != 1 or len(i_pf) != 1:
        sys.exit(f"inject_scale lines: gate log {len(i_gl)}, probe {len(i_pf)} (expected 1 each)")

    def ind_of(i: int) -> str:
        return lines[i][: len(lines[i]) - len(lines[i].lstrip())]

    inserts = [  # (この行の後に入れる, 中身)  後ろから入れるので位置はずれない
        (i_dlt, [new_dlt]),
        (i_gl[0], [f'{ind_of(i_gl[0])}_rec["inject_random"] = os.environ.get("VW_INJECT_RANDOM", "")  # repro patch (apply_rand.py)']),
        (i_pf[0], [f'{ind_of(i_pf[0])}rec["inject_random"] = os.environ.get("VW_INJECT_RANDOM", "")  # repro patch (apply_rand.py)']),
        (i_log[0] - 1, HELPER.rstrip("\n").split("\n") + [""]),
    ]
    for after, new in sorted(inserts, key=lambda x: -x[0]):
        changes.append((after + 1, new))
        lines[after + 1:after + 1] = new
    for at, new in sorted(changes):
        print(f"--- line {at + 1}: insert {len(new)} line(s)")
        print("\n".join("  + " + l for l in new[:6]) + ("\n  + ..." if len(new) > 6 else ""))
    if args.dry_run:
        print("(dry run: not written)")
        return
    shutil.copy(PATH, PATH + ".bak_rand")
    open(PATH, "w", encoding="utf-8").write("\n".join(lines))
    print(f"patched {PATH} (backup {PATH}.bak_rand)")


if __name__ == "__main__":
    main()
