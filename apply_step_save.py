#!/usr/bin/env python3
"""train_vision_latent_mas_codec_new.py に「N step ごとに途中の codec を保存する」処理を足す。

環境変数 VW_SAVE_EVERY=<N>(0 か未設定なら何もしない = 元の動作)と VW_SAVE_DIR=<保存先> で使う。
保存するのは、その時点の encoder・decoder の重み(float32)と設定で、形式は学習スクリプトの
codec チェックポイントと同じ(1 モデル分、写像は単位行列、is_partial=True、"step" を追加)。
optimizer の状態は保存しない(途中から再開はできない。測定用)。

使い方(リポジトリの直下で。2 回目は何もしない):
  python apply_step_save.py
元のファイルは train_vision_latent_mas_codec_new.py.bak_stepsave に残る。
"""
import shutil
import sys

PATH = "train_vision_latent_mas_codec_new.py"
MARK = "# repro patch: VW_SAVE_EVERY"
ANCHOR = "        opt.step()\n"
PATCH = ANCHOR + """
        """ + MARK + """(N step ごとに途中の codec を保存)
        _save_every = int(os.environ.get("VW_SAVE_EVERY", "0") or 0)
        if _save_every > 0 and ((_step + 1) % _save_every) == 0 and _ddp_rank() == 0:
            _save_dir = os.environ.get("VW_SAVE_DIR", "").strip() or "codec_steps"
            _enc_m = enc.module if hasattr(enc, "module") else enc
            _dec_m = dec.module if hasattr(dec, "module") else dec
            _name = wrapper.model_name
            _ck = _build_codec_checkpoint(
                model_names=[_name],
                ref_model_name=_name,
                cfg=cfg,
                encoders={_name: {k: v.detach().float().cpu() for k, v in _enc_m.state_dict().items()}},
                decoders={_name: {k: v.detach().float().cpu() for k, v in _dec_m.state_dict().items()}},
                align=_identity_alignment(model_names=[_name], codec_dim=int(cfg.vision_codec_dim), ref_idx=0, ref_name=_name),
                is_partial=True,
            )
            _ck["step"] = int(_step + 1)
            _short = _name.rstrip("/").split("/")[-1]
            _p = os.path.join(_save_dir, f"{_short}_step{_step + 1:05d}.pt")
            _atomic_torch_save(_ck, _p)
            print(f"[codec-train][step-save] {_p}", flush=True)
"""


def main():
    src = open(PATH, encoding="utf-8").read()
    if MARK in src:
        print("[skip] すでに入っています")
        return
    if src.count(ANCHOR) != 1:
        sys.exit(f"[error] 挿入位置 {ANCHOR.strip()!r} が {src.count(ANCHOR)} か所あります(1 か所のはず)")
    for need in ("import os", "def _build_codec_checkpoint", "def _identity_alignment", "def _atomic_torch_save"):
        if need not in src:
            sys.exit(f"[error] {need!r} が見つかりません")
    shutil.copy2(PATH, PATH + ".bak_stepsave")
    open(PATH, "w", encoding="utf-8").write(src.replace(ANCHOR, PATCH, 1))
    compile(open(PATH, encoding="utf-8").read(), PATH, "exec")
    print(f"[done] {PATH} に追加しました(元は {PATH}.bak_stepsave)")


if __name__ == "__main__":
    main()
