#!/usr/bin/env python
"""train_vision_latent_mas_codec_new.py に「保存済みの rollout で codec を学習する」修正を当てる(repro patch)。

環境変数 VW_TRAIN_LATENTS_DIR があるとき:
  - その probe のディレクトリ(VW の dump を PROBE=1 で回したもの)の *.pt から、
    senders.<VW_TRAIN_LATENTS_ROLE(既定 planner)>.latents([T, H]、codec の encoder に入る直前の rollout)と
    question を読み、問題文 → rollout の対応を作る
  - 学習の文(anchor_texts)をその問題文に置き換える(VW_TRAIN_LATENTS_EXCLUDE の jsonl の text は除く)
  - 学習の各 step で、rollout を計算する代わりに保存済みの rollout を encoder に入れる
  教師(「Message: {問題文} Acknowledge.」を読んだ状態)・生徒・損失は変えない。
環境変数がなければ元の動作。元のファイルは <ファイル>.bak_trainlat に残す。2 回目は何もしない。

  python apply_train_latents.py [train_vision_latent_mas_codec_new.py]
"""
import shutil
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "train_vision_latent_mas_codec_new.py"
src = open(path, encoding="utf-8").read()
MARK = "# repro patch: VW_TRAIN_LATENTS_DIR"
if MARK in src:
    print(f"[apply_train_latents] 既に当たっています: {path}")
    sys.exit(0)

old1 = """    H = _infer_hidden_size(wrapper)
    enc = LatentToUniversalEncoder(
"""
new1 = """    H = _infer_hidden_size(wrapper)

    # repro patch: VW_TRAIN_LATENTS_DIR(VW の dump で保存した rollout を encoder の入力にする)
    _lat_bank = None
    _lat_dir = os.environ.get("VW_TRAIN_LATENTS_DIR", "").strip()
    if _lat_dir:
        import glob as _glob
        _lat_role = os.environ.get("VW_TRAIN_LATENTS_ROLE", "planner").strip() or "planner"
        _lat_excl = set()
        _lat_ex_path = os.environ.get("VW_TRAIN_LATENTS_EXCLUDE", "").strip()
        if _lat_ex_path:
            with open(_lat_ex_path, encoding="utf-8") as _f:
                for _line in _f:
                    if _line.strip():
                        _o = json.loads(_line)
                        _lat_excl.add(_o["text"] if isinstance(_o, dict) else str(_o))
        _lat_bank = {}
        _n_files = _n_excl = _n_other_model = 0
        for _fp in sorted(_glob.glob(os.path.join(_lat_dir, "*.pt"))):
            _n_files += 1
            try:
                _rec = torch.load(_fp, map_location="cpu", weights_only=False)
            except Exception:
                continue
            if not isinstance(_rec, dict):
                continue
            _s = (_rec.get("senders") or {}).get(_lat_role) or {}
            _lt, _q = _s.get("latents"), _rec.get("question")
            if _lt is None or not _q:
                continue
            if str(_s.get("model", "")) != str(wrapper.model_name):
                _n_other_model += 1
                continue
            if _q in _lat_excl:
                _n_excl += 1
                continue
            _lat_bank[_q] = _lt.float()
        if _ddp_rank() == 0:
            _shapes = sorted({tuple(v.shape) for v in _lat_bank.values()})
            print(f"[codec-train][latents] {_lat_dir} role={_lat_role}: ファイル {_n_files}、使う問題 {len(_lat_bank)}、"
                  f"除いた問題 {_n_excl}、別のモデル {_n_other_model}、形 {_shapes}", flush=True)
        if len(_lat_bank) < 4:
            raise RuntimeError(f"VW_TRAIN_LATENTS_DIR={_lat_dir} から使える rollout が {len(_lat_bank)} 個しかありません")
        anchor_texts = sorted(_lat_bank)

    enc = LatentToUniversalEncoder(
"""

old2 = """        if rollout_mode == "token":
            latents = _sample_token_rollouts(
                wrapper,
                input_ids=teacher_ids,
"""
new2 = """        if _lat_bank is not None:  # repro patch: 保存済みの VW の rollout [B, 1, T, H]
            latents = torch.stack([_lat_bank[_t] for _t in batch_texts]).unsqueeze(1).to(device)
        elif rollout_mode == "token":
            latents = _sample_token_rollouts(
                wrapper,
                input_ids=teacher_ids,
"""

for o, n in ((old1, new1), (old2, new2)):
    c = src.count(o)
    if c != 1:
        sys.exit(f"[apply_train_latents][error] 置き換える場所が {c} 箇所あります(1 箇所のはず)。ファイルが想定と違います。")
    src = src.replace(o, n)

shutil.copy2(path, path + ".bak_trainlat")
open(path, "w", encoding="utf-8").write(src)
print(f"[apply_train_latents] 当てました: {path}(元は {path}.bak_trainlat)")
