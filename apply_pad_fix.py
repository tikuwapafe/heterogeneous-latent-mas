"""padding の不具合の修正パッチ (VW_PAD_FIX=1 のときだけ有効。未設定なら元の動作)。リポジトリの直下で:
  python apply_pad_fix.py

直すところ
  1. models.py の generate_latent_batch:
     rollout の各ステップのマスクを torch.ones で作り直さず、プロンプトのマスク (左 padding が 0) に 1 を足していく。
  2. 学習スクリプト・codec_transfer.py の「最後のトークンの位置」:
     (mask.sum(dim=1) - 1) は右 padding 用の計算。左 padding でも正しい「最後の 1 の位置」に置き換える。
元のファイルは *.bak_padfix に残す。2 回目の実行は何もしない。
"""
import re
import shutil
import sys

MODELS = "models.py"
TARGETS = ["train_vision_latent_mas_codec_new.py", "repro/codec_transfer.py"]
REPORT_ONLY = ["methods/vision_latent_mas_codec_new.py", "merge_vision_codec_checkpoints.py"]
MARK = "VW_PAD_FIX"


def backup(p):
    shutil.copy2(p, p + ".bak_padfix")


def patch_models():
    s = open(MODELS).read()
    if MARK in s:
        print(f"[skip] {MODELS} はすでに修正済み")
        return
    a = ("        outputs = text_model(**fwd)\n"
         "        past = outputs.past_key_values\n"
         "\n"
         "        last_hidden = outputs.hidden_states[-1][:, -1, :]")
    b = ("            past_len = _past_length(past)\n"
         "            latent_mask = torch.ones(\n"
         "                (latent_embed.shape[0], past_len + 1),\n"
         "                dtype=torch.long,\n"
         "                device=self.device,\n"
         "            )")
    if s.count(a) != 1 or s.count(b) != 1:
        sys.exit(f"[error] {MODELS} の想定した箇所が見つからない (a={s.count(a)}, b={s.count(b)})。何も変更していない")
    s = s.replace(a, a + "\n"
                  "        # repro patch: VW_PAD_FIX=1 なら、rollout のマスクに左 padding の 0 を残す\n"
                  "        _pad_fix = os.environ.get(\"VW_PAD_FIX\", \"\") == \"1\"\n"
                  "        _run_mask = attention_mask.to(dtype=torch.long)")
    s = s.replace(b, "            past_len = _past_length(past)\n"
                  "            if _pad_fix:\n"
                  "                _run_mask = torch.cat(\n"
                  "                    [_run_mask, torch.ones((_run_mask.shape[0], 1), dtype=torch.long, device=_run_mask.device)], dim=-1)\n"
                  "                if _run_mask.shape[1] != past_len + 1:\n"
                  "                    raise RuntimeError(f\"VW_PAD_FIX: mask length {_run_mask.shape[1]} != past_len + 1 = {past_len + 1}\")\n"
                  "                latent_mask = _run_mask\n"
                  "            else:\n"
                  "                latent_mask = torch.ones(\n"
                  "                    (latent_embed.shape[0], past_len + 1),\n"
                  "                    dtype=torch.long,\n"
                  "                    device=self.device,\n"
                  "                )")
    backup(MODELS)
    open(MODELS, "w").write(s)
    print(f"[ok] {MODELS}: generate_latent_batch のマスクを修正")


HELPER = '''
def _vw_last_pos(mask):
    """repro patch: 各行の最後の有効トークンの位置。VW_PAD_FIX=1 なら左右どちらの padding でも正しい。"""
    import os as _os
    if _os.environ.get("VW_PAD_FIX", "") == "1":
        m = (mask != 0).long()
        return (m.shape[1] - 1 - m.flip(1).argmax(dim=1)).long()
    return (mask.sum(dim=1) - 1).long()

'''
PAT = re.compile(r"\((\w+)\.sum\(dim=1\) - 1\)\.long\(\)")


def patch_lastpos(p):
    try:
        s = open(p).read()
    except FileNotFoundError:
        print(f"[skip] {p} がない")
        return
    if MARK in s:
        print(f"[skip] {p} はすでに修正済み")
        return
    hits = [(i + 1, l.strip()) for i, l in enumerate(s.splitlines()) if PAT.search(l)]
    if not hits:
        print(f"[info] {p}: (mask.sum(dim=1) - 1).long() の形は見つからない。変更なし")
        return
    s = PAT.sub(lambda m: f"_vw_last_pos({m.group(1)})", s)
    lines = s.splitlines(keepends=True)
    k = max(i for i, l in enumerate(lines[:200]) if l.startswith(("import ", "from ")))
    lines.insert(k + 1, HELPER)
    backup(p)
    open(p, "w").write("".join(lines))
    for n, l in hits:
        print(f"[ok] {p}:{n}  {l}  → _vw_last_pos(...)")


def report(p):
    try:
        s = open(p).read()
    except FileNotFoundError:
        return
    pats = ["sum(dim=1) - 1", "sum(1) - 1", "torch.ones((", "latent_mask"]
    for i, l in enumerate(s.splitlines()):
        if any(x in l for x in pats):
            print(f"[確認だけ] {p}:{i + 1}  {l.strip()}")


if __name__ == "__main__":
    patch_models()
    for t in TARGETS:
        patch_lastpos(t)
    print("\n以下は変更していない (1 問ずつ処理する箇所なら問題なし。複数文をまとめる箇所があれば知らせてください):")
    for t in REPORT_ONLY:
        report(t)
