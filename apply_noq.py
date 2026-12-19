#!/usr/bin/env python3
"""repro patch: 問題文なしの judger (VW と TextMAS、GSM8K・sequential のみ)。

使い方 (リポジトリ直下で):
    python apply_noq.py --dry-run  # 当てられるかの確認だけ (何も変えない)
    python apply_noq.py            # 修正を当てる (元のファイルは *.bak_noq に残す。2 回目は何もしない)

変えるファイル:
    prompts.py                          末尾に build_judger_user_prompt_noq() を足すだけ (既存の関数は変えない)
    methods/vision_latent_mas_codec_new.py
    methods/text_mas.py

追加される環境変数 (どれも未設定なら元の動作):
    VW_JUDGER_NOQ=1                judger の user message を、問題文を含まない文面に差し替える (VW・TextMAS の両方)。
                                   system message は既存のまま。答えの形式の行 (#### <number>) も既存と同じ。
                                   GSM8K・sequential のプロンプト以外では止まる。
                                   最初の 1 問だけ、実際に judger に渡したメッセージをログに出す。
    TEXTMAS_CTX_LOAD=<preds.jsonl> TextMAS の前段 (planner・critic・refiner) を回さず、保存済みの preds.jsonl の
                                   "context" を judger に渡す (judger だけを回す)。VW_JUDGER_NOQ がなくても使える
                                   (その場合は既存の、問題文ありのプロンプト)。
    TEXTMAS_CTX_SHUFFLE_SEED=<n>   (LOAD と併用) 別の問題の context を渡す (Sattolo の巡回置換で、自分自身は選ばれない)。
    TEXTMAS_CTX_ZERO=1             (LOAD と併用) context を空にする (前段からの情報なし)。
    TEXTMAS_CTX_DUMP=<path>        TextMAS の各問題の {"question", "context"} を <path> に 1 行ずつ追記する
                                   (context = planner・critic・refiner の出力。切り詰める前の全文)。
                                   run.py の preds.jsonl には context が保存されないため。
                                   保存したファイルは、そのまま TEXTMAS_CTX_LOAD に渡せる。
"""
import argparse
import os
import shutil
import sys

PROMPTS_FILE = "prompts.py"
VW_FILE = "methods/vision_latent_mas_codec_new.py"
TM_FILE = "methods/text_mas.py"
MARK = "repro patch (apply_noq.py)"

# ---------------------------------------------------------------- prompts.py (末尾に追加)
PROMPTS_ADD = r'''


# --- repro patch (apply_noq.py): 問題文なしの judger。VW_JUDGER_NOQ=1 のときだけ methods から呼ばれる ---
def build_judger_user_prompt_noq(channel: str, task: str, context: str = "", args=None) -> str:
    """judger の user message (問題文なし)。channel は "latent" (VW) か "text" (TextMAS)。
    答えの形式の行は、既存の sequential の judger と同じ。"""
    if task != "gsm8k":
        raise NotImplementedError(f"VW_JUDGER_NOQ=1 supports gsm8k only (got task={task})")
    answer_line = "At the end, output the final answer on a single line as: #### <number>."
    common = (
        "Using only the information you received from the other agents, work out the question and solve it. "
        "If you are unsure, still give your best guess.\n\n"
        "You must reason step-by-step without outputting other irrelevant information.\n\n"
        f"{answer_line}\n"
    )
    if channel == "latent":
        return (
            "\nYou are the final solver agent in a multi-agent system. The other agents have already read a math "
            "question and passed their reasoning to you as latent information. The question itself is not shown "
            "to you.\n\n" + common
        )
    if channel == "text":
        ctx = _truncate_ctx(context, args)
        return (
            "\nYou are the final solver agent in a multi-agent system. The other agents have already read a math "
            "question and passed their reasoning to you as the text below. The question itself is not shown "
            "to you.\n\n"
            f"Messages from Previous Agents:\n{ctx}\n\n" + common
        )
    raise ValueError(f"unknown channel: {channel}")
'''

# ---------------------------------------------------------------- methods 共通の小さな関数
COMMON_HELPERS = r'''
# --- repro patch (apply_noq.py): 問題文なしの judger ---
def _noq_on() -> bool:
    return os.environ.get("VW_JUDGER_NOQ", "") == "1"


def _noq_replace_user(messages, new_user_content: str, question: str):
    """既存のメッセージの user だけを差し替える (system はそのまま)。user が 1 つでなければ止まる。"""
    users = [i for i, m in enumerate(messages) if m.get("role") == "user"]
    if len(users) != 1:
        raise RuntimeError(f"VW_JUDGER_NOQ=1: expected exactly 1 user message, got {len(users)}")
    old = messages[users[0]].get("content")
    if not (isinstance(old, str) and question and question in old):
        raise RuntimeError("VW_JUDGER_NOQ=1: the original judger prompt does not contain the question as text")
    out = [dict(m) for m in messages]
    out[users[0]]["content"] = new_user_content
    return out
'''

TM_HELPERS = r'''

def _tm_key(question: str) -> str:
    return hashlib.sha1(question.encode("utf-8")).hexdigest()[:16]


def _tm_load_contexts():
    """TEXTMAS_CTX_LOAD が未設定なら None。設定されていれば {問題のキー: judger に渡す context}。"""
    path = os.environ.get("TEXTMAS_CTX_LOAD", "")
    if not path:
        return None
    keys, ctx = [], {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if "question" not in rec or "context" not in rec:
                raise KeyError(f"{path}: each line needs 'question' and 'context' (got keys {sorted(rec)[:12]})")
            k = _tm_key(rec["question"])
            if k not in ctx:
                keys.append(k)
            ctx[k] = rec["context"]
    if os.environ.get("TEXTMAS_CTX_ZERO", "") == "1":
        print(f"[repro-patch] TextMAS judger only, context = empty ({len(keys)} problems)", flush=True)
        return {k: "" for k in keys}
    seed_raw = os.environ.get("TEXTMAS_CTX_SHUFFLE_SEED", "")
    if seed_raw:
        if len(keys) < 2:
            raise ValueError("Shuffling needs at least 2 problems.")
        perm = list(range(len(keys)))
        rng = random.Random(int(seed_raw))
        for i in range(len(perm) - 1, 0, -1):  # Sattolo: 自分自身は選ばれない
            j = rng.randrange(i)
            perm[i], perm[j] = perm[j], perm[i]
        print(f"[repro-patch] TextMAS judger only, context = other problem (seed {seed_raw}, {len(keys)} problems)",
              flush=True)
        return {keys[i]: ctx[keys[perm[i]]] for i in range(len(keys))}
    print(f"[repro-patch] TextMAS judger only, context = own ({len(keys)} problems)", flush=True)
    return ctx
'''

# (ファイル, 置き換え前, 置き換え後, 想定する出現回数)
EDITS = [
    # ---- VW ----
    (VW_FILE,
     "from prompts import (\n"
     "    build_agent_message_hierarchical_latent_mas,\n"
     "    build_agent_message_sequential_latent_mas,\n"
     ")\n",
     "from prompts import (\n"
     "    build_agent_message_hierarchical_latent_mas,\n"
     "    build_agent_message_sequential_latent_mas,\n"
     "    build_judger_user_prompt_noq,  # " + MARK + "\n"
     ")\n",
     1),
    (VW_FILE,
     "def _repro_probe_dir() -> str:\n",
     COMMON_HELPERS.lstrip("\n") + "\n\ndef _repro_probe_dir() -> str:\n",
     1),
    (VW_FILE,
     '        messages = self._build_agent_messages("judger", question, memory_placeholder="")\n',
     '        messages = self._build_agent_messages("judger", question, memory_placeholder="")\n'
     '        if _noq_on():  # ' + MARK + ': judger は問題文を見ない\n'
     '            if str(self.mode).lower() == "hierarchical":\n'
     '                raise NotImplementedError("VW_JUDGER_NOQ=1 supports the sequential prompt only")\n'
     '            messages = _noq_replace_user(\n'
     '                messages, build_judger_user_prompt_noq("latent", self.args.task, "", self.args), question)\n'
     '            if not getattr(self, "_noq_printed", False):\n'
     '                print("[repro-patch] VW_JUDGER_NOQ=1 judger messages: "\n'
     '                      + json.dumps(messages, ensure_ascii=False, default=str)[:4000], flush=True)\n'
     '                self._noq_printed = True\n',
     1),
    # ---- TextMAS ----
    (TM_FILE,
     "from prompts import build_agent_messages_hierarchical_text_mas, build_agent_messages_sequential_text_mas\n",
     "from prompts import build_agent_messages_hierarchical_text_mas, build_agent_messages_sequential_text_mas\n"
     "from prompts import build_judger_user_prompt_noq  # " + MARK + "\n",
     1),
    (TM_FILE,
     "import argparse\n",
     "import argparse\nimport hashlib\nimport json\nimport os\nimport random\n" + COMMON_HELPERS + TM_HELPERS,
     1),
    (TM_FILE,
     "        self.agent_model_indices = self._assign_models_to_agents()\n",
     "        self.agent_model_indices = self._assign_models_to_agents()\n"
     "        self._tm_ctx_map = _tm_load_contexts()  # " + MARK + "\n"
     "        self._noq_printed = False\n",
     1),
    (TM_FILE,
     "        stop_regexes = get_stop_regexes(self.task)\n",
     "        stop_regexes = get_stop_regexes(self.task)\n"
     "        if self._tm_ctx_map is not None:  # " + MARK + ": 保存した前段の context を使う\n"
     "            for idx, item in enumerate(items):\n"
     "                k = _tm_key(item[\"question\"])\n"
     "                if k not in self._tm_ctx_map:\n"
     "                    raise KeyError(f\"question key {k} is not in TEXTMAS_CTX_LOAD\")\n"
     "                contexts[idx] = self._tm_ctx_map[k]\n"
     "                history_contexts[idx] = contexts[idx]\n",
     1),
    (TM_FILE,
     "        for agent_idx, agent in enumerate(self.agents):\n"
     "            model_idx = self.agent_model_indices[agent_idx]\n",
     "        for agent_idx, agent in enumerate(self.agents):\n"
     "            if self._tm_ctx_map is not None and agent.role != \"judger\":\n"
     "                continue  # " + MARK + ": 前段は回さない\n"
     "            model_idx = self.agent_model_indices[agent_idx]\n",
     1),
    (TM_FILE,
     "            prompts, input_ids, attention_mask, tokens_batch = wrapper.prepare_chat_batch(\n",
     "            if agent.role == \"judger\" and _noq_on():  # " + MARK + ": judger は問題文を見ない\n"
     "                if self.args.prompt == \"hierarchical\":\n"
     "                    raise NotImplementedError(\"VW_JUDGER_NOQ=1 supports the sequential prompt only\")\n"
     "                batch_messages = [\n"
     "                    _noq_replace_user(\n"
     "                        m, build_judger_user_prompt_noq(\"text\", self.task, safe_contexts[i], self.args),\n"
     "                        items[i][\"question\"])\n"
     "                    for i, m in enumerate(batch_messages)\n"
     "                ]\n"
     "                if not self._noq_printed:\n"
     "                    print(\"[repro-patch] VW_JUDGER_NOQ=1 judger messages: \"\n"
     "                          + json.dumps(batch_messages[0], ensure_ascii=False, default=str)[:4000], flush=True)\n"
     "                    self._noq_printed = True\n"
     "            prompts, input_ids, attention_mask, tokens_batch = wrapper.prepare_chat_batch(\n",
     1),
    (TM_FILE,
     "        infer_end = time.time()\n",
     "        _ctx_dump = os.environ.get(\"TEXTMAS_CTX_DUMP\", \"\")  # " + MARK + ": 前段の出力を保存\n"
     "        if _ctx_dump:\n"
     "            os.makedirs(os.path.dirname(os.path.abspath(_ctx_dump)), exist_ok=True)\n"
     "            with open(_ctx_dump, \"a\", encoding=\"utf-8\") as _f:\n"
     "                for idx, item in enumerate(items):\n"
     "                    _f.write(json.dumps({\"question\": item[\"question\"], \"context\": history_contexts[idx]},\n"
     "                                        ensure_ascii=False) + \"\\n\")\n"
     "        infer_end = time.time()\n",
     1),
]

APPENDS = [(PROMPTS_FILE, PROMPTS_ADD)]
FILES = (PROMPTS_FILE, VW_FILE, TM_FILE)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    texts = {}
    for path in FILES:
        if not os.path.exists(path):
            sys.exit(f"not found: {path} (run this from the repository root)")
        with open(path, encoding="utf-8") as f:
            texts[path] = f.read()
    patched = [p for p in FILES if MARK in texts[p]]
    if patched:
        if len(patched) == len(FILES):
            print("already patched (nothing to do)")
            return
        sys.exit(f"partially patched ({patched}); restore the *.bak_noq files first")
    if "def build_judger_user_prompt_noq" in texts[PROMPTS_FILE]:
        sys.exit("prompts.py already defines build_judger_user_prompt_noq; nothing was changed")

    new = dict(texts)
    for path, old, rep, count in EDITS:
        n = new[path].count(old)
        if n != count:
            sys.exit(f"{path}: expected {count} occurrence(s) of:\n{old}\nfound {n}. Nothing was changed.")
        new[path] = new[path].replace(old, rep)
    for path, add in APPENDS:
        new[path] = new[path].rstrip("\n") + add

    for path in FILES:
        compile(new[path], path, "exec")  # 構文の確認

    if args.dry_run:
        print("dry run: all edits apply cleanly. Nothing was changed.")
        return
    for path in FILES:
        shutil.copy2(path, path + ".bak_noq")
        with open(path, "w", encoding="utf-8") as f:
            f.write(new[path])
        print(f"patched: {path} (backup: {path}.bak_noq)")


if __name__ == "__main__":
    main()
