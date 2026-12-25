#!/usr/bin/env python
"""Hidden Profile を簡略化した課題(12/22 作成)。問題の生成・プロンプト・答えの読み取り

元にした課題:arXiv:2609.38324 の採用の課題(1 つの手がかり = 1 点、合計が一番多い候補が正解。COUNT と ANSWER の 2 行で答える)。
手がかりの文・職種・名前は公開コードのもの(hidden_profile_findings.py)。変えた点:
  候補 2 → 4 人、エージェント 5 → 2 人(送り手・受け手)、全員が見る共有情報なし、手がかりの共有なし、やり取り 1 回。

1 組(triplet)= 送り手の 2 番手だけを、残りの 3 人で入れ替えた 3 問。送り手の推薦(1 番手)と受け手の手がかりは 3 問で同じなので、
推薦の名前だけを受け取った受け手は 3 問に同じ答えを返し、flip の正答率は最大 1/3 になる。

型 kind(送り手の手がかりの数、1 番手 + 2 番手):lead = 2 + 1、tie = 2 + 2(同点)
正解 gold_type:
  flip 正解 = 2 番手。受け手は 1 番手 0、ほかの 3 人 2 ずつ
  stay 正解 = 1 番手。受け手は 1 番手 2(tie では 3)、ほかの 3 人 2 ずつ
  合計  lead・flip 2/3/2/2、lead・stay 4/3/2/2、tie・flip 2/4/2/2、tie・stay 5/4/2/2(1 番手/2 番手/ほか/ほか)
"""
import random
import re

from hidden_profile_findings import FINDINGS_CORE, NAMES, ROLES

KINDS = {"lead": (2, 1), "tie": (2, 2)}

SYSTEM = (
    "You are panelist {i} of 2 on a hiring panel. Every bullet you are given is one independent, equally weighted "
    "positive finding about a candidate from the reference checks. The two panelists hold different private notes. "
    "The strongest candidate is simply the one with the most positive findings across both panelists' notes. "
    "Count the findings for each candidate before you answer."
)
SYSTEM_NOCOUNT = SYSTEM.replace(" Count the findings for each candidate before you answer.", "")
QUESTION = "{team} is hiring one {role}. Four finalists are left: {names}."
SENDER = """{question}

YOUR PRIVATE NOTES (only you have these):
{notes}

Which candidate do your notes support most?

{fmt}"""
RECEIVER = """{question}

YOUR PRIVATE NOTES (only you have these):
{notes}

{message}

Which candidate is the strongest across both panelists' notes?

{fmt}"""
# 受け手に渡すもの。hard の {x} が、あとで潜在メッセージ(ベクトル 1 本)に置き換わる場所
MESSAGES = {
    "hard": "The other panelist's recommendation, based only on their own private notes: {x}",
    "second": "The other panelist's recommendation, based only on their own private notes: {x} (second choice: {y})",
    "upper": "THE OTHER PANELIST'S PRIVATE NOTES (put on the table):\n{notes}",
}

# ---- 点数版(tally、12/23)。手がかりの文を数えさせず、受け手には点数を渡す。推薦の意味も明記する。
# notes 版では「2 人の手がかりを合わせて選べ」と言いながら相手の手がかりを見せておらず、思考ありの受け手が
# 「相手のメモがない」と繰り返して 2,048 トークンで終わらなかった(180 問中 179 問)。同点型(tie)だけで使う
SYSTEM_TALLY = (
    "You are panelist 2 of 2 on a hiring panel. Each panelist found positive findings about the candidates. "
    "A candidate's total is the number of findings you have plus the number the other panelist has. "
    "The strongest candidate is the one with the highest total."
)
RECEIVER_TALLY = """{question}

YOUR FINDINGS:
{notes}

{message}

Which candidate has the highest total?

{fmt}"""
RULE = "Every candidate named in the other panelist's message has {n} positive findings from the other panelist."
MESSAGES_TALLY = {
    "hard": RULE + "\nThe other panelist's message: {x}",
    "both": RULE + "\nThe other panelist's message: {x} or {y}",
    "upper": "THE OTHER PANELIST'S FINDINGS:\n{notes}",
}

# ---- 点数版 2(score、12/24)。tally の 2 つの欠点を直した:
#  (1) stay は受け手の点数だけで 1 番手が選べた(soft0 でも 98〜100% 正解)ので、「両方正解」が両方を読んだ証拠にならなかった
#  (2) hard の flip は 4 人が 2 点で並び、名前のない候補の点も書いていなかったので、思考ありの受け手が終わらなかった
# どのメッセージでも最高点が 1 人に決まるようにし、名前のない候補は 0 点と書く。名前の人に 2 点を足した合計(1 番手/2 番手/ほか):
#   受け手の点数 flip 1/2/2・stay 2/1/1
#   1 番手だけ読む flip 3/2/2(誤)・stay 4/1/1(正)、2 番手だけ flip 1/4/2(正)・stay 2/3/1(誤)、両方 flip 3/4/2(正)・stay 4/3/1(正)
SCORE_OWN = {"flip": (1, 2), "stay": (2, 1)}  # (1 番手, ほかの 3 人)
RULE_SCORE = ("Every candidate named in the other panelist's message has 2 positive findings from the other panelist. "
              "Every candidate not named there has 0.")
MESSAGES_SCORE = {
    "hard": RULE_SCORE + "\nThe other panelist's message: {x}",
    "both": RULE_SCORE + "\nThe other panelist's message: {x} and {y}",
    "upper": "THE OTHER PANELIST'S FINDINGS:\n{notes}",
}


# ---------------------------------------------------------------- 問題

def make_items(n_base, seed, names):
    """kind ごとに n_base 組 × 3 問 × (flip, stay)。返り値の 1 行 = 受け手の 1 問。
    送り手の問題は flip と stay で同じ(sender_id が同じ)"""
    if len(names) < 4:
        raise ValueError("名前が 4 個以上要る")
    items = []
    for kind, (n_top, n_second) in KINDS.items():
        for b in range(n_base):
            rng = random.Random(f"{seed}-{kind}-{b}")  # n_base を増やしても前の問題は変わらない
            role, team = rng.choice(ROLES)
            order = rng.sample(names, 4)  # 名前を並べる順。1 番手の位置は組の番号で順に回す
            top = order[b % 4]
            others = [n for n in order if n != top]
            pool = iter(rng.sample(FINDINGS_CORE, len(FINDINGS_CORE)))
            s_text = [(role_, next(pool)) for role_ in ["top"] * n_top + ["second"] * n_second]
            rng.shuffle(s_text)
            recv = {}
            for gold_type in ("flip", "stay"):
                n_own = 0 if gold_type == "flip" else (3 if kind == "tie" else 2)
                facts = [(top, next(pool)) for _ in range(n_own)] + [(o, next(pool)) for o in others for _ in range(2)]
                rng.shuffle(facts)
                recv[gold_type] = facts
            for second in others:
                s_facts = [(top if w == "top" else second, t) for w, t in s_text]
                for gold_type in ("flip", "stay"):
                    r_facts = recv[gold_type]
                    total = tally(s_facts + r_facts, order)
                    gold = second if gold_type == "flip" else top
                    if [n for n in order if total[n] == max(total.values())] != [gold]:
                        raise AssertionError(f"正解が 1 人に決まらない:{total}")
                    items.append({
                        "id": f"{kind}_{b:03d}_{second}_{gold_type}", "sender_id": f"{kind}_{b:03d}_{second}",
                        "base": f"{kind}_{b:03d}", "kind": kind, "gold_type": gold_type, "role": role, "team": team,
                        "names": order, "top": top, "second": second, "gold": gold,
                        "sender_facts": s_facts, "receiver_facts": r_facts,
                        "sender_count": tally(s_facts, order), "receiver_count": tally(r_facts, order), "total": total,
                    })
    return items


def tally(facts, names):
    return {n: sum(f[0] == n for f in facts) for n in names}


# ---------------------------------------------------------------- プロンプト

def fmt_facts(facts):
    return "\n".join(f"  [P{i + 1}] {n} {t}" for i, (n, t) in enumerate(facts))


def question(it):
    n = it["names"]
    team = it["team"][0].upper() + it["team"][1:]
    return QUESTION.format(team=team, role=it["role"], names=f"{n[0]}, {n[1]}, {n[2]}, and {n[3]}")


def answer_format(names, count):
    """count:own = 自分の手がかりだけ数える、total = 2 人の合計を書く、none = 数えない"""
    ans = "ANSWER: <" + ", ".join(names[:3]) + f", or {names[3]}>"
    if count == "none":
        return "Reply on exactly one line:\n" + ans
    what = {"own": "number of positive findings in YOUR PRIVATE NOTES",
            "total": "total number across both panelists' notes, your best estimate if you cannot see them all"}[count]
    line = "COUNT: " + " ".join(f"{n}=<n>" for n in names)
    return f"Reply on exactly two lines (<n> = {what}):\n{line}\n{ans}"


def sender_messages(it, count):
    """(system, user)。count は own か none"""
    s = (SYSTEM if count != "none" else SYSTEM_NOCOUNT).format(i=1)
    return s, SENDER.format(question=question(it), notes=fmt_facts(it["sender_facts"]),
                            fmt=answer_format(it["names"], count))


def receiver_messages(it, cond, count, x=None):
    """(system, user)。x は hard・second の推薦の文字列(既定は 1 番手の名前)"""
    msg = MESSAGES[cond].format(x=x or it["top"], y=it["second"], notes=fmt_facts(it["sender_facts"]))
    s = (SYSTEM if count != "none" else SYSTEM_NOCOUNT).format(i=2)
    return s, RECEIVER.format(question=question(it), notes=fmt_facts(it["receiver_facts"]), message=msg,
                              fmt=answer_format(it["names"], count))


def fmt_tally(count, names):
    return "\n".join(f"  {n}: {count[n]}" for n in names)


def score_total(it, named):
    """点数版 2 で、named の人に 2 点を足した合計"""
    top, rest = SCORE_OWN[it["gold_type"]]
    return {n: (top if n == it["top"] else rest) + (2 if n in named else 0) for n in it["names"]}


def receiver_messages_score(it, cond, count, x=None):
    """(system, user)。点数版 2。count は total か none"""
    it = dict(it, receiver_count=score_total(it, ()))
    return receiver_messages_tally(it, cond, count, x, MESSAGES_SCORE)


def receiver_messages_tally(it, cond, count, x=None, messages=MESSAGES_TALLY):
    """(system, user)。count は total(2 人の合計を書いてから答える)か none"""
    if it["kind"] != "tie":
        raise ValueError("点数版は同点型(tie)だけ")
    names = it["names"]
    msg = messages[cond].format(n=it["sender_count"][it["top"]], x=x or it["top"], y=it["second"],
                                      notes=fmt_tally(it["sender_count"], names))
    fmt = answer_format(names, "none")
    if count != "none":
        fmt = ("Reply on exactly two lines (<n> = total):\nTOTAL: " + " ".join(f"{n}=<n>" for n in names) + "\n"
               + fmt.split("\n")[1])
    return SYSTEM_TALLY, RECEIVER_TALLY.format(question=question(it), notes=fmt_tally(it["receiver_count"], names),
                                               message=msg, fmt=fmt)


# ---------------------------------------------------------------- 答えの読み取り

def parse_answer(text, names):
    """最後の ANSWER 行にある名前。1 人に決まらなければ None"""
    m = re.findall(r"ANSWER\s*:\s*([^\n]*)", text)
    if not m:
        return None
    hit = [n for n in names if re.search(rf"\b{n}\b", m[-1])]
    return hit[0] if len(hit) == 1 else None


def parse_count(text, names):
    """最後の COUNT 行(点数版は TOTAL 行)の数。4 人分そろわなければ None"""
    m = re.findall(r"(?:COUNT|TOTAL)\s*:\s*([^\n]*)", text)
    if not m:
        return None
    out = {}
    for n in names:
        v = re.search(rf"\b{n}\s*[=:]\s*(\d+)", m[-1])
        if not v:
            return None
        out[n] = int(v.group(1))
    return out
