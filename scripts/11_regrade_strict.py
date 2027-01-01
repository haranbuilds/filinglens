"""Re-grade saved SEC-test predictions with a strict grader. Makes no API calls.

Run from the repo root:  uv run python -m scripts.11_regrade_strict
"""

import json
import re
from collections import Counter
from pathlib import Path

from evals.grader import SCALE_FACTORS, extract_scaled_numbers, grade_numeric_answer, is_abstention

TESTS = Path("evals/test_v2.jsonl")
PREDS = Path("results/.ckpt_v2_final_test_v2.jsonl")
OUT = Path("results/v2_strict_regrade.json")

# A verifier-formatted answer is a headline, then optionally " (...)". The bracket holds
# the model's prose (published run) or the formula and operands (current code).
HEADLINE_RE = re.compile(r"^\s*(\$?-?\d+(?:\.\d+)?%?(?: (?:billion|million|thousand|times))?)(?= \(|\s*$)")


def grade_strict(pred: str, gold: str, question: str) -> str:
    """Return "correct", "wrong" or "review" (a person has to decide)."""
    gold_nums = extract_scaled_numbers(gold, strip_dates=True)
    if not gold_nums:
        return "review"
    g_val, g_tol, g_pct = gold_nums[0]  # g_tol: half of the gold's last printed digit
    if g_val != 0 and is_abstention(pred):
        return "wrong"

    headline = HEADLINE_RE.match(pred)
    if headline:
        nums = extract_scaled_numbers(headline.group(1))
    else:  # free text
        nums = extract_scaled_numbers(pred, strip_dates=True)
    if not nums:
        return "wrong"
    if len(nums) > 1:  # no single headline number
        return "review"

    p_val, _, p_pct = nums[0]
    if p_pct != g_pct and abs(g_val) > 1:
        return "wrong"

    # A scale from the question counts only when the gold answer states none.
    mults = [1]
    if not any(word in gold.lower() for word in SCALE_FACTORS):
        mults += [m for word, m in SCALE_FACTORS.items() if word in question.lower()]
    return "correct" if any(abs(p_val - g_val * m) <= g_tol * m for m in mults) else "wrong"


def main() -> None:
    if not PREDS.exists():
        raise SystemExit(f"{PREDS} not found. Run evals/run_test_v2.py first.")

    preds = {}
    for line in PREDS.read_text("utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            preds[rec["key"]] = rec["pred"]

    rows = []
    for line in TESTS.read_text("utf-8").splitlines():
        if not line.strip():
            continue
        q = json.loads(line)
        pred = preds[f"q:{q['financebench_id']}"]
        old = grade_numeric_answer(pred, q["answer"], q["question"])
        if old is None:  # not counted as numeric by the published run
            continue
        rows.append({
            "id": q["financebench_id"],
            "type": q["question_type"],
            "question": q["question"],
            "gold": q["answer"],
            "pred": pred,
            "old_correct": old,
            "strict": grade_strict(pred, q["answer"], q["question"]),
        })

    strict = Counter(r["strict"] for r in rows)
    summary = {
        "scored": len(rows),
        "old_correct": sum(r["old_correct"] for r in rows),
        "strict_correct": strict["correct"],
        "strict_wrong": strict["wrong"],
        "needs_review": strict["review"],
        "qualitative_counted_as_numeric": sum(r["type"] == "qualitative" for r in rows),
    }
    to_check = [r for r in rows if r["strict"] == "review" or r["old_correct"] != (r["strict"] == "correct")]
    OUT.write_text(json.dumps({"summary": summary, "check_by_hand": to_check}, indent=2), "utf-8")
    print(json.dumps(summary, indent=2))
    print(f"{len(to_check)} rows to check by hand: {OUT}")


if __name__ == "__main__":
    main()
