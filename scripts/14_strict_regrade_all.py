"""Strict headline-only re-grading across FinanceBench (v0, v1, dev_v2) and SEC test_v2."""

import importlib
import json
from collections import Counter
from pathlib import Path

from evals.grader import grade_numeric_answer

grade_strict = importlib.import_module("scripts.11_regrade_strict").grade_strict


def regrade_split(questions: list[dict], ckpt_path: Path) -> dict | None:
    if not ckpt_path.exists():
        return None
    preds = {
        json.loads(l)["key"]: json.loads(l)["pred"]
        for l in ckpt_path.read_text("utf-8").splitlines()
        if l.strip()
    }
    counts = Counter()
    old_hits = 0
    scored = 0
    toc_or_page_qs = 0
    for q in questions:
        qid = q["financebench_id"]
        if "page " in q["question"].lower() or "table of contents" in q["question"].lower():
            toc_or_page_qs += 1
        pred = preds.get(f"q:{qid}", "")
        old = grade_numeric_answer(pred, q["answer"], q["question"])
        if old is None:
            continue
        scored += 1
        old_hits += int(old)
        verdict = grade_strict(pred, q["answer"], q["question"])
        counts[verdict] += 1
    return {
        "scored": scored,
        "old_lenient": f"{old_hits}/{scored} ({100*old_hits/scored:.1f}%)",
        "strict_auto_correct": f"{counts['correct']}/{scored} ({100*counts['correct']/scored:.1f}%)",
        "strict_wrong": counts["wrong"],
        "needs_review": counts["review"],
        "toc_or_page_questions_in_split": toc_or_page_qs,
    }


def main() -> None:
    fb_all = {
        json.loads(l)["financebench_id"]: json.loads(l)
        for l in Path("data/financebench_open_source.jsonl").read_text("utf-8").splitlines()
        if l.strip()
    }
    fb_test_ids = json.loads(Path("evals/test_ids.json").read_text("utf-8"))["question_ids"]
    fb_test_qs = [fb_all[qid] for qid in fb_test_ids]
    v2_qs = [json.loads(l) for l in Path("evals/test_v2.jsonl").read_text("utf-8").splitlines() if l.strip()]

    report = {
        "financebench_c2_dense_baseline": regrade_split(fb_test_qs, Path("results/.ckpt_c2_baseline_test.jsonl")),
        "financebench_c10_v1_heldout": regrade_split(fb_test_qs, Path("results/.ckpt_c10_final_test.jsonl")),
        "financebench_v2_dev_v2": regrade_split(fb_test_qs, Path("results/.ckpt_v2_xbrl_retry_dev_v2.jsonl")),
        "sec_edgar_test_v2": regrade_split(v2_qs, Path("results/.ckpt_v2_final_test_v2.jsonl")),
    }
    out_p = Path("results/strict_audit_all.json")
    out_p.write_text(json.dumps(report, indent=2), "utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
