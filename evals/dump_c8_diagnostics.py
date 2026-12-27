import json
from pathlib import Path
import psycopg
from app.config import settings
from evals.grader import compute_retrieval_metrics, grade_numeric_answer, is_abstention

dev_ids = json.loads(Path("evals/dev_ids.json").read_text("utf-8"))["question_ids"]
all_qs = {
    json.loads(l)["financebench_id"]: json.loads(l)
    for l in Path("data/financebench_open_source.jsonl").read_text("utf-8").splitlines() if l
}

c8_ckpt = {}
for line in Path("results/.ckpt_c8_abstention_dev.jsonl").read_text("utf-8").splitlines():
    if line.strip():
        r = json.loads(line)
        c8_ckpt[r["key"]] = r

ora_ckpt = {}
ora_p = Path("results/.ckpt_c2_oracle_dev.jsonl")
if ora_p.exists():
    for line in ora_p.read_text("utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            ora_ckpt[r["key"]] = r

with psycopg.connect(settings.database_url) as conn:
    tr_rows = conn.execute(
        "SELECT trace_id, retrieved_ids, raw_output, latency_ms FROM traces"
    ).fetchall()
    tr_map = {r[0]: (r[1], r[2], r[3]) for r in tr_rows}
    chunk_meta = {
        r[0]: (r[1], int(r[2]))
        for r in conn.execute("SELECT chunk_id, doc_id, page FROM chunks").fetchall()
    }

rows_out = []
false_abstains = 0
r0_num_true = []
num_failures = []

for qid in dev_ids:
    q = all_qs[qid]
    gold_pages = {(ev["doc_name"], int(ev["evidence_page_num"])) for ev in q.get("evidence", [])}
    c8 = c8_ckpt.get(f"q:{qid}", {})
    ora = ora_ckpt.get(f"q:{qid}", {})
    tr_id = c8.get("trace_id", "")
    cids, raw_json, lat_meta = tr_map.get(tr_id, ([], "", {}))
    ret_pages = [chunk_meta[c] for c in cids if c in chunk_meta]

    hit5, rr5 = compute_retrieval_metrics(ret_pages, gold_pages, k=5)
    c8_pred = c8.get("pred", "")
    ora_pred = ora.get("pred", "")
    c8_grade = grade_numeric_answer(c8_pred, q["answer"], q["question"])
    ora_grade = grade_numeric_answer(ora_pred, q["answer"], q["question"]) if ora_pred else None
    abstained = is_abstention(c8_pred)
    if abstained:
        false_abstains += 1

    rec = {
        "qid": qid,
        "question": q["question"],
        "gold_answer": q["answer"],
        "gold_pages": [f"{d}:p{p}" for d, p in sorted(gold_pages)],
        "c8_ret_top5": [f"{d}:p{p}" for d, p in ret_pages[:5]],
        "c8_recall_at_5": hit5,
        "c8_numeric_grade": c8_grade,
        "c8_abstained": abstained,
        "c8_answer": c8_pred,
        "c8_raw_llm_json": raw_json,
        "c8_verifier_meta": (lat_meta or {}).get("verifier", {}),
        "oracle_numeric_grade": ora_grade,
        "oracle_answer": ora_pred[:300],
    }
    rows_out.append(rec)
    if not hit5 and c8_grade is True:
        r0_num_true.append(rec)
    if c8_grade is False:
        num_failures.append(rec)

Path("results/c8_vs_oracle_per_question.json").write_text(json.dumps(rows_out, indent=2), "utf-8")
print(f"Saved results/c8_vs_oracle_per_question.json ({len(rows_out)} dev questions)")
print(f"Answerable False Abstentions: {false_abstains}/51 ({100*false_abstains/51:.1f}%)")
print(f"R@5=0 yet Numeric=True count: {len(r0_num_true)}")
print(f"Numeric Failures count: {len(num_failures)}/42")

print("\n--- R@5=0 YET NUMERIC=TRUE ---")
for r in r0_num_true:
    print(r["qid"], "| Gold:", r["gold_pages"], "| Top5:", r["c8_ret_top5"], "| Ans:", r["c8_answer"][:120])

print("\n--- ALL 18 NUMERIC FAILURES ---")
for i, r in enumerate(num_failures, 1):
    print(f"{i:2d}. {r['qid']} | R@5={int(r['c8_recall_at_5'])} | Ora={r['oracle_numeric_grade']} | Abst={r['c8_abstained']}")
    print(f"    GoldPages: {r['gold_pages']} | Ret5: {r['c8_ret_top5']}")
    print(f"    GoldAns:   {r['gold_answer'][:120]}")
    print(f"    C8Ans:     {r['c8_answer'][:140]}")
    print(f"    RawJSON:   {r['c8_raw_llm_json'][:180]}")
