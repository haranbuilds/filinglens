import json
from pathlib import Path
from evals.grader import compute_retrieval_metrics, grade_numeric_answer, is_abstention

test_ids = json.loads(Path("evals/test_ids.json").read_text("utf-8"))["question_ids"]
all_qs = {
    json.loads(l)["financebench_id"]: json.loads(l)
    for l in Path("data/financebench_open_source.jsonl").read_text("utf-8").splitlines() if l.strip()
}
c10 = {
    json.loads(l)["key"]: json.loads(l)
    for l in Path("results/.ckpt_c10_final_test.jsonl").read_text("utf-8").splitlines() if l.strip()
}

def _load_trace_pages() -> dict[str, list[tuple[str, int]]]:
    import psycopg
    from app.config import settings
    with psycopg.connect(settings.database_url) as conn:
        cmap = {int(r[0]): (str(r[1]), int(r[2])) for r in conn.execute("SELECT chunk_id, doc_id, page FROM chunks").fetchall()}
        tmap = {}
        for tid, cids in conn.execute("SELECT trace_id, retrieved_ids FROM traces").fetchall():
            tmap[tid] = [cmap[c] for c in (cids or []) if c in cmap]
    return tmap

trace_pages = _load_trace_pages()
correct, wrong_confident, refused = 0, 0, 0
wrong_with_r5, wrong_without_r5 = 0, 0
refused_with_r5, refused_without_r5 = 0, 0
all_ans_refused = 0

for qid in test_ids:
    q = all_qs[qid]
    rec = c10[f"q:{qid}"]
    pred = rec["pred"]
    abst = is_abstention(pred)
    if abst:
        all_ans_refused += 1
    gold = {(ev["doc_name"], int(ev["evidence_page_num"])) for ev in q.get("evidence", [])}
    ret_p = [(x[0], int(x[1])) for x in rec.get("ret_pages", [])] or trace_pages.get(rec.get("trace_id", ""), [])
    hit5, _ = compute_retrieval_metrics(ret_p, gold, k=5)

    g = grade_numeric_answer(pred, q["answer"], q["question"])
    if g is None:
        continue
    if g is True:
        correct += 1
    elif abst:
        refused += 1
        if hit5:
            refused_with_r5 += 1
        else:
            refused_without_r5 += 1
    else:
        wrong_confident += 1
        if hit5:
            wrong_with_r5 += 1
        else:
            wrong_without_r5 += 1

c10_meta = json.loads(Path("results/c10_final_test.json").read_text("utf-8"))
c2_meta = json.loads(Path("results/c2_baseline_test.json").read_text("utf-8"))

print("\n=== HELD-OUT TEST 71 NUMERIC QUESTIONS BREAKDOWN ===")
print(f"1. Correct:                    {correct}/71 ({100*correct/71:.1f}%)")
print(f"2. Wrong (Confident Number):   {wrong_confident}/71 ({100*wrong_confident/71:.1f}%)  [R@5=1: {wrong_with_r5}, R@5=0: {wrong_without_r5}]")
print(f"3. Refused (False Abstention): {refused}/71 ({100*refused/71:.1f}%)  [R@5=1: {refused_with_r5}, R@5=0: {refused_without_r5}]")
print(f"All 99 Answerables False Abstention Rate: {all_ans_refused}/99 ({100*all_ans_refused/99:.1f}%)")
print(f"Latency C2  p50 / p95: {c2_meta['latency_ms']['p50']} ms / {c2_meta['latency_ms']['p95']} ms")
print(f"Latency C10 p50 / p95: {c10_meta['latency_ms']['p50']} ms / {c10_meta['latency_ms']['p95']} ms")
