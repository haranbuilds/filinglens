import asyncio
import hashlib
import json
import subprocess
import time
from pathlib import Path

import httpx
import numpy as np
import psycopg

from app.config import settings
from app.main import PROMPT_HASH, SYSTEM_PROMPT
from app.security import format_untrusted_context
from app.verifier import format_verified_answer, parse_structured_json
from evals.grader import grade_numeric_answer, is_abstention
async def call_llm_with_backoff(client: httpx.AsyncClient, messages: list[dict]) -> str:
    for attempt in range(7):
        try:
            resp = await client.post(
            f"{settings.llm_base_url.rstrip('/')}/chat/completions",
            headers={"Authorization": f"Bearer {settings.llm_api_key}"},
            json={
                "model": settings.llm_model_id,
                "temperature": 0.0,
                "response_format": {"type": "json_object"},
                "messages": messages,
            },
        )
        except httpx.TransportError:
            await asyncio.sleep(min(5.0 * (attempt + 1), 30.0))
            continue
        if resp.status_code in (429, 500, 502, 503, 504):
            await asyncio.sleep(min(15.0 * (attempt + 1), 65.0))
            continue
        resp.raise_for_status()
        choices = resp.json().get("choices") or []
        return (choices[0].get("message", {}) if choices else {}).get("content") or ""
    raise RuntimeError("Oracle LLM retries exhausted")


async def main() -> None:
    dev_ids = json.loads(Path("evals/dev_ids.json").read_text("utf-8"))["question_ids"]
    all_qs = {
        json.loads(l)["financebench_id"]: json.loads(l)
        for l in Path("data/financebench_open_source.jsonl").read_text("utf-8").splitlines() if l
    }
    qs = [all_qs[qid] for qid in dev_ids]

    # 1. Also compute exact False Abstention Rate on c9_verified_hybrid_dev
    c9_ckpt = [
        json.loads(l)
        for l in Path("results/.ckpt_c9_verified_hybrid_dev.jsonl").read_text("utf-8").splitlines()
        if l.strip() and json.loads(l)["key"].startswith("q:")
    ]
    c9_false_abst = sum(1 for r in c9_ckpt if is_abstention(r["pred"]))
    print(f"C9 Hybrid Verified Answerable False Abstention Rate: {c9_false_abst}/{len(c9_ckpt)} ({100*c9_false_abst/len(c9_ckpt):.1f}%)", flush=True)

    # 2. Run C9 Structured AST + Table-Chunk Oracle on gold pages
    ckpt_path = Path("results/.ckpt_c9_oracle_dev.jsonl")
    done = {}
    if ckpt_path.exists():
        for line in ckpt_path.read_text("utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec["key"]] = rec

    num_total, num_correct, ora_false_abst = 0, 0, 0
    latencies = []

    async with httpx.AsyncClient(timeout=httpx.Timeout(90.0, connect=15.0)) as client:
        with psycopg.connect(settings.database_url) as conn:
            for idx, q in enumerate(qs, 1):
                key = f"q:{q['financebench_id']}"
                if key in done:
                    pred, ms = done[key]["pred"], done[key]["ms"]
                else:
                    t0 = time.perf_counter()
                    gold_pairs = sorted({(ev["doc_name"], int(ev["evidence_page_num"])) for ev in q.get("evidence", [])})
                    rows = []
                    for doc_id, pg in gold_pairs:
                        db_rows = conn.execute(
                            "SELECT chunk_id, doc_id, page, text FROM chunks WHERE tenant_id=%s AND doc_id=%s AND page=%s ORDER BY chunk_id",
                            (settings.eval_tenant_id, doc_id, pg),
                        ).fetchall()
                        for r in db_rows:
                            rows.append((int(r[0]), str(r[1]), int(r[2]), str(r[3]), 1.0))

                    untrusted_ctx = format_untrusted_context(rows)
                    user_prompt = f"Excerpts:\n\n{untrusted_ctx}\n\nQuestion: {q['question']}"
                    raw_out = await call_llm_with_backoff(
                        client,
                        [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}],
                    )
                    chunk_map = {int(r[0]): str(r[3]) for r in rows}
                    parsed = parse_structured_json(raw_out)
                    if parsed is not None:
                        pred, _ = format_verified_answer(parsed, chunk_map)
                    else:
                        pred = "Not disclosed in the provided context."
                    ms = round((time.perf_counter() - t0) * 1000, 2)
                    with ckpt_path.open("a", encoding="utf-8") as cf:
                        cf.write(json.dumps({"key": key, "pred": pred, "ms": ms}) + "\n")

                latencies.append(ms)
                if is_abstention(pred):
                    ora_false_abst += 1
                g = grade_numeric_answer(pred, q["answer"], q["question"])
                if g is not None:
                    num_total += 1
                    num_correct += int(g)
                print(f"[{idx:2d}/51] {q['financebench_id']} | C9-OraNum={g} | Abst={is_abstention(pred)} | {ms:.0f}ms", flush=True)

    git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    summary = {
        "tag": "c9_oracle_dev",
        "split": "dev",
        "oracle": True,
        "git_sha": git_sha,
        "llm_model_id": settings.llm_model_id,
        "embedding_model_id": settings.embedding_model_id,
        "temperature": 0.0,
        "prompt_hash": PROMPT_HASH,
        "chunk_config": {"max_tokens": settings.max_chunk_tokens, "embed_cap": settings.embedding_max_tokens},
        "counts": {
            "total_answerable": len(qs),
            "numeric_answerable": num_total,
            "non_numeric_answerable": len(qs) - num_total,
            "page_recall_at_5": f"{len(qs)}/{len(qs)} (100.0%)",
            "page_mrr": 1.0,
            "numeric_accuracy": f"{num_correct}/{num_total} ({100*num_correct/num_total:.1f}%)",
            "false_abstention_rate": f"{ora_false_abst}/{len(qs)} ({100*ora_false_abst/len(qs):.1f}%)",
            "abstention_recall": "N/A",
        },
        "latency_ms": {
            "p50": round(float(np.percentile(latencies, 50)), 1),
            "p95": round(float(np.percentile(latencies, 95)), 1),
        },
    }
    Path("results/c9_oracle_dev.json").write_text(json.dumps(summary, indent=2), "utf-8")
    print("\n=== Saved results/c9_oracle_dev.json ===")
    print(json.dumps(summary["counts"], indent=2), flush=True)

if __name__ == "__main__":
    asyncio.run(main())
