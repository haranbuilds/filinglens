import asyncio
import json
import sys
from pathlib import Path

from pgvector.psycopg import register_vector_async
from psycopg_pool import AsyncConnectionPool

from app.chunker import DualTokenizerChunker
from app.config import settings
from app.retriever import HybridRetriever, extract_query_filters
from evals.grader import compute_retrieval_metrics

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

async def main() -> None:
    dev_v2_ids = json.loads(Path("evals/dev_v2_ids.json").read_text("utf-8"))["question_ids"]
    all_qs = {
        json.loads(l)["financebench_id"]: json.loads(l)
        for l in Path("data/financebench_open_source.jsonl").read_text("utf-8").splitlines()
        if l.strip()
    }
    qs = [all_qs[qid] for qid in dev_v2_ids]
    ret = HybridRetriever(DualTokenizerChunker())

    pool = AsyncConnectionPool(conninfo=settings.database_url, min_size=1, max_size=2, configure=register_vector_async, open=False)
    await pool.open()
    async with pool.connection() as conn:
        idx = await ret._ensure_bm25_index(conn, settings.eval_tenant_id)
        r5, r10, r20 = 0, 0, 0
        misses = []
        for q in qs:
            gold = {(ev["doc_name"], int(ev["evidence_page_num"])) for ev in q.get("evidence", [])}
            tdocs = extract_query_filters(q["question"], idx.docs_meta)
            rows, _ = await ret.retrieve(conn, tenant_id=settings.eval_tenant_id, question=q["question"], top_k=20, mode="hybrid_rrf")
            pages = [(r[1], int(r[2])) for r in rows]
            h5, _ = compute_retrieval_metrics(pages, gold, k=5)
            h10, _ = compute_retrieval_metrics(pages, gold, k=10)
            h20, _ = compute_retrieval_metrics(pages, gold, k=20)
            r5 += int(h5); r10 += int(h10); r20 += int(h20)
            if not h5:
                misses.append((q["financebench_id"], q["company"], q["question"][:65], sorted(gold), tdocs[:4], h20))

        print(f"dev_v2 (99 qs) Current Router: R@5={r5}/99 ({100*r5/99:.1f}%) | R@10={r10}/99 ({100*r10/99:.1f}%) | R@20={r20}/99 ({100*r20/99:.1f}%)")
        print(f"\n--- FIRST 20 dev_v2 R@5 MISSES (Total={len(misses)}) ---")
        for m in misses[:20]:
            print(f"{m[0]} | Co={m[1]} | InTop20={m[5]} | Gold={m[3]} | RoutedDocs={m[4]} | Q={m[2]}")
    await pool.close()

if __name__ == "__main__":
    asyncio.run(main())
