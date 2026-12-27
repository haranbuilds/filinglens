import asyncio
import json
import sys
from pathlib import Path

from pgvector.psycopg import register_vector_async
from psycopg_pool import AsyncConnectionPool

from app.chunker import DualTokenizerChunker
from app.config import settings
from app.retriever import BGE_QUERY_PREFIX, HybridRetriever, rrf_fuse, tokenize_financial
from evals.grader import compute_retrieval_metrics

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

async def main() -> None:
    dev_ids = json.loads(Path("evals/dev_ids.json").read_text("utf-8"))["question_ids"]
    all_qs = {
        json.loads(l)["financebench_id"]: json.loads(l)
        for l in Path("data/financebench_open_source.jsonl").read_text("utf-8").splitlines() if l
    }
    qs = [all_qs[qid] for qid in dev_ids]

    chunker = DualTokenizerChunker()
    ret = HybridRetriever(chunker)
    pool = AsyncConnectionPool(
        conninfo=settings.database_url, min_size=1, max_size=4, configure=register_vector_async, open=False
    )
    await pool.open()

    async with pool.connection() as conn:
        idx = await ret._ensure_bm25_index(conn, settings.eval_tenant_id)

        configs = [
            ("1. Raw Dense (no prefix, no meta)", False, False),
            ("2. Raw Dense (+ BGE query prefix)", True, False),
            ("3. Raw BM25 alone (no meta)", False, False),
            ("4. Raw Hybrid RRF (no meta)", True, False),
            ("5. Routed Dense (+ BGE + meta)", True, True),
            ("6. Routed BM25 (+ meta)", False, True),
            ("7. Routed Hybrid RRF (+ meta)", True, True),
            ("8. Routed Hybrid + Jina Rerank", True, True),
        ]

        for label, use_prefix, use_meta in configs:
            r5, r10, r20 = 0, 0, 0
            for q in qs:
                gold = {(ev["doc_name"], int(ev["evidence_page_num"])) for ev in q.get("evidence", [])}
                if "BM25 alone" in label or "Routed BM25" in label:
                    rows, _ = await ret.retrieve(
                        conn, tenant_id=settings.eval_tenant_id, question=q["question"],
                        top_k=20, mode="bm25", cand_k=80
                    )
                    if not use_meta:
                        q_toks = tokenize_financial(q["question"], expand_query=True)
                        res_idx, _ = idx.retriever.retrieve([q_toks], k=60, show_progress=False)
                        raw = [(idx.chunk_ids[int(p)], *idx.chunk_map[idx.chunk_ids[int(p)]], 1.0) for p in res_idx[0]]
                        rows = ret._select_diverse_top_k(raw, 20, max_per_page=1)
                elif not use_meta:
                    q_txt = (BGE_QUERY_PREFIX + q["question"]) if use_prefix else q["question"]
                    q_vec = chunker.embed_texts([q_txt])[0]
                    d_rows = await (await conn.execute(
                        "SELECT chunk_id, doc_id, page, text, 1-(embedding <=> %s::vector) FROM chunks WHERE tenant_id=%s ORDER BY embedding <=> %s::vector LIMIT 60",
                        (q_vec, settings.eval_tenant_id, q_vec)
                    )).fetchall()
                    if "Hybrid" in label:
                        q_toks = tokenize_financial(q["question"], expand_query=True)
                        res_idx, _ = idx.retriever.retrieve([q_toks], k=60, show_progress=False)
                        b_ids = [idx.chunk_ids[int(p)] for p in res_idx[0]]
                        fused = rrf_fuse([[int(r[0]) for r in d_rows], b_ids], k=60)
                        raw = [(cid, *idx.chunk_map[cid], sc) for cid, sc in fused]
                    else:
                        raw = [(int(r[0]), str(r[1]), int(r[2]), str(r[3]), float(r[4])) for r in d_rows]
                    rows = ret._select_diverse_top_k(raw, 20, max_per_page=1)
                else:
                    m = "dense" if "Dense" in label else ("hybrid_rerank" if "Rerank" in label else "hybrid_rrf")
                    rows, _ = await ret.retrieve(
                        conn, tenant_id=settings.eval_tenant_id, question=q["question"],
                        top_k=20, mode=m, cand_k=80
                    )

                pages = [(r[1], int(r[2])) for r in rows]
                r5 += int(compute_retrieval_metrics(pages, gold, k=5)[0])
                r10 += int(compute_retrieval_metrics(pages, gold, k=10)[0])
                r20 += int(compute_retrieval_metrics(pages, gold, k=20)[0])

            print(f"{label:36s} | R@5={r5:2d}/51 ({100*r5/51:4.1f}%) | R@10={r10:2d}/51 ({100*r10/51:4.1f}%) | R@20={r20:2d}/51 ({100*r20/51:4.1f}%)", flush=True)

        print("\n--- REMAINING 17 R@5 MISSES: WHERE ARE THEY IN TOP-20? ---")
        for q in qs:
            gold = {(ev["doc_name"], int(ev["evidence_page_num"])) for ev in q.get("evidence", [])}
            rows, _ = await ret.retrieve(
                conn, tenant_id=settings.eval_tenant_id, question=q["question"],
                top_k=20, mode="hybrid_rrf", cand_k=100
            )
            pages = [(r[1], int(r[2])) for r in rows]
            hit5 = compute_retrieval_metrics(pages, gold, k=5)[0]
            if not hit5:
                hit20 = compute_retrieval_metrics(pages, gold, k=20)[0]
                docs_got = sorted({p[0] for p in pages[:10]})
                print(f"{q['financebench_id']} | InTop20={str(hit20):5s} | Gold={sorted(gold)} | GotDocs={docs_got}")

    await pool.close()

if __name__ == "__main__":
    asyncio.run(main())
