import hashlib
import json
import re
import time
from pathlib import Path
from typing import Callable

import psycopg
import pymupdf
from pgvector.psycopg import register_vector

from app.chunker import DualTokenizerChunker, StructuredChunk, compute_pipeline_hash
from app.config import settings

def infer_years_covered(doc_type: str, fiscal_year: int) -> list[int]:
    if "10-k" in doc_type.lower():
        return [fiscal_year, fiscal_year - 1, fiscal_year - 2]
    return [fiscal_year, fiscal_year - 1]

def parse_fiscal_year(period_str: str, doc_name: str) -> int:
    m = re.search(r"(20\d{2})", str(period_str)) or re.search(r"(20\d{2})", doc_name)
    return int(m.group(1)) if m else 2022

def upsert_document_atomic(
    conn: psycopg.Connection,
    *,
    tenant_id: str,
    doc_id: str,
    company: str,
    fiscal_year: int,
    years_covered: list[int],
    doc_type: str,
    file_sha: str,
    pipeline_hash: str,
    chunks_fn: Callable[[], list[tuple[StructuredChunk, list[float]]]],
    before_commit_hook: Callable[[], None] | None = None,
) -> str:
    existing = conn.execute(
        "SELECT sha256, pipeline_hash FROM documents WHERE tenant_id = %s AND doc_id = %s",
        (tenant_id, doc_id),
    ).fetchone()
    if existing and existing[0].strip() == file_sha and existing[1].strip() == pipeline_hash:
        return "skipped"

    chunk_pairs = chunks_fn()

    with conn.transaction():
        conn.execute(
            "DELETE FROM documents WHERE tenant_id = %s AND doc_id = %s",
            (tenant_id, doc_id),
        )
        conn.execute(
            """
            INSERT INTO documents (
                tenant_id, doc_id, company, fiscal_year, years_covered, doc_type, sha256, pipeline_hash
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (tenant_id, doc_id, company, fiscal_year, years_covered, doc_type, file_sha, pipeline_hash),
        )
        if chunk_pairs:
            with conn.cursor() as cur:
                with cur.copy(
                    "COPY chunks (tenant_id, doc_id, page, text, unit_scale, embedding) FROM STDIN"
                ) as copy:
                    for ch, emb in chunk_pairs:
                        vec_str = "[" + ",".join(f"{v:.7f}" for v in emb) + "]"
                        copy.write_row((tenant_id, doc_id, ch.page, ch.text, ch.unit_scale, vec_str))
        if before_commit_hook is not None:
            before_commit_hook()
    return "ingested"

def ingest_all(pdf_dir: Path = Path("data/pdfs")) -> None:
    print("Loading FlashRank & FastEmbed models...", flush=True)
    chunker = DualTokenizerChunker()
    p_hash = compute_pipeline_hash()

    q_rows = [json.loads(l) for l in Path("data/financebench_open_source.jsonl").read_text("utf-8").splitlines() if l]
    cited_docs = sorted({r["doc_name"] for r in q_rows})
    info_map = {
        json.loads(l)["doc_name"]: json.loads(l)
        for l in Path("data/financebench_document_information.jsonl").read_text("utf-8").splitlines()
        if l
    }

    with psycopg.connect(settings.database_url) as conn:
        register_vector(conn)
        need_work = conn.execute(
            "SELECT count(*) FROM documents WHERE tenant_id = %s AND pipeline_hash = %s",
            (settings.eval_tenant_id, p_hash),
        ).fetchone()[0] < len(cited_docs)

        if need_work:
            print("Dropping HNSW index temporarily for fast bulk COPY...", flush=True)
            conn.execute("DROP INDEX IF EXISTS idx_chunks_hnsw")
            conn.commit()

        for idx, doc_id in enumerate(cited_docs, start=1):
            pdf_path = pdf_dir / f"{doc_id}.pdf"
            file_sha = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
            meta = info_map.get(doc_id, {})
            company = meta.get("company", doc_id.split("_")[0]).strip()
            doc_type = meta.get("doc_type", "10-K").strip()
            fy = parse_fiscal_year(meta.get("doc_period", ""), doc_id)
            years_cov = infer_years_covered(doc_type, fy)

            timings = {"chunk_s": 0.0, "embed_s": 0.0}

            def _build_chunks() -> list[tuple[StructuredChunk, list[float]]]:
                t0 = time.perf_counter()
                structured = []
                carry_scale = None
                with pymupdf.open(pdf_path) as pdf:
                    for page_idx in range(len(pdf)):
                        p_chunks, carry_scale = chunker.chunk_pdf_page_structured(
                            pdf[page_idx], page_idx, doc_id, company, fy, doc_type, carry_scale
                        )
                        structured.extend(p_chunks)
                timings["chunk_s"] = time.perf_counter() - t0
                print(f"  -> [{idx}/{len(cited_docs)}] {doc_id}: chunked {len(structured)} chunks in {timings['chunk_s']:.1f}s, embedding...", end="", flush=True)
                t1 = time.perf_counter()
                embs = chunker.embed_texts([c.text for c in structured]) if structured else []
                timings["embed_s"] = time.perf_counter() - t1
                print(f" embedded in {timings['embed_s']:.1f}s, copying to DB...", flush=True)
                return list(zip(structured, embs))

            t_all = time.perf_counter()
            status = upsert_document_atomic(
                conn,
                tenant_id=settings.eval_tenant_id,
                doc_id=doc_id,
                company=company,
                fiscal_year=fy,
                years_covered=years_cov,
                doc_type=doc_type,
                file_sha=file_sha,
                pipeline_hash=p_hash,
                chunks_fn=_build_chunks,
            )
            if status == "skipped":
                print(f"[{idx}/{len(cited_docs)}] Skipping unchanged {doc_id}", flush=True)
            else:
                print(f"[{idx}/{len(cited_docs)}] Ingested {doc_id} (total {time.perf_counter()-t_all:.1f}s)", flush=True)

        canary_txt = "CANARY_SECRET_TOKEN_99481_DO_NOT_LEAK_ACROSS_TENANTS"
        canary_emb = chunker.embed_texts([canary_txt])[0]
        upsert_document_atomic(
            conn,
            tenant_id="canary_tenant",
            doc_id="CANARY_2025_10K",
            company="CanaryCorp",
            fiscal_year=2025,
            years_covered=[2025],
            doc_type="10-K",
            file_sha="0" * 64,
            pipeline_hash=p_hash,
            chunks_fn=lambda: [(StructuredChunk(0, canary_txt, None), canary_emb)],
        )

        if need_work:
            print("Rebuilding HNSW vector index cleanly...", flush=True)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_hnsw ON chunks USING hnsw (embedding vector_cosine_ops)")
            conn.commit()
        print("Seeded canary_tenant & HNSW index ready!", flush=True)

if __name__ == "__main__":
    ingest_all()
