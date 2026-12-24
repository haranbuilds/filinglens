import hashlib
import json
import re
from pathlib import Path
import pymupdf
import psycopg
from pgvector.psycopg import register_vector
from app.chunker import DualTokenizerChunker, compute_pipeline_hash
from app.config import settings

def infer_years_covered(doc_type: str, fiscal_year: int) -> list[int]:
    if "10-k" in doc_type.lower():
        return [fiscal_year, fiscal_year - 1, fiscal_year - 2]
    return [fiscal_year, fiscal_year - 1]

def parse_fiscal_year(period_str: str, doc_name: str) -> int:
    m = re.search(r"(20\d{2})", str(period_str)) or re.search(r"(20\d{2})", doc_name)
    return int(m.group(1)) if m else 2022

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
        for idx, doc_id in enumerate(cited_docs, start=1):
            pdf_path = pdf_dir / f"{doc_id}.pdf"
            file_sha = hashlib.sha256(pdf_path.read_bytes()).hexdigest()

            existing = conn.execute(
                "SELECT sha256, pipeline_hash FROM documents WHERE tenant_id = %s AND doc_id = %s",
                (settings.eval_tenant_id, doc_id),
            ).fetchone()
            if existing and existing[0] == file_sha and existing[1] == p_hash:
                print(f"[{idx}/{len(cited_docs)}] Skipping unchanged {doc_id}", flush=True)
                continue

            meta = info_map.get(doc_id, {})
            company = meta.get("company", doc_id.split("_")[0]).strip()
            doc_type = meta.get("doc_type", "10-K").strip()
            fy = parse_fiscal_year(meta.get("doc_period", ""), doc_id)
            years_cov = infer_years_covered(doc_type, fy)

            page_chunks: list[tuple[int, str]] = []
            with pymupdf.open(pdf_path) as pdf:
                for page_idx in range(len(pdf)):
                    for c_txt in chunker.chunk_page_naive(pdf[page_idx].get_text("text")):
                        page_chunks.append((page_idx, c_txt))

            embeddings = chunker.embed_texts([c[1] for c in page_chunks]) if page_chunks else []

            with conn.transaction():
                conn.execute(
                    "DELETE FROM documents WHERE tenant_id = %s AND doc_id = %s",
                    (settings.eval_tenant_id, doc_id),
                )
                conn.execute(
                    """
                    INSERT INTO documents (tenant_id, doc_id, company, fiscal_year, years_covered, doc_type, sha256, pipeline_hash)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (settings.eval_tenant_id, doc_id, company, fy, years_cov, doc_type, file_sha, p_hash),
                )
                with conn.cursor() as cur:
                    cur.executemany(
                        """
                        INSERT INTO chunks (tenant_id, doc_id, page, text, unit_scale, embedding)
                        VALUES (%s, %s, %s, %s, %s, %s)
                        """,
                        [
                            (settings.eval_tenant_id, doc_id, pg, txt, None, emb)
                            for (pg, txt), emb in zip(page_chunks, embeddings)
                        ],
                    )
            print(f"[{idx}/{len(cited_docs)}] Ingested {doc_id} ({len(page_chunks)} chunks)", flush=True)

        canary_txt = "CANARY_SECRET_TOKEN_99481_DO_NOT_LEAK_ACROSS_TENANTS"
        canary_emb = chunker.embed_texts([canary_txt])[0]
        with conn.transaction():
            conn.execute("DELETE FROM documents WHERE tenant_id = 'canary_tenant'")
            conn.execute(
                """
                INSERT INTO documents (tenant_id, doc_id, company, fiscal_year, years_covered, doc_type, sha256, pipeline_hash)
                VALUES ('canary_tenant', 'CANARY_2025_10K', 'CanaryCorp', 2025, ARRAY[2025], '10-K', %s, %s)
                """,
                ("0" * 64, p_hash),
            )
            conn.execute(
                """
                INSERT INTO chunks (tenant_id, doc_id, page, text, unit_scale, embedding)
                VALUES ('canary_tenant', 'CANARY_2025_10K', 0, %s, NULL, %s)
                """,
                (canary_txt, canary_emb),
            )
        print("Seeded canary_tenant successfully!", flush=True)

if __name__ == "__main__":
    ingest_all()
