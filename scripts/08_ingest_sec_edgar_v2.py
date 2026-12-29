import hashlib
import json
import time
from pathlib import Path

import pymupdf
import psycopg
from pgvector.psycopg import register_vector

from app.chunker import DualTokenizerChunker, compute_pipeline_hash
from app.config import settings
from app.ingest import infer_years_covered, upsert_document_atomic

SEC_V2_TENANT = "sec_edgar_test_v2"

def main() -> None:
    t0 = time.perf_counter()
    manifest = json.loads(Path("data/sec_edgar_manifest.json").read_text("utf-8"))
    chunker = DualTokenizerChunker()
    p_hash = compute_pipeline_hash()

    with psycopg.connect(settings.database_url) as conn:
        register_vector(conn)
        for idx, doc in enumerate(manifest, 1):
            t_doc = time.perf_counter()
            pdf_path = Path(doc["pdf_path"])
            doc_id = doc["doc_id"]
            comp = doc["company_name"]
            fy = int(doc["fiscal_year"])
            years_cov = infer_years_covered("10-K", fy)
            file_sha = hashlib.sha256(pdf_path.read_bytes()).hexdigest()

            def _build_chunks(p=pdf_path, d_id=doc_id, c_name=comp, f_yr=fy):
                structured = []
                carry = None
                with pymupdf.open(p) as pdf:
                    for p_idx in range(len(pdf)):
                        pch, carry = chunker.chunk_pdf_page_structured(
                            pdf[p_idx], p_idx, d_id, c_name, f_yr, "10-K", carry
                        )
                        structured.extend(pch)
                embs = chunker.embed_texts([c.text for c in structured])
                return list(zip(structured, embs))

            status = upsert_document_atomic(
                conn,
                tenant_id=SEC_V2_TENANT,
                doc_id=doc_id,
                company=comp,
                fiscal_year=fy,
                years_covered=years_cov,
                doc_type="10-K",
                file_sha=file_sha,
                pipeline_hash=p_hash,
                chunks_fn=_build_chunks,
            )
            print(f"[{idx:2d}/{len(manifest)}] {doc_id} ({comp}, FY{fy}): {status} in {time.perf_counter()-t_doc:.1f}s", flush=True)

        cnt = conn.execute("SELECT COUNT(*) FROM chunks WHERE tenant_id=%s", (SEC_V2_TENANT,)).fetchone()[0]
        print(f"\nDONE! Total chunks in '{SEC_V2_TENANT}': {cnt} (elapsed {time.perf_counter()-t0:.1f}s)", flush=True)

if __name__ == "__main__":
    main()
