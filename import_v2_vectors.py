import gzip, json
from pathlib import Path
import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from app.chunker import StructuredChunk
from app.config import settings
from app.ingest import upsert_document_atomic

SEC_V2_TENANT = "sec_edgar_test_v2"
rows = [json.loads(l) for l in gzip.open("v2_chunks.jsonl.gz", "rt", encoding="utf-8")]
vecs = np.load("v2_vectors.npy")
assert len(rows) == len(vecs), f"Mismatch: {len(rows)} rows vs {len(vecs)} vectors!"

by_doc = {}
for r, v in zip(rows, vecs):
    by_doc.setdefault(r["doc_id"], []).append((r, v.tolist()))

with psycopg.connect(settings.database_url) as conn:
    register_vector(conn)
    for i, (doc_id, items) in enumerate(by_doc.items(), 1):
        meta = items[0][0]
        pairs = [
            (StructuredChunk(doc_id=doc_id, page=int(it["page"]), chunk_index=idx, section="10-K", is_table=("|" in it["text"]), unit_scale="", text=it["text"]), emb)
            for idx, (it, emb) in enumerate(items)
        ]
        st = upsert_document_atomic(
            conn, tenant_id=SEC_V2_TENANT, doc_id=doc_id, company=meta["company"],
            fiscal_year=int(meta["fiscal_year"]), years_covered=meta["years_covered"],
            doc_type="10-K", file_sha=meta["file_sha"], pipeline_hash=meta["pipeline_hash"],
            chunks_fn=lambda p=pairs: p,
        )
        print(f"[{i:2d}/{len(by_doc)}] {doc_id}: {st} ({len(pairs)} chunks)", flush=True)
    cnt = conn.execute("SELECT COUNT(*) FROM chunks WHERE tenant_id=%s", (SEC_V2_TENANT,)).fetchone()[0]
    assert cnt > 1000, f"Expected >1000 chunks, got {cnt}!"
    print(f"\nVERIFIED IN POSTGRES: {cnt} chunks loaded for '{SEC_V2_TENANT}'!", flush=True)

ap = Path("app/abstention.py")
at = ap.read_text("utf-8")
old_ext = "        for ext in KNOWN_OUTSIDE_TICKERS:\n            if _has_phrase(low, ext):"
new_ext = "        tenant_all_aliases = {a for als in build_dynamic_company_map(docs_meta).values() for a in als}\n        for ext in KNOWN_OUTSIDE_TICKERS:\n            if ext not in tenant_all_aliases and _has_phrase(low, ext):"
if old_ext in at:
    ap.write_text(at.replace(old_ext, new_ext), "utf-8")
