import psycopg
import pytest
from pgvector.psycopg import register_vector

from app.chunker import DualTokenizerChunker, StructuredChunk, detect_table_column_header, detect_unit_scale
from app.config import settings
from app.ingest import upsert_document_atomic

def test_table_split_repeats_header_and_unit_scale():
    chunker = DualTokenizerChunker()
    scale = detect_unit_scale("Consolidated Statements of Cash Flows ($ in millions)")
    assert scale == "USD millions"

    rows = ["| Line Item | 2022 | 2021 | 2020 |"] + [
        f"| Operating or investing cash activity row {i} | ${1000 + i} | ${900 + i} | ${800 + i} |"
        for i in range(60)
    ]
    col_hdr = detect_table_column_header(rows)
    assert col_hdr == "| Line Item | 2022 | 2021 | 2020 |"

    prefix = chunker._build_prefix(
        "GENERALMILLS_2020_10K", "General Mills", 2020, "10-K", 51, scale, "Statements of Cash Flows", col_hdr
    )
    chunks = chunker.chunk_lines_with_header(rows[1:], prefix, 51, scale, True)
    assert len(chunks) >= 3
    for ch in chunks:
        assert "SCALE=USD millions" in ch.text
        assert "| Line Item | 2022 | 2021 | 2020 |" in ch.text
        assert ch.unit_scale == "USD millions"
        assert chunker.count_rerank_tokens(ch.text) <= 384
        assert chunker.count_embed_tokens(ch.text) <= 512

def test_idempotent_skip_replace_and_crash_rollback():
    fake_vec = [0.01] * 768
    tenant = "test_c4_tx_tenant"
    doc_id = "TEST_ATOMIC_2023_10K"
    sha_v1 = "a" * 64
    pipe_v1 = "1" * 64
    pipe_v2 = "2" * 64

    with psycopg.connect(settings.database_url) as conn:
        register_vector(conn)
        conn.execute("DELETE FROM documents WHERE tenant_id = %s", (tenant,))

        s1 = upsert_document_atomic(
            conn, tenant_id=tenant, doc_id=doc_id, company="TestCorp", fiscal_year=2023,
            years_covered=[2023, 2022], doc_type="10-K", file_sha=sha_v1, pipeline_hash=pipe_v1,
            chunks_fn=lambda: [(StructuredChunk(0, "v1 chunk A", "USD millions"), fake_vec)],
        )
        assert s1 == "ingested"

        called = False
        def _should_not_run():
            nonlocal called
            called = True
            return []

        s2 = upsert_document_atomic(
            conn, tenant_id=tenant, doc_id=doc_id, company="TestCorp", fiscal_year=2023,
            years_covered=[2023, 2022], doc_type="10-K", file_sha=sha_v1, pipeline_hash=pipe_v1,
            chunks_fn=_should_not_run,
        )
        assert s2 == "skipped" and not called

        def _crash():
            raise RuntimeError("Simulated mid-ingestion worker crash")

        with pytest.raises(RuntimeError, match="Simulated mid-ingestion"):
            upsert_document_atomic(
                conn, tenant_id=tenant, doc_id=doc_id, company="TestCorp", fiscal_year=2023,
                years_covered=[2023, 2022], doc_type="10-K", file_sha=sha_v1, pipeline_hash=pipe_v2,
                chunks_fn=lambda: [(StructuredChunk(0, "v2 chunk 1", "USD millions"), fake_vec)],
                before_commit_hook=_crash,
            )

        surviving = conn.execute(
            "SELECT text FROM chunks WHERE tenant_id = %s AND doc_id = %s", (tenant, doc_id)
        ).fetchall()
        assert [r[0] for r in surviving] == ["v1 chunk A"]

        s4 = upsert_document_atomic(
            conn, tenant_id=tenant, doc_id=doc_id, company="TestCorp", fiscal_year=2023,
            years_covered=[2023, 2022], doc_type="10-K", file_sha=sha_v1, pipeline_hash=pipe_v2,
            chunks_fn=lambda: [
                (StructuredChunk(0, "v2 chunk 1", "USD millions"), fake_vec),
                (StructuredChunk(1, "v2 chunk 2", "USD millions"), fake_vec),
            ],
        )
        assert s4 == "ingested"
        updated = conn.execute(
            "SELECT text FROM chunks WHERE tenant_id = %s AND doc_id = %s ORDER BY page", (tenant, doc_id)
        ).fetchall()
        assert [r[0] for r in updated] == ["v2 chunk 1", "v2 chunk 2"]
        conn.execute("DELETE FROM documents WHERE tenant_id = %s", (tenant,))
