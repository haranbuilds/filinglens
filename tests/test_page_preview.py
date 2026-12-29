"""Security tests for RLS-scoped PDF page preview endpoint."""

from fastapi.testclient import TestClient
import psycopg

from app.config import settings
from app.main import app
from app.security import mint_tenant_jwt


def test_page_preview_enforces_rls_and_blocks_cross_tenant_and_traversal():
    # Seed a dummy document row under isolated tenant_b_preview
    with psycopg.connect(settings.database_url) as conn:
        conn.execute("DELETE FROM documents WHERE tenant_id = 'tenant_b_preview'")
        conn.execute(
            """
            INSERT INTO documents (tenant_id, doc_id, company, fiscal_year, years_covered, doc_type, sha256, pipeline_hash)
            VALUES ('tenant_b_preview', 'AAPL_2026_10K', 'Apple Inc.', 2026, ARRAY[2026,2025], '10-K', 'sha_test', 'pipe_test')
            """
        )
        conn.commit()

    token_a = mint_tenant_jwt("eval_tenant")
    token_b = mint_tenant_jwt("tenant_b_preview")

    with TestClient(app) as client:
        # 1. Missing JWT -> 401
        r_no_auth = client.get("/documents/AAPL_2026_10K/pages/0")
        assert r_no_auth.status_code == 401

        # 2. Tenant A requesting Tenant B's AAPL_2026_10K -> 404 (zero cross-tenant leak!)
        r_cross = client.get(
            "/documents/AAPL_2026_10K/pages/0",
            headers={"Authorization": f"Bearer {token_a}"},
        )
        assert r_cross.status_code == 404

        # 3. Path traversal attempt -> 404
        r_trav = client.get(
            "/documents/..%2Fpyproject/pages/0",
            headers={"Authorization": f"Bearer {token_b}"},
        )
        assert r_trav.status_code == 404

        # 4. Tenant B requesting its own AAPL_2026_10K page 0 -> 200 PNG (if PDF exists locally) or 404
        r_own = client.get(
            "/documents/AAPL_2026_10K/pages/0",
            headers={"Authorization": f"Bearer {token_b}"},
        )
        assert r_own.status_code in (200, 404)
        if r_own.status_code == 200:
            assert r_own.headers["content-type"] == "image/png"
            assert int(r_own.headers["x-total-pages"]) > 10
            assert r_own.content[:8] == b"\x89PNG\r\n\x1a\n"

    with psycopg.connect(settings.database_url) as conn:
        conn.execute("DELETE FROM documents WHERE tenant_id = 'tenant_b_preview'")
        conn.commit()
