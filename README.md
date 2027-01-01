# FilingLens

**Ask about an SEC filing. Get an answer that cites the page, does its arithmetic in Python, and abstains when the evidence is missing.**

FastAPI · PostgreSQL 16 + pgvector · bm25s · SEC EDGAR XBRL · Pydantic v2 · Gemini · Next.js 15

![Workbench: answer on the left, cited filing page on the right](docs/workbench.png)

## At a glance

- **FinanceBench numeric accuracy: 5.6% → 29.6%** (dense baseline → v1, strict headline grading, 71 held-out questions)
- **101/134 (75.4%)** numeric accuracy on a self-built, easier SEC 10-K test (strict headline grading)
- **Correct page in top 5: 82.9%** (145/175) on that SEC test, vs 61.1% with unrouted dense search
- **Tenant isolation** enforced with forced PostgreSQL Row-Level Security

Full lenient vs. strict tables, confidence intervals, and retrieval ablations are in [EVALS.md](EVALS.md).

## Architecture

```mermaid
flowchart TD
    Q(["Question (PII redacted)"]) --> R["RLS-scoped company & period router"]
    R --> G{"Covered by tenant?"}
    G -- no --> X1(["Abstain (<5 ms)"])
    G -- yes --> S["pgvector HNSW + per-tenant bm25s -> RRF"]
    S --> C["Table chunks + scale headers + SEC XBRL"]
    C --> L["LLM extracts operands & expression"]
    L --> V{"Digits, units & AST grounded?"}
    V -- "retry once" --> W["Widen retrieval pool"] --> L
    V -- "unverified" --> X2(["Abstain"])
    V -- yes --> E["Python AST computes answer + highlights PDF"]
```

- **Tenant & safety boundary:** Runtime role `filinglens_app` enforces `NOSUPERUSER NOBYPASSRLS` + `FORCE ROW LEVEL SECURITY` (`SET LOCAL app.tenant_id`) across SQL, per-tenant `bm25s` shards, `/documents`, and PDF page PNGs (`404` cross-tenant). DB connections close prior to LLM HTTP calls; PII is scrubbed at ingress; per-tenant rate limits return `429`.

## Key decisions

| Decision | What it does | Evidence |
|---|---|---|
| **The LLM never does arithmetic** | Extracts named operands; verifier enforces token-level chunk grounding, unit-scale consistency, and Python AST evaluation | Numeric accuracy `13/42 → 20/42` on `dev`, retrieval unchanged |
| **Hybrid retrieval** | `pgvector` HNSW + `bm25s` rank fusion and financial-statement boosters | Correct page in top 5: `17/51 → 33/51` |
| **Company and period routing** | Narrows search to RLS-visible filings matching the query | Dense top 5: `18/51 → 36/51` |
| **Measure, then reject** | A cross-encoder reranker was tested and dropped | Lowered top 5 from `42/51` to `39/51` |
| **Abstain instead of guess** | Out-of-scope and ungrounded answers are refused | `9/175` answerable refused; `25/25` unanswerable refused (`19` pre-LLM rule, `6` post-retrieval/verifier) |

## Example

```jsonc
// POST /query
{"question": "What is Boeing's FY2022 gross margin percentage, rounded to two decimal places?", "top_k": 5}

// Response
{
  "answer": "5.30% (Computed from (total_revenues - (cost_of_products + cost_of_services)) / total_revenues * 100; total_revenues=66608, cost_of_products=53969, cost_of_services=9109)",
  "citations": [{"doc_id": "BOEING_2022_10K", "page": 50, "chunk_id": 1842,
                 "highlight": "Total revenues 66,608|Cost of products (53,969)|Cost of services (9,109)"}],
  "abstained": false,
  "trace_id": "tr_7a2d9c1f0e844b31"
}
```

Definitions matter: this formula counts product and service costs only. Boeing's cost total also includes $28M of Boeing Capital interest expense, which gives 5.26%. The verifier checks digit grounding and AST arithmetic, **not** GAAP line-item choice.

## Run it

Configure `.env` (and matching `JWT_SECRET` in `frontend/.env.local`) from `.env.example`, then run:

```bash
docker compose up -d --build && uv sync --all-extras
uv run python -m app.ingest && uv run python -m scripts.06_fetch_sec_edgar_v2 && uv run python -m scripts.08_ingest_sec_edgar_v2
uv run pytest -v && uv run python scripts/04_render_readme.py --check
cd frontend && npm install && npm run build && npm run start   # http://localhost:3000
```

## Limitations

- Self-built annual 10-K test (`test_v2`) had LLM-drafted questions (including 25 TOC/page-reference queries and minor duplicates) and is easier than multi-form FinanceBench; XBRL lift is not separately ablated.
- Non-numeric items (`37/41`) use LLM judging (`temperature=0.0`); `19/25` unanswerable refusals are caught by pre-LLM entity/fiscal-year rules.
- Bootstrap intervals resample questions rather than the 15 company clusters.
- AST verification guarantees grounded arithmetic, not GAAP line-item choice; UI tenant switcher is a demo control.

## More

[EVALS.md](EVALS.md) (full tables, CIs & ablations) · [CHANGELOG.md](CHANGELOG.md) · [DECISIONS.md](DECISIONS.md) · [POSTMORTEM_V0.md](POSTMORTEM_V0.md)
