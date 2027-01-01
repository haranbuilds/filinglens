# FilingLens

**Ask about an SEC filing. Get an answer that cites the page, does its arithmetic in Python, and abstains when the evidence is missing.**

FastAPI · PostgreSQL 16 + pgvector · bm25s · SEC EDGAR XBRL · Pydantic v2 · Gemini · Next.js 15

![Workbench: answer on the left, cited filing page on the right](docs/workbench.png)

## At a glance

- **87.3% numeric accuracy** (117/134) on a frozen SEC 10-K test, and **83.6%** when re-graded strictly
- **82.9% correct page in top 5** (145/175) on the same test, up from 61.1% with unrouted dense search
- **19.7% → 45.1% numeric accuracy** on held-out FinanceBench questions (dense baseline → v1)
- **Tenant isolation** enforced in PostgreSQL with forced Row-Level Security

The SEC test is self-built and easier than FinanceBench. Full numbers, intervals and caveats are in [Results](#results).

## The problem

Plain dense RAG fails on filings: fixed-size chunks separate table values from their unit headers, and LLMs slip on multi-step ratios.

## Engineering highlights

| Decision | What it does | Evidence |
|---|---|---|
| **The LLM never does arithmetic** | It returns operands; they are checked against the cited text, then a Python AST computes | Numeric accuracy 13/42 → 20/42 on the dev split, retrieval unchanged |
| **Hybrid retrieval** | pgvector + bm25s, rank fusion and a financial-statement boost | Correct page in top 5: 17/51 → 33/51 |
| **Company and period routing** | Narrows search to the filings the question is about | Dense top 5: 18/51 → 36/51 |
| **Measure, then reject** | A cross-encoder reranker was tested and dropped | It lowered top 5 from 42/51 to 39/51 |
| **Abstain instead of guess** | Out-of-scope and unverifiable questions are refused | 9/175 answerable questions refused on the SEC test |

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

Definitions matter: this formula counts product and service costs only. Boeing's cost total also includes $28M of Boeing Capital interest expense, which gives 5.26%. The verifier checks digits and math, **not** the accounting definition.

## Results

| Metric | FinanceBench<br>v0 dense | FinanceBench<br>v1 test | FinanceBench<br>v2 dev | SEC 10-K<br>v2 frozen | 95% CI<br>(SEC) |
|---|---|---|---|---|---|
| Top-5 page recall | 31/99 (31.3%) | 64/99 (64.6%) | 74/99 (74.7%) | **145/175 (82.9%)** | 77.1 to 88.0 |
| Numeric accuracy | 14/71 (19.7%) | 32/71 (45.1%) | 36/71 (50.7%) | **117/134 (87.3%)** | 81.3 to 92.5 |
| Non-numeric (LLM judge) | – | – | – | **37/41 (90.2%)** | 80.5 to 97.6 |
| False abstention | 18/99 (18.2%) | 17/99 (17.2%) | 15/99 (15.2%) | **9/175 (5.1%)** | 2.3 to 8.6 |
| Unanswerable recall | 20/20 | 25/25 | 24/25 | **25/25** | 86.3 to 100 |

- **Column context:** FinanceBench test items were frozen for v1 and reused to tune v2. The 15-company SEC 10-K set has zero company overlap and simpler annual tables.
- **Retrieval & latency:** Unrouted dense search hits 107/175 (61.1%) (+21.7 pp paired lift). Latency is p50 `2230.2 ms` and unthrottled p95 `7065.5 ms` (retrieval p50 `141.2 ms`; raw batch p95 `15065.1 ms` includes 15s HTTP 429 sleeps).
- **Strict audit:** Headline-only half-ULP re-grading (`scripts/11_regrade_strict.py`) scores **112/134 (83.6%)**, motivating `verify_unit_scale_consistency` in `app/verifier.py`.
- **Intervals & CI check:** 10,000 question resamples (`seed=42`) plus exact binomial for 25/25. Verified in CI via `scripts/04_render_readme.py --check`.

## What moved the numbers

| Dev progression (`n=51` total, `42` numeric) | Top-5 page | Numeric |
|---|---|---|
| Fixed 384-token chunks, dense only | 19/51 | 12/42 |
| Table-aware chunks | 17/51 | 11/42 |
| bm25s + statement-boosted rank fusion | 33/51 | 13/42 |
| Operand schema + AST verifier | 33/51 | 20/42 |
| Abstention gates | 34/51 | 24/42 |
| Prefix bug fix + sibling table chunks | 42/51 | 25/42 |
| Database-driven router, XBRL, retry | 41/51 | 26/42 |

- Table chunking needed lexical fusion (`bm25s`) to pay off; AST verification added +16.7 pp (`13/42 -> 20/42`); gold-evidence ceiling before XBRL was `30/42`.

### Retrieval ablation (`dev`)

| Setup | Top 5 | Top 20 |
|---|---|---|
| Dense only / BM25 only | 18/51 / 19/51 | 34/51 / 26/51 |
| Hybrid RRF without routing | 26/51 | 39/51 |
| Dense with company/period routing | 36/51 | 44/51 |
| **Hybrid RRF + routing + statement boost (selected)** | **42/51** | **47/51** |
| Same + cross-encoder reranker (dropped) | 39/51 | 48/51 |

## Architecture

```mermaid
flowchart TD
    Q(["Question (PII redacted)"]) --> R["RLS-scoped company & period router"]
    R --> G{"Covered by tenant?"}
    G -- no --> X1(["Abstain (<5 ms)"])
    G -- yes --> S["pgvector HNSW + per-tenant bm25s -> RRF"]
    S --> C["Table chunks + scale headers + SEC XBRL"]
    C --> L["LLM extracts operands & expression"]
    L --> V{"Digits & units grounded?"}
    V -- "retry once" --> W["Widen retrieval pool"] --> L
    V -- "unverified" --> X2(["Abstain"])
    V -- yes --> E["Python AST computes answer + highlights PDF"]
```

- **Tenant & safety boundary:** Runtime role `filinglens_app` enforces `NOSUPERUSER NOBYPASSRLS` + `FORCE ROW LEVEL SECURITY` (`SET LOCAL app.tenant_id`) across SQL, per-tenant `bm25s` shards, `/documents`, and PDF page PNGs (`404` cross-tenant). DB connections close prior to LLM HTTP calls; PII is scrubbed at ingress; per-tenant rate limits return `429`.

## Limitations

- Self-built annual 10-K test is easier than multi-form FinanceBench; XBRL lift is not separately ablated.
- Non-numeric items use same-family LLM judging; future-year refusals benefit from date rules.
- Bootstrap intervals resample questions rather than the 15 company clusters.
- AST verification guarantees grounded arithmetic, not GAAP line-item choice; UI tenant switcher is a demo control.

## Run it

Configure `.env` (and matching `JWT_SECRET` in `frontend/.env.local`) from `.env.example`, then run:

```bash
docker compose up -d --build && uv sync --all-extras
uv run python -m app.ingest && uv run python -m scripts.06_fetch_sec_edgar_v2 && uv run python -m scripts.08_ingest_sec_edgar_v2
uv run pytest -v && uv run python scripts/04_render_readme.py --check
cd frontend && npm install && npm run build && npm run start   # http://localhost:3000
```

## More

[CHANGELOG](CHANGELOG.md) · [DECISIONS](DECISIONS.md) · [POSTMORTEM_V0](POSTMORTEM_V0.md)
