# FilingLens: Multi-Tenant Financial Hybrid RAG & AST Citation Verifier

> **NOTE:** Every metric table below is generated deterministically from `results/*.json` via `uv run python scripts/04_render_readme.py`. Hand-editing numbers fails CI (`--check`).

## System Overview
- **Corpus & Split Discipline:** 84 SEC filings across 32 companies split strictly by company (`0` company overlap: 51 dev / 99 held-out test answerables + 10 dev / 20 test unanswerable probes).
- **Models Locked (`temperature=0.0`):** LLM `gemini-3.5-flash-lite` | Embeddings `BAAI/bge-base-en-v1.5` (`384`-token dual-tokenizer cap, `<512` embed cap).
- **Security & Auditability:** PostgreSQL 16 + `pgvector` HNSW with fail-closed Row-Level Security (`FORCE ROW LEVEL SECURITY` on `filinglens_app` `NOBYPASSRLS` role), `HS256` Bearer JWT tenant binding, `<untrusted_filing_excerpt>` prompt-injection sandboxing, and full `traces` logging.
- **Verification & Guardrails:** Coordinate-aligned table chunking with repeated scale/column headers, tenant-versioned `bm25s` + BGE dense Reciprocal Rank Fusion (`k=60`), Pydantic v2 operand extraction, safe Python AST arithmetic/quote verification, and pre-LLM out-of-corpus abstention gates.

## Dev Split Ablation Progression (`51` Answerable + `10` Unanswerable Probes)

| Stage | Page Recall@5 | Page MRR | Numeric Accuracy | Abstention Recall | Latency p50 / p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| C2: Naive Baseline (384-tok fixed, Dense) | 19/51 (37.3%) | 0.1866 | 12/42 (28.6%) | 10/10 (100.0%) | 1627.3 / 3112.3 |
| C4: Idempotent Table-Aware Chunks (Dense) | 17/51 (33.3%) | 0.1833 | 11/42 (26.2%) | 10/10 (100.0%) | 3468.6 / 6324.8 |
| C5: Hybrid Retrieval (`bm25s` + Statement RRF) | 33/51 (64.7%) | 0.4402 | 13/42 (31.0%) | 10/10 (100.0%) | 1988.3 / 9962.5 |
| C7: Pydantic v2 + Python AST Math Verifier | 33/51 (64.7%) | 0.4402 | 20/42 (47.6%) | 10/10 (100.0%) | 2271.4 / 9116.7 |
| C8: Pre-LLM + Post-Verifier Abstention Gates | 34/51 (66.7%) | 0.5458 | 24/42 (57.1%) | 10/10 (100.0%) | 1622.4 / 3157.3 |
| Ref: Dev Oracle Ceiling (Gold Pages -> LLM) | 51/51 (100.0%) | 1.0000 | 26/42 (61.9%) | N/A | 2418.1 / 5365.7 |

## Held-Out Test Split Evaluation (`99` Answerable + `20` Unanswerable Probes)

| Release | Page Recall@5 | Page MRR | Numeric Accuracy | Non-Numeric Accuracy | Abstention Recall | Latency p50 / p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| C2: Held-Out Test Baseline (v0.1) | 31/99 (31.3%) | 0.2204 | 14/71 (19.7%) | Pending Day-7 blind grade | 20/20 (100.0%) | 1790.1 / 4685.9 |

## Quickstart & Reproducibility

```bash
docker compose up -d --build
uv run python -m app.ingest
uv run pytest -v
uv run python scripts/04_render_readme.py --check
```

See [`POSTMORTEM_V0.md`](POSTMORTEM_V0.md) for the v0 baseline trace-level failure taxonomy and [`DECISIONS.md`](DECISIONS.md) for parser and reranker ablation decisions.
