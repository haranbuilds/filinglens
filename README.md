# FilingLens: Multi-Tenant Financial Hybrid RAG & AST Citation Verifier

> **NOTE:** Every metric table below is generated deterministically from `results/*.json` via `uv run python scripts/04_render_readme.py`. Hand-editing numbers fails CI (`--check`).

## System Overview
- **Corpus & Split Discipline:** 84 SEC filings across 32 companies split strictly by company (`0` company overlap: 51 dev / 99 held-out test answerables + 15 dev / 25 test unanswerable probes including in-company wrong-year queries).
- **Models Locked (`temperature=0.0`):** LLM `gemini-3.5-flash-lite` | Embeddings `BAAI/bge-base-en-v1.5` (`384`-token dual-tokenizer cap, `<512` embed cap).
- **Commit History (`C1`–`C10`):** `C1` compose/schema -> `C2` frozen grader & baselines -> `C3` trace post-mortem (`POSTMORTEM_V0.md`) -> `C4` coordinate table chunker -> `C5` `bm25s` hybrid RRF & reranker ablation (`DECISIONS.md`) -> `C6` PostgreSQL `NOBYPASSRLS` Row-Level Security & JWT auth -> `C7` Pydantic v2 + Python AST math/quote verifier -> `C8` pre-LLM/post-verifier abstention gates -> `C9` CI regression gate & script-rendered README -> `C10` one-shot held-out test release.

## Isolated Retrieval Ablation on Dev (`51` Answerable Questions)

| Retrieval Configuration | Page Recall@5 | Page Recall@10 | Page Recall@20 |
| :--- | :---: | :---: | :---: |
| 1. Raw Dense (`BAAI/bge-base-en-v1.5`, no prefix, no metadata) | 18/51 (35.3%) | 25/51 (49.0%) | 34/51 (66.7%) |
| 2. Raw Dense (+ BGE query prefix, no metadata) | 18/51 (35.3%) | 26/51 (51.0%) | 32/51 (62.7%) |
| 3. Raw BM25 alone (`bm25s` + financial stemmer, no metadata) | 19/51 (37.3%) | 22/51 (43.1%) | 26/51 (51.0%) |
| 4. Raw Hybrid RRF (`Dense + BM25`, no metadata) | 26/51 (51.0%) | 32/51 (62.7%) | 39/51 (76.5%) |
| 5. Routed Dense (+ BGE prefix + company/year metadata) | 36/51 (70.6%) | 42/51 (82.4%) | 44/51 (86.3%) |
| 6. Routed BM25 (+ company/year metadata) | 32/51 (62.7%) | 40/51 (78.4%) | 45/51 (88.2%) |
| 7. **Routed Hybrid RRF (+ Statement Boosters, Selected)** | **42/51 (82.4%)** | **45/51 (88.2%)** | **47/51 (92.2%)** |
| 8. Routed Hybrid + Cross-Encoder (`jina-reranker-v1-turbo-en`) | 39/51 (76.5%) | 45/51 (88.2%) | 48/51 (94.1%) |

## Dev Split End-to-End Progression (`51` Answerable + `15` Unanswerable Probes)

| Stage | Page Recall@5 | Page MRR | Numeric Accuracy | Answerable False Abstention | Unanswerable Abstention Recall | Latency p50 / p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| C2: Naive Baseline (384-tok fixed, Dense) | 19/51 (37.3%) | 0.1866 | 12/42 (28.6%) | N/A | 10/10 (100.0%) | 1627.3 / 3112.3 |
| C4: Idempotent Table-Aware Chunks (Dense) | 17/51 (33.3%) | 0.1833 | 11/42 (26.2%) | N/A | 10/10 (100.0%) | 3468.6 / 6324.8 |
| C5: Hybrid Retrieval (`bm25s` + Statement RRF) | 33/51 (64.7%) | 0.4402 | 13/42 (31.0%) | N/A | 10/10 (100.0%) | 1988.3 / 9962.5 |
| C7: Pydantic v2 + Python AST Math Verifier | 33/51 (64.7%) | 0.4402 | 20/42 (47.6%) | N/A | 10/10 (100.0%) | 2271.4 / 9116.7 |
| C8: Pre-LLM + Post-Verifier Abstention Gates | 34/51 (66.7%) | 0.5458 | 24/42 (57.1%) | N/A | 10/10 (100.0%) | 1622.4 / 3157.3 |
| C9: Full-Prefix Routing + Sibling Table Context | 42/51 (82.4%) | 0.5144 | 25/42 (59.5%) | 7/51 (13.7%) | 15/15 (100.0%) | 2366.0 / 10952.7 |
| Ref: C2 Raw-Text LLM Oracle (Gold Pages -> C2) | 51/51 (100.0%) | 1.0000 | 26/42 (61.9%) | N/A | N/A | 2418.1 / 5365.7 |
| Ref: C9 Structured AST Oracle (Gold Chunks -> C9) | 51/51 (100.0%) | 1.0000 | 32/42 (76.2%) | 5/51 (9.8%) | N/A | 2062.5 / 17577.6 |

## Held-Out Test Split Evaluation (`99` Answerable + `25` Unanswerable Probes)

| Release | Page Recall@5 | Page MRR | Numeric Accuracy | Non-Numeric Accuracy | Answerable False Abstention | Unanswerable Abstention Recall | Latency p50 / p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| C2: Held-Out Test Baseline (v0.1) | 31/99 (31.3%) | 0.2204 | 14/71 (19.7%) | Pending blind grade | N/A | 20/20 (100.0%) | 1790.1 / 4685.9 |
| C10: Held-Out Test Final Release (v1.0) | 64/99 (64.6%) | 0.5111 | 32/71 (45.1%) | Pending blind grade | N/A | 25/25 (100.0%) | 1693.0 / 2433.6 |

## Quickstart & Reproducibility

```bash
docker compose up -d --build
uv run python -m app.ingest
uv run pytest -v
uv run python scripts/04_render_readme.py --check
```

See [`POSTMORTEM_V0.md`](POSTMORTEM_V0.md) for the v0 baseline trace-level failure taxonomy and [`DECISIONS.md`](DECISIONS.md) for parser and reranker ablation decisions.
