# Evaluation Details & Ablations

Generated from `results/*.json` by `scripts/04_render_readme.py`.

## Held-Out & Development Results

| Metric | FinanceBench<br>v0 dense | FinanceBench<br>v1 test | FinanceBench<br>v2 dev | SEC 10-K<br>v2 frozen | 95% CI<br>(SEC) |
|---|---|---|---|---|---|
| Top-5 page recall | 31/99 (31.3%) | 64/99 (64.6%) | 74/99 (74.7%) | **145/175 (82.9%)** | 77.1 to 88.0 |
| Numeric (strict headline) | **4/71 (5.6%)** | **21/71 (29.6%)** | **23/71 (32.4%)** | **101/134 (75.4%)** | – |
| Numeric (lenient grader) | 14/71 (19.7%) | 32/71 (45.1%) | 36/71 (50.7%) | 117/134 (87.3%) | 81.3 to 92.5 |
| Non-numeric (LLM judge) | – | – | – | **37/41 (90.2%)** | 80.5 to 97.6 |
| False abstention | 18/99 (18.2%) | 17/99 (17.2%) | 15/99 (15.2%) | **9/175 (5.1%)** | 2.3 to 8.6 |
| Unanswerable recall | 20/20 | 25/25 | 24/25 | **25/25** | 86.3 to 100 |

- **Strict vs. lenient grading (`scripts/11_regrade_strict.py`, `scripts/14_strict_regrade_all.py`):** Strict grading extracts only the headline number (ignoring operands/prose), enforces half-ULP precision of the gold answer, and drops `1000x` forgiveness when gold states a unit. Free-text baseline outputs with multiple numbers are marked `needs_review` (`19/71` on `v0` dense, `16/71` on `v1`), lowering automated strict baseline matches to `4/71 (5.6%)`.
- **Retrieval & latency (`test_v2`):** Unrouted dense search hits 107/175 (61.1%) (+21.7 pp paired lift). Latency is p50 `2230.2 ms` and unthrottled p95 `7065.5 ms` (retrieval p50 `141.2 ms`; raw batch p95 `15065.1 ms` includes 15s HTTP 429 sleeps).
- **Unanswerable breakdown (`test_v2`):** `19/25` refused by pre-LLM entity/fiscal-year gates; `6/25` refused post-retrieval/verifier.

## Dev Progression (`n=51` total, `42` numeric)

| Step | Top-5 page | Numeric |
|---|---|---|
| Fixed 384-token chunks, dense only | 19/51 | 12/42 |
| Table-aware chunks | 17/51 | 11/42 |
| bm25s + statement-boosted rank fusion | 33/51 | 13/42 |
| Operand schema + AST verifier | 33/51 | 20/42 |
| Abstention gates | 34/51 | 24/42 |
| Prefix bug fix + sibling table chunks | 42/51 | 25/42 |
| Database-driven router, XBRL, retry | 41/51 | 26/42 |

- Gold-evidence ceiling before XBRL was `30/42`.

## Retrieval Ablation (`dev`)

| Setup | Top 5 | Top 20 |
|---|---|---|
| Dense only / BM25 only | 18/51 / 19/51 | 34/51 / 26/51 |
| Hybrid RRF without routing | 26/51 | 39/51 |
| Dense with company/period routing | 36/51 | 44/51 |
| **Hybrid RRF + routing + statement boost (selected)** | **42/51** | **47/51** |
| Same + cross-encoder reranker (dropped) | 39/51 | 48/51 |
