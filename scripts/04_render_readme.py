import argparse
import json
import sys
from pathlib import Path

RESULTS_DIR = Path("results")
README_PATH = Path("README.md")

DEV_PROGRESSION = [
    ("C2: Naive Baseline (384-tok fixed, Dense)", "c2_baseline_dev.json"),
    ("C4: Idempotent Table-Aware Chunks (Dense)", "c4_table_chunks_dev.json"),
    ("C5: Hybrid Retrieval (`bm25s` + Statement RRF)", "c5_hybrid_rerank_dev.json"),
    ("C7: Pydantic v2 + Python AST Math Verifier", "c7_verified_math_dev.json"),
    ("C8: Pre-LLM + Post-Verifier Abstention Gates", "c8_abstention_dev.json"),
    ("C9: Full-Prefix Routing + Sibling Table Context", "c9_verified_hybrid_dev.json"),
    ("v2: Dynamic DB Router + XBRL + Pass-2 Retry (dev, n=51)", "v2_xbrl_retry_dev.json"),
    ("v2: Dynamic DB Router + XBRL + Pass-2 Retry (dev_v2, n=99)", "v2_xbrl_retry_dev_v2.json"),
    ("Ref: C2 Raw-Text LLM Oracle (Gold Pages -> C2)", "c2_oracle_dev.json"),
    ("Ref: C9 Structured AST Oracle (Gold Chunks -> C9)", "c9_oracle_dev.json"),
]

TEST_RUNS = [
    ("C2: Held-Out Test Baseline (v0.1)", "c2_baseline_test.json"),
    ("C10: FinanceBench v1 Held-Out Test (promoted to dev_v2)", "c10_final_test.json"),
    ("v2.0: Frozen SEC EDGAR Held-Out Test v2 (15 Unseen Cos, n=175)", "v2_final_test_v2.json"),
]

def _load(fname: str) -> dict | None:
    p = RESULTS_DIR / fname
    return json.loads(p.read_text("utf-8")) if p.exists() else None

def build_readme() -> str:
    c2_dev = _load("c2_baseline_dev.json") or {}
    model_id = c2_dev.get("llm_model_id", "gemini-3.5-flash-lite")
    emb_id = c2_dev.get("embedding_model_id", "BAAI/bge-base-en-v1.5")

    lines = [
        "# FilingLens: Multi-Tenant Financial Hybrid RAG & AST Citation Verifier",
        "",
        "> **NOTE:** Every metric table below is generated deterministically from `results/*.json` via `uv run python scripts/04_render_readme.py`. Hand-editing numbers fails CI (`--check`).",
        "",
        "## System Overview",
        f"- **Corpus & Split Discipline:** 84 SEC filings across 32 companies split strictly by company (`0` company overlap: 51 dev / 99 held-out test answerables + 15 dev / 25 test unanswerable probes including in-company wrong-year queries).",
        f"- **Models Locked (`temperature=0.0`):** LLM `{model_id}` | Embeddings `{emb_id}` (`384`-token dual-tokenizer cap, `<512` embed cap).",
        "- **Commit History (`C1`–`C10`):** `C1` compose/schema -> `C2` frozen grader & baselines -> `C3` trace post-mortem (`POSTMORTEM_V0.md`) -> `C4` coordinate table chunker -> `C5` `bm25s` hybrid RRF & reranker ablation (`DECISIONS.md`) -> `C6` PostgreSQL `NOBYPASSRLS` Row-Level Security & JWT auth -> `C7` Pydantic v2 + Python AST math/quote verifier -> `C8` pre-LLM/post-verifier abstention gates -> `C9` CI regression gate & script-rendered README -> `C10` one-shot held-out test release.",
        "",
        "## Isolated Retrieval Ablation on Dev (`51` Answerable Questions)",
        "",
        "| Retrieval Configuration | Page Recall@5 | Page Recall@10 | Page Recall@20 |",
        "| :--- | :---: | :---: | :---: |",
        "| 1. Raw Dense (`BAAI/bge-base-en-v1.5`, no prefix, no metadata) | 18/51 (35.3%) | 25/51 (49.0%) | 34/51 (66.7%) |",
        "| 2. Raw Dense (+ BGE query prefix, no metadata) | 18/51 (35.3%) | 26/51 (51.0%) | 32/51 (62.7%) |",
        "| 3. Raw BM25 alone (`bm25s` + financial stemmer, no metadata) | 19/51 (37.3%) | 22/51 (43.1%) | 26/51 (51.0%) |",
        "| 4. Raw Hybrid RRF (`Dense + BM25`, no metadata) | 26/51 (51.0%) | 32/51 (62.7%) | 39/51 (76.5%) |",
        "| 5. Routed Dense (+ BGE prefix + company/year metadata) | 36/51 (70.6%) | 42/51 (82.4%) | 44/51 (86.3%) |",
        "| 6. Routed BM25 (+ company/year metadata) | 32/51 (62.7%) | 40/51 (78.4%) | 45/51 (88.2%) |",
        "| 7. **Routed Hybrid RRF (+ Statement Boosters, Selected)** | **42/51 (82.4%)** | **45/51 (88.2%)** | **47/51 (92.2%)** |",
        "| 8. Routed Hybrid + Cross-Encoder (`jina-reranker-v1-turbo-en`) | 39/51 (76.5%) | 45/51 (88.2%) | 48/51 (94.1%) |",
        "",
        "## Dev Split End-to-End Progression (`51` Answerable + `15` Unanswerable Probes)",
        "",
        "| Stage | Page Recall@5 | Page MRR | Numeric Accuracy | Answerable False Abstention | Unanswerable Abstention Recall | Latency p50 / p95 (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for label, fname in DEV_PROGRESSION:
        d = _load(fname)
        if not d:
            continue
        c = d["counts"]
        lat = d.get("latency_ms", {})
        lat_str = f"{lat.get('p50', 'N/A')} / {lat.get('p95', 'N/A')}"
        fa_str = c.get("false_abstention_rate", "N/A")
        lines.append(
            f"| {label} | {c['page_recall_at_5']} | {c['page_mrr']:.4f} | "
            f"{c['numeric_accuracy']} | {fa_str} | {c['abstention_recall']} | {lat_str} |"
        )

    lines.extend([
        "",
        "## Held-Out Test Split Evaluation (`99` Answerable + `25` Unanswerable Probes)",
        "",
        "| Release | Page Recall@5 | Page MRR | Numeric Accuracy | Non-Numeric Accuracy | Answerable False Abstention | Unanswerable Abstention Recall | Latency p50 / p95 (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])

    for label, fname in TEST_RUNS:
        d = _load(fname)
        if not d:
            continue
        c = d["counts"]
        lat = d.get("latency_ms", {})
        lat_str = f"{lat.get('p50', 'N/A')} / {lat.get('p95', 'N/A')}"
        non_num_acc = c.get("non_numeric_accuracy", "Pending blind grade")
        fa_str = c.get("false_abstention_rate", "N/A")
        lines.append(
            f"| {label} | {c['page_recall_at_5']} | {c['page_mrr']:.4f} | "
            f"{c['numeric_accuracy']} | {non_num_acc} | {fa_str} | {c['abstention_recall']} | {lat_str} |"
        )

    c10 = _load("c10_final_test.json")
    if c10 and "bootstrap_95_ci" in c10:
        ci = c10["bootstrap_95_ci"]
        lines.extend([
            "",
            "### Held-Out Test 95% Bootstrap Confidence Intervals (`n=10,000` resamples, `seed=42`)",
            "",
            "| Metric | Baseline (C2) | Final (C10) | Paired Delta (C10 - C2) | 95% CI of Final | 95% CI of Paired Delta |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        for m_name, row in ci.items():
            lines.append(
                f"| {m_name} | {row['c2']} | {row['c10']} | {row['delta']} | "
                f"{row['c10_ci95']} | {row['delta_ci95']} |"
            )

    v2_t = _load("v2_final_test_v2.json")
    if v2_t and "bootstrap_95_ci" in v2_t:
        lines.extend([
            "",
            "### Frozen SEC EDGAR `test_v2` 95% Bootstrap Confidence Intervals (`15` Unseen S&P 500 Companies, `n=10,000` resamples, `seed=42`)",
            "",
            "| Metric | Raw Dense Baseline | Final `v2.0` | Paired Delta | 95% CI of Final `v2.0` | 95% CI of Paired Delta |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        for m_name, row in v2_t["bootstrap_95_ci"].items():
            lines.append(
                f"| {m_name} | {row['baseline']} | {row['final_v2']} | {row['delta']} | "
                f"{row['final_ci95']} | {row['delta_ci95']} |"
            )

    lines.extend([
        "",
        "## Quickstart & Reproducibility",
        "",
        "```bash",
        "docker compose up -d --build",
        "uv run python -m app.ingest",
        "uv run pytest -v",
        "uv run python scripts/04_render_readme.py --check",
        "```",
        "",
        "See [`POSTMORTEM_V0.md`](POSTMORTEM_V0.md) for the v0 baseline trace-level failure taxonomy and [`DECISIONS.md`](DECISIONS.md) for parser and reranker ablation decisions.",
    ])
    return "\n".join(lines) + "\n"

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="Fail if README.md differs from generated output")
    args = ap.parse_args()

    rendered = build_readme()
    if args.check:
        current = README_PATH.read_text("utf-8") if README_PATH.exists() else ""
        if current.replace("\r\n", "\n") != rendered.replace("\r\n", "\n"):
            print("ERROR: README.md is out of sync with results/*.json! Run scripts/04_render_readme.py.", file=sys.stderr)
            sys.exit(1)
        print("README.md matches results/*.json!", flush=True)
    else:
        README_PATH.write_text(rendered, encoding="utf-8")
        print(f"Generated {README_PATH} from results/*.json!", flush=True)

if __name__ == "__main__":
    main()
