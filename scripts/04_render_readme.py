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
    ("Ref: Dev Oracle Ceiling (Gold Pages -> LLM)", "c2_oracle_dev.json"),
]

TEST_RUNS = [
    ("C2: Held-Out Test Baseline (v0.1)", "c2_baseline_test.json"),
    ("C10: Held-Out Test Final Release (v1.0)", "c10_final_test.json"),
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
        f"- **Corpus & Split Discipline:** 84 SEC filings across 32 companies split strictly by company (`0` company overlap: 51 dev / 99 held-out test answerables + 10 dev / 20 test unanswerable probes).",
        f"- **Models Locked (`temperature=0.0`):** LLM `{model_id}` | Embeddings `{emb_id}` (`384`-token dual-tokenizer cap, `<512` embed cap).",
        "- **Security & Auditability:** PostgreSQL 16 + `pgvector` HNSW with fail-closed Row-Level Security (`FORCE ROW LEVEL SECURITY` on `filinglens_app` `NOBYPASSRLS` role), `HS256` Bearer JWT tenant binding, `<untrusted_filing_excerpt>` prompt-injection sandboxing, and full `traces` logging.",
        "- **Verification & Guardrails:** Coordinate-aligned table chunking with repeated scale/column headers, tenant-versioned `bm25s` + BGE dense Reciprocal Rank Fusion (`k=60`), Pydantic v2 operand extraction, safe Python AST arithmetic/quote verification, and pre-LLM out-of-corpus abstention gates.",
        "",
        "## Dev Split Ablation Progression (`51` Answerable + `10` Unanswerable Probes)",
        "",
        "| Stage | Page Recall@5 | Page MRR | Numeric Accuracy | Abstention Recall | Latency p50 / p95 (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]

    for label, fname in DEV_PROGRESSION:
        d = _load(fname)
        if not d:
            continue
        c = d["counts"]
        lat = d.get("latency_ms", {})
        lat_str = f"{lat.get('p50', 'N/A')} / {lat.get('p95', 'N/A')}"
        lines.append(
            f"| {label} | {c['page_recall_at_5']} | {c['page_mrr']:.4f} | "
            f"{c['numeric_accuracy']} | {c['abstention_recall']} | {lat_str} |"
        )

    lines.extend([
        "",
        "## Held-Out Test Split Evaluation (`99` Answerable + `20` Unanswerable Probes)",
        "",
        "| Release | Page Recall@5 | Page MRR | Numeric Accuracy | Non-Numeric Accuracy | Abstention Recall | Latency p50 / p95 (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])

    for label, fname in TEST_RUNS:
        d = _load(fname)
        if not d:
            continue
        c = d["counts"]
        lat = d.get("latency_ms", {})
        lat_str = f"{lat.get('p50', 'N/A')} / {lat.get('p95', 'N/A')}"
        non_num_acc = c.get("non_numeric_accuracy", "Pending Day-7 blind grade")
        lines.append(
            f"| {label} | {c['page_recall_at_5']} | {c['page_mrr']:.4f} | "
            f"{c['numeric_accuracy']} | {non_num_acc} | {c['abstention_recall']} | {lat_str} |"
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
        if current != rendered:
            print("ERROR: README.md is out of sync with results/*.json! Run scripts/04_render_readme.py.", file=sys.stderr)
            sys.exit(1)
        print("README.md matches results/*.json!", flush=True)
    else:
        README_PATH.write_text(rendered, encoding="utf-8")
        print(f"Generated {README_PATH} from results/*.json!", flush=True)

if __name__ == "__main__":
    main()
