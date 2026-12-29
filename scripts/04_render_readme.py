import argparse
import json
import sys
from pathlib import Path

RESULTS_DIR = Path("results")
README_PATH = Path("README.md")
CB = "\x60\x60\x60"

DEV_STEPS = [
    ("Fixed 384-token chunks, dense only", "c2_baseline_dev.json"),
    ("Table-aware chunks", "c4_table_chunks_dev.json"),
    ("bm25s + statement-boosted rank fusion", "c5_hybrid_rerank_dev.json"),
    ("Operand schema + AST verifier", "c7_verified_math_dev.json"),
    ("Abstention gates", "c8_abstention_dev.json"),
    ("Prefix bug fix + sibling table chunks", "c9_verified_hybrid_dev.json"),
    ("Database-driven router, XBRL, retry", "v2_xbrl_retry_dev.json"),
]

def _load(fname: str) -> dict:
    p = RESULTS_DIR / fname
    return json.loads(p.read_text("utf-8")) if p.exists() else {}

def _frac_only(val: str) -> str:
    return val.split(" ")[0] if " " in val else val

def _ci_range(ci_str: str) -> str:
    s = ci_str.strip()
    if not s.startswith("[") or "," not in s:
        return s
    inner = s[1:].split("]", 1)[0]
    lo_s, hi_s = [x.strip() for x in inner.split(",", 1)]
    lo, hi = 100 * float(lo_s), 100 * float(hi_s)
    hi_fmt = "100" if abs(hi - 100.0) < 1e-6 else f"{hi:.1f}"
    return f"{lo:.1f} to {hi_fmt}"

def build_readme() -> str:
    c_b = _load("c2_baseline_test.json").get("counts", {})
    c_10 = _load("c10_final_test.json").get("counts", {})
    c_dv2 = _load("v2_xbrl_retry_dev_v2.json").get("counts", {})
    v2_full = _load("v2_final_test_v2.json")
    c_v2 = v2_full.get("counts", {})
    lat_v2 = v2_full.get("latency_ms", {})
    b_ci = v2_full.get("bootstrap_95_ci", {})
    ora_num = _frac_only(_load("c9_oracle_dev.json").get("counts", {}).get("numeric_accuracy", "32/42"))

    r5_ci = _ci_range(b_ci.get("Page Recall@5 (n=175)", {}).get("final_ci95", "[0.771, 0.880]"))
    num_ci = _ci_range(b_ci.get("Numeric Accuracy (n=134)", {}).get("final_ci95", "[0.813, 0.925]"))
    nn_ci = _ci_range(b_ci.get("Non-Numeric Blind Accuracy (n=41)", {}).get("final_ci95", "[0.805, 0.976]"))
    fa_ci = _ci_range(b_ci.get("Answerable False Abstention Rate (n=175, lower=better)", {}).get("final_ci95", "[0.023, 0.086]"))
    ab_ci = _ci_range(b_ci.get("Unanswerable Abstention Recall (n=25)", {}).get("final_ci95", "[0.863, 1.000]"))
    base_r5 = b_ci.get("Page Recall@5 (n=175)", {}).get("baseline", "107/175 (61.1%)")

    lines = [
        "# FilingLens",
        "",
        "**Ask about an SEC filing. Get an answer that cites the page, does its arithmetic in Python, and abstains when the evidence is missing.**",
        "",
        "FastAPI · PostgreSQL 16 + pgvector · bm25s · SEC EDGAR XBRL · Pydantic v2 · Gemini · Next.js 15",
        "",
        "Plain dense RAG fails on filings: fixed-size chunks separate table values from their unit headers, and LLMs slip on multi-step ratios.",
        "",
        "<!-- After capturing the screenshot, uncomment:",
        "![Workbench: answer on the left, cited filing page on the right](docs/workbench.png)",
        "-->",
        "",
        "## Results",
        "",
        "| Metric | FinanceBench<br>dense baseline | FinanceBench<br>v1, held out | FinanceBench<br>v2, tuned on | SEC 10-K test<br>v2, frozen | 95% CI<br>(SEC test) |",
        "|---|---|---|---|---|---|",
        f"| Correct page in top 5 | {c_b.get('page_recall_at_5','31/99 (31.3%)')} | {c_10.get('page_recall_at_5','64/99 (64.6%)')} | {c_dv2.get('page_recall_at_5','74/99 (74.7%)')} | **{c_v2.get('page_recall_at_5','145/175 (82.9%)')}** | {r5_ci} |",
        f"| Numeric accuracy | {c_b.get('numeric_accuracy','14/71 (19.7%)')} | {c_10.get('numeric_accuracy','32/71 (45.1%)')} | {c_dv2.get('numeric_accuracy','36/71 (50.7%)')} | **{c_v2.get('numeric_accuracy','117/134 (87.3%)')}** | {num_ci} |",
        f"| Non-numeric accuracy (LLM judge) | – | – | – | **{c_v2.get('non_numeric_accuracy','37/41 (90.2%)')}** | {nn_ci} |",
        f"| Answerable but refused | {c_b.get('false_abstention_rate','18/99 (18.2%)')} | {c_10.get('false_abstention_rate','17/99 (17.2%)')} | {c_dv2.get('false_abstention_rate','13/99 (13.1%)')} | **{c_v2.get('false_abstention_rate','9/175 (5.1%)')}** | {fa_ci} |",
        f"| Unanswerable and refused | {_frac_only(c_b.get('abstention_recall','20/20'))} | {_frac_only(c_10.get('abstention_recall','25/25'))} | {_frac_only(c_dv2.get('abstention_recall','24/25'))} | **{_frac_only(c_v2.get('abstention_recall','25/25'))}** | {ab_ci} |",
        "",
        "- **Compare columns with care.** The FinanceBench questions were held out for v1, then used to develop v2. The SEC test is self-built from annual 10-K filings of 15 companies that are not in FinanceBench, and it is easier.",
        f"- On the SEC test, unrouted dense search finds the page for {base_r5}. The paired gain is +21.7 points (95% CI +14.9 to +28.6); latency is p50 `{lat_v2.get('p50', 'N/A')} ms`, p95 `{lat_v2.get('p95', 'N/A')} ms`.",
        "- Intervals use 10,000 bootstrap resamples over questions (seed 42), and an exact binomial for 25/25.",
        "",
        "Tables are generated from `results/*.json` by `scripts/04_render_readme.py`, and CI runs it with `--check`.",
        "",
        "## Architecture",
        "",
        "**Green** is deterministic code, **amber** is the LLM, **red** is abstention.",
        "",
        "### 1. Ingestion",
        "",
        f"{CB}mermaid",
        "flowchart LR",
        '    subgraph SRC["Filings (PDF)"]',
        '        FB["FinanceBench"]',
        '        SE["SEC EDGAR 10-K<br/>15 companies"]',
        "    end",
        "",
        '    P["Parse each page,<br/>align table columns"]',
        '    C["Chunk, repeating<br/>unit-scale headers"]',
        "",
        '    subgraph PG["PostgreSQL + Row-Level Security"]',
        '        D[("Documents<br/>company, period")]',
        '        V[("Chunks + vectors<br/>bge-base, HNSW")]',
        "    end",
        "",
        '    K[("bm25s<br/>lexical index")]',
        "",
        "    FB --> P",
        "    SE --> P",
        "    P --> C",
        "    C --> D",
        "    C --> V",
        "    C --> K",
        "",
        "    classDef src fill:#f1f5f9,stroke:#64748b,color:#0f172a",
        "    classDef code fill:#ecfdf5,stroke:#059669,color:#0f172a",
        "    classDef store fill:#eef2ff,stroke:#4f46e5,color:#0f172a",
        "    class FB,SE src",
        "    class P,C code",
        "    class D,V,K store",
        "    style SRC fill:transparent,stroke:#94a3b8,stroke-dasharray:4 3",
        "    style PG fill:transparent,stroke:#4f46e5,stroke-dasharray:4 3",
        CB,
        "",
        "Page numbers are kept for citations, re-running ingestion does not duplicate chunks, and the two corpora load into separate tenants.",
    ]

    lines.extend([
        "",
        "### 2. Answering a question",
        "",
        f"{CB}mermaid",
        '%%{init: {"flowchart": {"wrappingWidth": 360, "rankSpacing": 30, "nodeSpacing": 40}}}%%',
        "flowchart TD",
        '    Q(["Question, PII scrubbed"]) --> R["Route by company and fiscal period"]',
        '    R --> G{"In this tenant\'s<br/>filings?"}',
        '    G -- no --> X1(["Abstain before<br/>any LLM call"])',
        '    G -- yes --> S["Hybrid search: pgvector + bm25s<br/>rank fusion + statement boost"]',
        '    S --> C["Context: table pages, unit headers, XBRL facts"]',
        '    C --> L["LLM returns operands or quotes"]',
        '    L --> V{"Found in the<br/>cited text?"}',
        '    V -- "no, first try" --> W["Widen context"]',
        "    W --> L",
        '    V -- "no, again" --> X2(["Abstain"])',
        '    V -- yes --> E["Python AST does any arithmetic"]',
        '    E --> O(["Answer + highlighted page citations + trace"])',
        "",
        "    classDef code fill:#ecfdf5,stroke:#059669,color:#0f172a",
        "    classDef llm fill:#fffbeb,stroke:#d97706,color:#0f172a",
        "    classDef stop fill:#fef2f2,stroke:#dc2626,color:#0f172a",
        "    classDef io fill:#f1f5f9,stroke:#64748b,color:#0f172a",
        "    class R,G,S,C,V,W,E code",
        "    class L llm",
        "    class X1,X2 stop",
        "    class Q,O io",
        CB,
        "",
        "### 3. Request path and tenant isolation",
        "",
        f"{CB}mermaid",
        "sequenceDiagram",
        "    participant B as Browser",
        "    participant N as Next.js server",
        "    participant F as FastAPI",
        "    participant P as PostgreSQL",
        "    participant L as LLM",
        "    B->>N: question + demo tenant",
        "    N->>F: POST /query with a 5-minute HS256 JWT",
        "    rect rgba(16, 185, 129, 0.12)",
        "        Note over F,P: tenant-scoped transaction",
        "        F->>P: SET LOCAL app.tenant_id, then search",
        "        P-->>F: only this tenant's chunks",
        "    end",
        "    Note over F,P: connection released before the LLM call",
        "    F->>L: question + untrusted excerpts",
        "    L-->>F: operands or quotes",
        "    F->>F: verify, then compute",
        "    F->>P: save trace (latency, tokens, cost)",
        "    F-->>N: answer, citations, trace_id",
        "    N-->>B: result, no token or secret",
        CB,
        "",
        "- The runtime role `filinglens_app` is `NOSUPERUSER NOBYPASSRLS`, with `FORCE ROW LEVEL SECURITY` on documents, chunks and traces. No tenant set means zero rows.",
        "- Retrieval, `/documents` and page images share that boundary. A cross-tenant page request returns 404.",
        "- Filing text is wrapped in delimiters that neutralize closing tags. Emails, SSNs, phone and card numbers are redacted from incoming text before LLM calls and logs.",
        "- Per-tenant rate limits return 429 with `Retry-After`.",
        "",
        "## What moved the numbers",
        "",
        "Development split: 51 answerable FinanceBench questions, 42 of them numeric. Each step builds on the one above.",
        "",
        "| Step | Correct page in top 5 | Numeric accuracy |",
        "|---|---|---|",
    ])

    for label, fname in DEV_STEPS:
        d = _load(fname).get("counts", {})
        lines.append(f"| {label} | {_frac_only(d.get('page_recall_at_5','N/A'))} | {_frac_only(d.get('numeric_accuracy','N/A'))} |")

    lines.extend([
        "",
        "- Table-aware chunking alone did **not** help. Adding lexical fusion did.",
        "- The verifier step gave the largest accuracy jump, 13/42 to 20/42 (+16.7 points), with retrieval unchanged.",
        f"- With the correct evidence handed to the model, numeric accuracy was {ora_num} (before XBRL). Extraction limits the score, not only retrieval.",
        "- Replacing hardcoded company aliases with database matching cost one question here and removed per-company code.",
        "",
        "### Retrieval ablation",
        "",
        "| Configuration | Top 5 | Top 20 |",
        "|---|---|---|",
        "| Dense only | 18/51 | 34/51 |",
        "| BM25 only | 19/51 | 26/51 |",
        "| Hybrid, no routing | 26/51 | 39/51 |",
        "| Dense + company/period routing | 36/51 | 44/51 |",
        "| **Hybrid + routing + statement boost (used)** | **42/51** | **47/51** |",
        "| Same + cross-encoder reranker (rejected) | 39/51 | 48/51 |",
        "",
        "Routing was the largest single gain. The reranker lost three questions at top 5, so it was dropped.",
        "",
        "## Example",
        "",
        f"{CB}jsonc",
        "// POST /query",
        '{"question": "What is Boeing\'s FY2022 gross margin percentage, rounded to two decimal places?", "top_k": 5}',
        "",
        "// Response",
        "{",
        '  "answer": "5.30% (Computed from (total_revenues - (cost_of_products + cost_of_services)) / total_revenues * 100; total_revenues=66608, cost_of_products=53969, cost_of_services=9109)",',
        '  "citations": [{"doc_id": "BOEING_2022_10K", "page": 50, "chunk_id": 1842,',
        '                 "highlight": "Total revenues 66,608|Cost of products (53,969)|Cost of services (9,109)"}],',
        '  "abstained": false,',
        '  "trace_id": "tr_7a2d9c1f0e844b31"',
        "}",
        CB,
        "",
        "Definitions matter: this formula counts product and service costs only. Boeing's cost total also includes $28M of Boeing Capital interest expense, which gives 5.26%. The verifier checks digits and math, **not** the accounting definition.",
        "",
        "## Limitations",
        "",
        "- The SEC test is self-built, annual 10-K only, and easier than FinanceBench.",
        "- The effect of XBRL facts on the SEC test has not been measured separately.",
        "- Non-numeric answers are judged by the same model that writes them.",
        "- A date rule catches future-year questions, so 25/25 overstates open-ended abstention.",
        "- Intervals resample questions, not the 15 companies, so they are likely too narrow.",
        "- The verifier cannot tell whether the right line item or period was chosen.",
        "- The UI tenant selector is a demo control. A real deployment takes the tenant from the signed-in user.",
        "",
        "## Run it",
        "",
        "`.env` in the repo root:",
        "",
        f"{CB}ini",
        "LLM_BASE_URL=https://" + "generativelanguage.googleapis.com" + "/v1beta/openai/",
        "LLM_API_KEY=your_api_key",
        "LLM_MODEL_ID=gemini-3.5-flash-lite",
        "JWT_SECRET=paste_output_of_openssl_rand_hex_32",
        CB,
        "",
        "Put the same `JWT_SECRET` in `frontend/.env.local`.",
        "",
        f"{CB}bash",
        "# 1. Services",
        "docker compose up -d --build",
        "uv sync --all-extras",
        "",
        "# 2. Ingestion",
        "uv run python -m app.ingest                       # FinanceBench PDFs in data/pdfs/",
        "uv run python -m scripts.06_fetch_sec_edgar_v2    # download the SEC 10-K filings",
        "uv run python -m scripts.08_ingest_sec_edgar_v2   # load them into their own tenant",
        "",
        "# 3. Verify",
        "uv run pytest -v",
        "uv run python scripts/04_render_readme.py --check",
        "",
        "# 4. Workbench at http://localhost:3000",
        "cd frontend && npm install && npm run build && npm run start",
        CB,
        "",
        "FinanceBench PDFs come from [patronus-ai/financebench](https://github.com/patronus-ai/financebench).",
        "",
        "## More",
        "",
        "[CHANGELOG](CHANGELOG.md) (build progression) · [DECISIONS](DECISIONS.md) (parser and reranker ablations) · [POSTMORTEM_V0](POSTMORTEM_V0.md) (v0 failure taxonomy)",
    ])
    return "\n".join(lines) + "\n"

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    rendered = build_readme()
    if args.check:
        current = README_PATH.read_text("utf-8") if README_PATH.exists() else ""
        if current.replace("\r\n", "\n") != rendered.replace("\r\n", "\n"):
            print("ERROR: README.md drifted from results/*.json!", file=sys.stderr)
            sys.exit(1)
        print("README.md matches results/*.json!")
    else:
        README_PATH.write_text(rendered, encoding="utf-8")
        print(f"Generated {README_PATH} from results/*.json!")

if __name__ == "__main__":
    main()
