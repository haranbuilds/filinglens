# Changelog

- **v2.1.0:** Next.js TypeScript analyst workbench (`frontend/`) with server-side `HS256` JWT proxy routes, RLS tenant document browser (`GET /documents`), PyMuPDF yellow operand row highlighting (`GET /documents/{doc_id}/pages/{page}`), and deterministic operand-generated explanations (eliminating free-text LLM prose math contradictions).
- **v2.0.0:** Frozen 15-company, 175-question SEC EDGAR `test_v2` split (`0` company overlap with FinanceBench); promoted `v1` test (`n=99`) to `dev_v2`; added dynamic DB company/ticker routing, question-filtered SEC EDGAR XBRL CompanyFacts reference (`app/xbrl.py`), verifier-guided Pass-2 retrieval retry, and blind LLM-as-judge non-numeric grading.
- **v1.0.0 (C10):** First held-out evaluation on 18 unseen FinanceBench companies (`n=99` answerables + `25` unanswerables) with paired 10,000-resample bootstrap 95% confidence intervals.
- **C9:** GitHub Actions `pgvector` + RLS CI workflow, `scripts/04_render_readme.py --check` drift gate, multi-token company prefix fix (`JOHNSON_JOHNSON`), sibling table-chunk expansion, and C9 structured AST oracle (`76.2%`).
- **C8:** Pre-LLM out-of-corpus / fiscal-period abstention gate and post-verifier coverage gate.
- **C7:** Pydantic v2 structured operand extraction paired with a safe Python AST arithmetic and digit-grounding verifier (`app/verifier.py`).
- **C6:** PostgreSQL 16 `FORCE ROW LEVEL SECURITY` (`filinglens_app` `NOBYPASSRLS` role), `HS256` Bearer JWT tenant binding, and `<untrusted_filing_excerpt>` prompt-injection delimiting (`0` cross-tenant canary leaks).
- **C5:** Tenant-versioned `bm25s` financial stemmer + BGE dense Reciprocal Rank Fusion (`k=60`) and cross-encoder reranker ablations (`DECISIONS.md`).
- **C4:** Idempotent atomic PDF ingestion with coordinate-aligned table chunking, repeated unit/scale banners, and multi-row column headers.
- **C3:** Trace-level baseline failure post-mortem across 51 dev queries (`POSTMORTEM_V0.md`).
- **C2:** Frozen unit/scale-aware numeric grader (`evals/grader.py`), `dev`/`test` baselines, and raw-page LLM oracle ceiling.
- **C1:** Docker Compose (`pgvector:0.8.0-pg16` + FastAPI), `traces` audit schema, and 384-token dual-tokenizer naive baseline.
