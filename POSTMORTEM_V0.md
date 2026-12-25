# FilingLens v0 Baseline Failure Post-Mortem (POSTMORTEM_V0.md)

- **Evaluated Split:** `dev` ONLY (51 answerable: 42 numeric, 9 non-numeric + 10 unanswerable probes; `test` untouched)
- **Stack:** `gemini-3.5-flash-lite` (temp=0.0) | `BAAI/bge-base-en-v1.5` (384-token naive fixed chunks, dense top-5)

## 1. Dev Baseline vs. Dev Oracle Ceiling

| Metric | v0 Naive Baseline | Dev Oracle Ceiling | Diagnostic Gap |
| :--- | :--- | :--- | :--- |
| Page Recall@5 | 19/51 (37.3%) | 51/51 (100.0%) | 32/51 gold evidence page sets missed by dense-only top-5 |
| Page MRR | 0.1866 | 1.0 | Boilerplate MD&A outranks primary statements |
| Numeric Accuracy | 12/42 (28.6%) | 26/42 (61.9%) | Retrieval misses explain the majority of baseline errors |
| Non-Numeric Accuracy | 3/9 (33.3%) | N/A | All 6 qualitative misses were retrieval-starved abstentions |
| Abstention Recall | 10/10 (100.0%) | N/A | Prompt abstains cleanly (incl. tr_47fd86156e0f4a19); false abstention on answerables is primary issue |

## 2. Primary Failure Taxonomy (All 35 Dev End-to-End Failures Classified)

*(Note: 12/42 numeric + 3/9 non-numeric = 15/51 answered correctly on dev, leaving 36 failures on raw check minus Boeing legal 01091 graded correct in non-numeric CSV = 35 true end-to-end failures. Four correct answers hit alternate summary pages despite R@5=0: tr_7b257e0c1ebd4d67, tr_003b98a016294c4a, tr_28df007292864180, tr_53a78eb45ffd4cb4.)*

### Bucket A — Wrong Company or Wrong Fiscal Year Filing Retrieved (Doc Missed: 14)
Dense embeddings match generic financial terms (ROA, effective tax rate, gross margin, DPO) to high-frequency MD&A prose in unrelated tickers/years:
- **Numeric (11):** `10420` (`tr_ccc80188b28b4397`, AES ROA -> Walmart), `00585` (`tr_dd0ce16e9e974dfd`, Boeing tax rate -> Ulta/Nike/Walmart), `03473` (`tr_1a029748e7524566`, Coca-Cola 2017 ROA -> Walmart), `09724` (`tr_a2000923d89e4dd8`, Coca-Cola 2021 COGS -> 2022/2017 10-K), `10130` (`tr_c0e153b2f7344ded`, Corning 2020 DPO -> 2021/2022 10-K), `01346` (`tr_a55fdf66c8bf41a1`, Corning 2022 tax rate -> 2021/2020 10-K), `05915` (`tr_700e4d60da474b1f`, CVS 2018 fixed asset turnover -> Kraft/JPM/Lockheed), `04103` (`tr_ac43347a0dfb430c`, General Mills 2019 CCC -> 2020/2022 10-K), `03471` (`tr_0f468d510d574a68`, General Mills 2020 WC ratio -> 3M/AES/2022 10-K), `00669` (`tr_6236b63af1074322`, JnJ gross margin -> Coca-Cola/Adobe), `01490` (`tr_3da20a259ee14895`, JnJ $20B separation gain -> Pfizer).
- **Non-Numeric (3):** `00206` (`tr_f20bce14d202405a`, JPM gross margin -> Coca-Cola/Costco), `01488` (`tr_ea352ba4d6e74163`, JnJ Consumer Health discontinued op -> Pfizer/AES), `00601` (`tr_e709426268de415b`, Ulta SG&A drivers -> Amcor/Costco).

### Bucket B — Right Filing, Primary Statement / Table Page Missed (Page Missed: 14)
Right ticker/year retrieved, but narrative footnotes outranked Consolidated Income Statements, Balance Sheets, Cover Pages, or Segment tables:
- **Numeric (11):** `01290` (`tr_5183a8e8a3794a54`, Boeing 40% US Gov customers p7/9/13), `06272` (`tr_3b0d15201a6647c9`, Coca-Cola 2022 payout ratio p62/65), `02981` (`tr_467c00622fd44e15`, Corning 3-yr op margin p64), `00005` (`tr_cc39d8c6bbb84ebb`, Corning 2022 working capital p59), `00790` (`tr_874bb080fafe4983`, CVS ROA/capital intensity p107/109), `00711` (`tr_7f89550e38144d79`, JnJ inventory turnover p45/46), `00299` (`tr_9d4427de566b4b12`, JPM 2021Q1 segment net revenue p18), `02119` (`tr_0c570958ff704935`, JPM 2021Q1 book value/share p5), `00394` (`tr_71edf24e48f94560`, JPM 2022Q2 segment net income p20), `00603` (`tr_72404096c1f7418f`, Ulta 47 new stores inventory p2), `00605` (`tr_64ed0fe77155449b`, Ulta Q4 buyback % p2).
- **Non-Numeric (3):** `00746` (`tr_13109b2f53fe4016`, Ulta cover page debt securities p0), `00521` (`tr_2273937b72154732`, Ulta acquisitions note p56), `00606` (`tr_c03c70eb3a8346bc`, Ulta wages % sales p1).

### Bucket C — Partial Multi-Statement Hit (1 of 2 Required Statements Retrieved: 4)
Cross-statement ratios retrieved Balance Sheet/Cash Flow (`R@5=1`) but missed the companion Income Statement:
- `00540` (`tr_0129101265ce4c1e`, AES inventory turnover: hit p129 BS, missed p131 P&L), `10136` (`tr_47e008ab39de481e`, General Mills retention ratio: hit p48, missed p44 P&L), `10499` (`tr_bc0e4ab82f1446f6`, Kraft Heinz inventory turnover: hit p51 BS, missed p49 P&L), `04412` (`tr_de914b2eae3c4ce0`, Lockheed asset turnover: hit p68 BS, missed p66 P&L).

### Bucket D — Mid-Table Chunk Split / Missing Scale or Adjacent Row (Table Broken: 3)
Exact gold page retrieved (`R@5=1`), but fixed 384-token windowing severed headers/units or lower rows:
- `04854` (`tr_c8f51eefd7674aac`, General Mills FY2020 FCF: hit p51 Cash Flows, Operating Cash Flow in chunk but CapEx row sliced into next chunk), `00651` (`tr_20e49f28c68c4ea8`, JnJ 2023 vs 2022 EPS growth: hit p0 outlook 3.5%, severed 2022 actual 3.6%), `01107` (`tr_c625dda59d11407c`, CVS legal battles: hit p173 opioid MDL, missed p172 $4.3B settlement/PBM lines).

### Bucket E — Column Shifts & Unverified Multi-Step Arithmetic (Oracle Residual Gap)
Even at 100% page recall in `c2_oracle_dev.json`, raw PyMuPDF text merges multi-year columns (`2022 | 2021 | 2020`) and free-form LLM arithmetic drifts on multi-operand ratios (CCC, ROA signs, CapEx sign subtraction).

## 3. Predictions: Which Commit Fixes Which Bucket

| Bucket | Count | Target Commit | Predicted Fix & Metric Impact |
| :--- | :--- | :--- | :--- |
| A: Doc / Year Missed | 14 | Commit 4 + Commit 5 | `[DOC | ticker | FY | form]` chunk headers (C4) + BM25s lexical match + RRF + FlashRank reranking (C5) -> Dev Recall@5 > 75% |
| B: Statement Page Missed | 14 | Commit 4 + Commit 5 | Markdown table preservation with statement titles (C4) + BM25 exact line-item terms + cross-encoder rerank (C5) |
| C: 1-of-2 Statements Hit | 4 | Commit 5 | Wider dense+BM25 candidate pool (top-30 each -> RRF -> FlashRank) surfaces both P&L and Balance Sheet chunks |
| D: Table Split / Scale Lost | 3 | Commit 4 | Table-aware splitter repeats `[Statement | Column Years | Scale: $ in millions]` header on every table continuation chunk |
| E: Column Shift & Math Drift | Oracle gap | Commit 4 + Commit 7 | `pdfplumber` pipe tables fix column alignment (C4); Pydantic v2 operand extraction + Python AST math verifier fix arithmetic (C7) |
