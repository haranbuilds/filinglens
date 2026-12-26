# Architecture & Day-1 Spike Decisions

## 1. Table Parser Spike (5 Dev Filings — Financial Evidence Pages)
| Dev Filing | Sampled Pages | PyMuPDF (`find_tables`) | PyMuPDF Time | `pdfplumber` (`lines` / `text`) | `pdfplumber` Time |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `AES_2022_10K` | [129, 131] | 2 | 5.32s | 2 | 1.50s |
| `BOEING_2018_10K` | [51] | 1 | 1.23s | 19 | 0.47s |
| `BOEING_2022_10K` | [7, 8, 9, 13, 54, 61, 112] | 2 | 5.64s | 7 | 2.70s |
| `COCACOLA_2017_10K` | [73, 75] | 2 | 2.59s | 36 | 1.24s |
| `COCACOLA_2021_10K` | [61] | 1 | 0.66s | 1 | 0.94s |

## Key Spike Findings & Decision
1. **Full-PDF `pdfplumber(vertical_strategy='text')` Hang Discovered:** Running character-level text-alignment table detection blindly across 300-page 10-Ks (`CVSHEALTH_2018_10K`) causes combinatorial hangs on dense prose pages.
2. **C1 Baseline:** Fast `pymupdf` (`get_text`) with 384-token FlashRank-tokenized windows.
3. **C4 Table Chunker Strategy:** Gate table parsing with a fast numeric-line density heuristic first, then run `pymupdf.find_tables()` / targeted `pdfplumber` only on candidate table pages.

## 2. Day-4 Hybrid Retrieval & Reranker Ablation (51 Dev Questions, 3-Run Budget)

| Mode | Dev Page Recall@5 | Dev Page MRR | p50 Retrieval+Rerank Latency | Verdict |
| :--- | :---: | :---: | :---: | :--- |
| `dense` (BGE + metadata/diversity) | 26/51 (51.0%) | 0.3157 | 63.2 ms | Good semantic recall, misses exact line items |
| `bm25` (`bm25s` + financial stemmer) | 23/51 (45.1%) | 0.2980 | 5.1 ms | Fast lexical match, misses paraphrased metrics |
| `hybrid_rrf` (Dense + BM25 + Statement RRF k=60) | **33/51 (64.7%)** | **0.4598** | **59.9 ms** | **Selected Production Default** (+27.4% over C2, +31.4% over C4) |
| `hybrid_rerank` (Pure FlashRank `ms-marco-MiniLM-L-12-v2`) | 23/51 (45.1%) | 0.3118 | 1616.4 ms | **Rejected:** MS-MARCO web-prose bias demoted pipe-delimited SEC tables |
| `hybrid_rerank` (Blended RRF + FlashRank) | 33/51 (64.7%) | 0.4549 | 1529.9 ms | **Gated off by default:** +1,470 ms CPU latency for -0.0049 MRR vs `hybrid_rrf` |
