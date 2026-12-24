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
