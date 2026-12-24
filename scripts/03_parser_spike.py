import json
import time
from collections import defaultdict
from pathlib import Path
import pymupdf
import pdfplumber

def run_spike() -> None:
    dev_ids = set(json.loads(Path("evals/dev_ids.json").read_text("utf-8"))["question_ids"])
    qs = [json.loads(l) for l in Path("data/financebench_open_source.jsonl").read_text("utf-8").splitlines() if l]

    # Collect target pages per dev filing (so we test real financial statement pages, not 300 pages of legal prose!)
    doc_pages: dict[str, set[int]] = defaultdict(set)
    for q in qs:
        if q["financebench_id"] in dev_ids:
            for ev in q.get("evidence", []):
                doc_pages[ev["doc_name"]].add(int(ev["evidence_page_num"]))

    sample_docs = sorted(doc_pages.keys())[:5]

    lines = [
        "# Architecture & Day-1 Spike Decisions",
        "",
        "## 1. Table Parser Spike (5 Dev Filings — Financial Evidence Pages)",
        "| Dev Filing | Sampled Pages | PyMuPDF (`find_tables`) | PyMuPDF Time | `pdfplumber` (`lines` / `text`) | `pdfplumber` Time |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    print("\n".join(lines), flush=True)

    for doc_name in sample_docs:
        pdf_path = Path("data/pdfs") / f"{doc_name}.pdf"
        pages = sorted(doc_pages[doc_name])

        t0 = time.perf_counter()
        fitz_cnt = 0
        with pymupdf.open(pdf_path) as doc:
            for p in pages:
                fitz_cnt += len(doc[p].find_tables().tables)
        t_fitz = time.perf_counter() - t0

        t1 = time.perf_counter()
        plumb_lines_cnt = 0
        with pdfplumber.open(pdf_path) as pdf:
            for p in pages:
                t_found = pdf.pages[p].find_tables()
                if not t_found:
                    # Fallback to text alignment ONLY on single candidate pages, never blind 300-page scans
                    t_found = pdf.pages[p].find_tables(
                        table_settings={"vertical_strategy": "text", "horizontal_strategy": "text", "min_words_vertical": 4}
                    )
                plumb_lines_cnt += len(t_found)
        t_plumb = time.perf_counter() - t1

        row = f"| `{doc_name}` | {pages} | {fitz_cnt} | {t_fitz:.2f}s | {plumb_lines_cnt} | {t_plumb:.2f}s |"
        print(row, flush=True)
        lines.append(row)

    lines.extend([
        "",
        "## Key Spike Findings & Decision",
        "1. **Full-PDF `pdfplumber(vertical_strategy='text')` Hang Discovered:** Running character-level text-alignment table detection blindly across 300-page 10-Ks (`CVSHEALTH_2018_10K`) causes combinatorial hangs on dense prose pages.",
        "2. **C1 Baseline:** Fast `pymupdf` (`get_text`) with 384-token FlashRank-tokenized windows.",
        "3. **C4 Table Chunker Strategy:** Gate table parsing with a fast numeric-line density heuristic first, then run `pymupdf.find_tables()` / targeted `pdfplumber` only on candidate table pages.",
    ])
    Path("DECISIONS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\nSaved DECISIONS.md successfully!", flush=True)

if __name__ == "__main__":
    run_spike()
