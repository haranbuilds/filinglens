import hashlib
import json
import re
import time
from pathlib import Path

import fitz  # PyMuPDF
import httpx

SEC_HEADERS = {
    "User-Agent": "FilingLensResearch/2.0 (contact@filinglens-eval.org)",
    "Accept-Encoding": "gzip, deflate",
}

# 15 unseen S&P 500 companies (0 overlap with the 32 FinanceBench companies)
UNSEEN_COMPANIES = [
    ("0000320193", "AAPL", "Apple Inc."),
    ("0001652044", "GOOGL", "Alphabet Inc."),
    ("0001326801", "META", "Meta Platforms, Inc."),
    ("0001045810", "NVDA", "NVIDIA Corporation"),
    ("0001318605", "TSLA", "Tesla, Inc."),
    ("0001403161", "V", "Visa Inc."),
    ("0001141391", "MA", "Mastercard Incorporated"),
    ("0000354950", "HD", "The Home Depot, Inc."),
    ("0001744489", "DIS", "The Walt Disney Company"),
    ("0000858877", "CSCO", "Cisco Systems, Inc."),
    ("0001341439", "ORCL", "Oracle Corporation"),
    ("0000050863", "INTC", "Intel Corporation"),
    ("0000034088", "XOM", "Exxon Mobil Corporation"),
    ("0000093410", "CVX", "Chevron Corporation"),
    ("0000080424", "PG", "The Procter & Gamble Company"),
]

def promote_test_to_dev_v2() -> None:
    test_p = Path("evals/test_ids.json")
    dev_v2_p = Path("evals/dev_v2_ids.json")
    if test_p.exists() and not dev_v2_p.exists():
        data = json.loads(test_p.read_text("utf-8"))
        data["split_name"] = "dev_v2"
        data["promoted_from"] = "v1_held_out_test"
        dev_v2_p.write_text(json.dumps(data, indent=2), "utf-8")
        print(f"Promoted {len(data['question_ids'])} v1 test questions -> evals/dev_v2_ids.json")

def html_to_paginated_pdf(html_text: str, out_pdf: Path) -> int:
    # Strip heavy inline scripts/styles/hidden XBRL ix:header tags that bloat Story layout
    cleaned = re.sub(r"<script[^>]*>.*?</script>", "", html_text, flags=re.I | re.S)
    cleaned = re.sub(r"<style[^>]*>.*?</style>", "", cleaned, flags=re.I | re.S)
    cleaned = re.sub(r"<ix:header[^>]*>.*?</ix:header>", "", cleaned, flags=re.I | re.S)

    story = fitz.Story(html=cleaned)
    writer = fitz.DocumentWriter(str(out_pdf))
    mediabox = fitz.paper_rect("letter")
    where = mediabox + (36, 36, -36, -36)
    more = True
    pages = 0
    while more and pages < 260:
        dev = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(dev)
        writer.end_page()
        pages += 1
    writer.close()
    return pages

def main() -> None:
    promote_test_to_dev_v2()

    # Verify zero company overlap with existing FinanceBench corpus
    fb_docs = {
        json.loads(l)["doc_name"].split("_20")[0].upper()
        for l in Path("data/financebench_open_source.jsonl").read_text("utf-8").splitlines()
        if l.strip()
    }
    for _, ticker, name in UNSEEN_COMPANIES:
        assert ticker not in fb_docs, f"Overlap detected: {ticker}"

    out_dir = Path("data/sec_edgar_pdfs")
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = []

    with httpx.Client(headers=SEC_HEADERS, timeout=60.0, follow_redirects=True) as client:
        for cik, ticker, comp_name in UNSEEN_COMPANIES:
            sub_url = "https://" + "data.sec.gov" + "/submissions/CIK" + cik + ".json"
            r = client.get(sub_url)
            r.raise_for_status()
            time.sleep(0.25)
            recent = r.json()["filings"]["recent"]

            chosen = None
            for i, form in enumerate(recent["form"]):
                if form == "10-K":
                    acc = recent["accessionNumber"][i]
                    acc_nodash = acc.replace("-", "")
                    prim_doc = recent["primaryDocument"][i]
                    fdate = recent["filingDate"][i]
                    rep_date = recent["reportDate"][i]
                    fy = int(rep_date[:4]) if rep_date else int(fdate[:4]) - 1
                    chosen = (acc, acc_nodash, prim_doc, fdate, rep_date, fy)
                    break

            assert chosen is not None, f"No 10-K found for {ticker}"
            acc, acc_nodash, prim_doc, fdate, rep_date, fy = chosen
            doc_id = f"{ticker}_{fy}_10K"
            out_pdf = out_dir / f"{doc_id}.pdf"

            if not out_pdf.exists():
                doc_url = "https://" + "www.sec.gov" + "/Archives/edgar/data/" + str(int(cik)) + "/" + acc_nodash + "/" + prim_doc
                print(f"Downloading {doc_id} ({comp_name}) from SEC EDGAR...", flush=True)
                dr = client.get(doc_url)
                dr.raise_for_status()
                time.sleep(0.25)
                num_pages = html_to_paginated_pdf(dr.text, out_pdf)
            else:
                with fitz.open(out_pdf) as d:
                    num_pages = len(d)

            sha = hashlib.sha256(out_pdf.read_bytes()).hexdigest()
            manifest.append({
                "doc_id": doc_id,
                "cik": cik,
                "ticker": ticker,
                "company_name": comp_name,
                "fiscal_year": fy,
                "filing_date": fdate,
                "report_date": rep_date,
                "accession_number": acc,
                "pdf_path": str(out_pdf).replace("\\", "/"),
                "num_pages": num_pages,
                "pdf_sha256": sha,
            })
            print(f"  -> {doc_id}.pdf ready ({num_pages} pages, sha={sha[:12]})", flush=True)

    Path("data/sec_edgar_manifest.json").write_text(json.dumps(manifest, indent=2), "utf-8")
    print(f"\nSaved data/sec_edgar_manifest.json ({len(manifest)} unseen 10-K PDFs)!")

if __name__ == "__main__":
    main()
