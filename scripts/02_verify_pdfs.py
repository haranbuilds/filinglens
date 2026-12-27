import hashlib
import json
import re
from pathlib import Path
import fitz

DATA_DIR = Path("data")
PDF_DIR = DATA_DIR / "pdfs"
LOCK_FILE = DATA_DIR / "pdf_sha256_lock.json"

def lock_and_verify_hashes() -> None:
    pdfs = sorted(PDF_DIR.glob("*.pdf"))
    assert len(pdfs) == 84, f"Expected 84 cited PDFs, found {len(pdfs)}"
    hashes = {p.stem: hashlib.sha256(p.read_bytes()).hexdigest() for p in pdfs}

    if LOCK_FILE.exists():
        saved = json.loads(LOCK_FILE.read_text("utf-8"))
        assert saved == hashes, "PDF SHA-256 mismatch against lockfile!"
        print("All 84 PDFs matched pdf_sha256_lock.json.")
    else:
        LOCK_FILE.write_text(json.dumps(hashes, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"Locked SHA-256 checksums for {len(hashes)} PDFs -> {LOCK_FILE}")

def verify_dev_gold_pages() -> None:
    dev_ids = set(json.loads(Path("evals/dev_ids.json").read_text("utf-8"))["question_ids"])
    qs = [json.loads(l) for l in (DATA_DIR / "financebench_open_source.jsonl").read_text("utf-8").splitlines() if l]

    total, exact_hits, adj_hits = 0, 0, 0
    for q in qs:
        if q["financebench_id"] not in dev_ids:
            continue
        for ev in q.get("evidence", []):
            total += 1
            pg = int(ev["evidence_page_num"])
            ev_toks = {t for t in re.findall(r"[a-z0-9]+", ev["evidence_text"].lower()) if len(t) > 2}
            with fitz.open(PDF_DIR / f"{ev['doc_name']}.pdf") as doc:
                page_txt = doc[pg].get_text("text").lower() if 0 <= pg < len(doc) else ""
                page_toks = set(re.findall(r"[a-z0-9]+", page_txt))
                overlap = len(ev_toks & page_toks) / max(1, len(ev_toks))
                if overlap >= 0.65:
                    exact_hits += 1
                else:
                    found_adj = False
                    for d in (-1, 1):
                        if 0 <= pg + d < len(doc):
                            adj_toks = set(re.findall(r"[a-z0-9]+", doc[pg + d].get_text("text").lower()))
                            if len(ev_toks & adj_toks) / max(1, len(ev_toks)) >= 0.65:
                                found_adj = True
                    if found_adj:
                        adj_hits += 1
                    print(f"[WARN] {q['financebench_id']} ({ev['doc_name']} p.{pg}): overlap={overlap:.2f}, adj_page={found_adj}")

    print(f"Dev gold evidence check: {exact_hits}/{total} on stated 0-indexed page (+{adj_hits} on +/-1 page).")

if __name__ == "__main__":
    lock_and_verify_hashes()
    verify_dev_gold_pages()
