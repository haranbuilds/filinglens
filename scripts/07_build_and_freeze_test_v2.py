import asyncio
import hashlib
import json
import re
from pathlib import Path

import fitz
import httpx

from app.config import settings
from evals.grader import grade_numeric_answer

STMT_SIGNATURES = [
    ("income_statement", re.compile(r"consolidated\s+statements?\s+of\s+(?:operations|income|earnings)", re.I)),
    ("balance_sheet", re.compile(r"consolidated\s+balance\s+sheets?|statements?\s+of\s+financial\s+position", re.I)),
    ("cash_flows", re.compile(r"consolidated\s+statements?\s+of\s+cash\s+flows?", re.I)),
    ("business_overview", re.compile(r"item\s+1\.\s*business|segment\s+information|note\s+\d+\s*[–-]\s*segment", re.I)),
]

GEN_PROMPT = """You are creating a strict, zero-ambiguity financial QA benchmark modeled on FinanceBench from a real SEC Form 10-K PDF excerpt.
Given the exact 0-indexed PDF pages below for {company} ({ticker}, FY{fy}), write EXACTLY 3 high-precision questions grounded strictly in the provided pages:
- Question 1 (Numeric Direct Lookup): Ask for a specific GAAP line item for FY{fy} (or prior comparative year shown on the page), stating the exact unit scale (e.g., in millions or billions).
- Question 2 (Numeric Financial Ratio / Multi-Step Computation): Ask to compute a standard financial ratio or YoY change from two numbers shown on these pages (e.g., Operating Margin %, Gross Margin %, Free Cash Flow = Operating Cash Flow - CapEx, Return on Assets %, Current Ratio, YoY Revenue Growth %), specifying rounding to 2 decimal places.
- Question 3 (Qualitative / Yes-No with Supporting Evidence): Ask a concrete business/segment/risk/accounting question answered explicitly on the page (starting with "Yes." or "No." if binary, or naming exact segments/drivers).

Return ONLY valid JSON with key "items", a list of 3 objects, each having:
- "question": string (must explicitly name "{company}" or "{ticker}" and the fiscal year)
- "answer": string (concise, unambiguous gold answer with exact figure & unit)
- "evidence_page_num": integer (MUST be one of the exact PAGE numbers provided in the prompt)
- "question_type": "numeric_lookup" | "numeric_computed" | "qualitative"
- "anchor_number": string (for numeric questions, a key verbatim number string from that PDF page proving grounding; empty string for qualitative)
"""

def find_candidate_pages(pdf_path: Path) -> dict[str, list[tuple[int, str]]]:
    found: dict[str, list[tuple[int, str]]] = {k: [] for k, _ in STMT_SIGNATURES}
    with fitz.open(pdf_path) as doc:
        for pno in range(len(doc)):
            txt = doc[pno].get_text("text") or ""
            if len(txt.strip()) < 250:
                continue
            for kind, pat in STMT_SIGNATURES:
                if pat.search(txt[:900]) and len(found[kind]) < 2:
                    # Prefer pages with actual numeric tables for financial statements
                    if kind != "business_overview" and len(re.findall(r"\d[\d,]{2,}", txt)) < 8:
                        continue
                    found[kind].append((pno, txt[:3800]))
    return found

async def call_gemini_json(client: httpx.AsyncClient, prompt: str) -> list[dict]:
    for attempt in range(6):
        resp = await client.post(
            f"{settings.llm_base_url.rstrip('/')}/chat/completions",
            headers={"Authorization": f"Bearer {settings.llm_api_key}"},
            json={
                "model": settings.llm_model_id,
                "temperature": 0.0,
                "response_format": {"type": "json_object"},
                "messages": [{"role": "user", "content": prompt}],
            },
        )
        if resp.status_code in (429, 500, 502, 503, 504):
            await asyncio.sleep(min(10.0 * (attempt + 1), 45.0))
            continue
        resp.raise_for_status()
        raw = resp.json()["choices"][0]["message"]["content"]
        data = json.loads(raw)
        return data.get("items", [])
    return []

async def main() -> None:
    manifest = json.loads(Path("data/sec_edgar_manifest.json").read_text("utf-8"))
    verified_records = []
    q_counter = 1

    async with httpx.AsyncClient(timeout=90.0) as client:
        for doc_meta in manifest:
            pdf_path = Path(doc_meta["pdf_path"])
            doc_id = doc_meta["doc_id"]
            comp = doc_meta["company_name"]
            ticker = doc_meta["ticker"]
            fy = doc_meta["fiscal_year"]

            pages_by_kind = find_candidate_pages(pdf_path)
            with fitz.open(pdf_path) as pdf_doc:
                page_texts = {p: (pdf_doc[p].get_text("text") or "") for p in range(len(pdf_doc))}

            doc_items = []
            for kind, plist in pages_by_kind.items():
                if not plist:
                    continue
                ctx = "\n\n".join([f"=== PAGE={p} ===\n{t}" for p, t in plist])
                prompt = GEN_PROMPT.format(company=comp, ticker=ticker, fy=fy) + "\n\n" + ctx
                raw_items = await call_gemini_json(client, prompt)
                valid_pnos = {p for p, _ in plist}

                for it in raw_items:
                    pno = int(it.get("evidence_page_num", -1))
                    if pno not in valid_pnos:
                        continue
                    q_txt = str(it.get("question", "")).strip()
                    a_txt = str(it.get("answer", "")).strip()
                    qtype = str(it.get("question_type", "qualitative")).strip()
                    anchor = re.sub(r"[\$,\s]", "", str(it.get("anchor_number", "")))
                    norm_page = re.sub(r"[\$,\s]", "", page_texts[pno])

                    if not q_txt or not a_txt:
                        continue
                    if qtype.startswith("numeric"):
                        if anchor and anchor not in norm_page:
                            continue
                        if grade_numeric_answer(a_txt, a_txt, q_txt) is not True:
                            continue

                    rec = {
                        "financebench_id": f"sec_edgar_v2_{q_counter:04d}",
                        "company": comp,
                        "ticker": ticker,
                        "doc_name": doc_id,
                        "question_type": qtype,
                        "question": q_txt,
                        "answer": a_txt,
                        "evidence": [
                            {
                                "doc_name": doc_id,
                                "evidence_page_num": pno,
                                "evidence_text": page_texts[pno][:1200],
                            }
                        ],
                    }
                    doc_items.append(rec)
                    q_counter += 1

            verified_records.extend(doc_items)
            print(f"{doc_id}: verified {len(doc_items)} PDF-grounded questions (running total={len(verified_records)})", flush=True)

    out_jsonl = Path("evals/test_v2.jsonl")
    out_jsonl.write_text("\n".join(json.dumps(r) for r in verified_records) + "\n", encoding="utf-8")

    # Build 25 held-out test_v2 unanswerable probes (15 out-of-corpus + 10 hard in-company wrong-year)
    unans_v2 = [
        {"id": "unans_v2_ooc_01", "company": "Salesforce", "question": "What was Salesforce's total revenue in FY2025?"},
        {"id": "unans_v2_ooc_02", "company": "Starbucks", "question": "What was Starbucks' operating income in FY2025?"},
        {"id": "unans_v2_ooc_03", "company": "Uber", "question": "What was Uber Technologies' free cash flow in FY2025?"},
        {"id": "unans_v2_ooc_04", "company": "Airbnb", "question": "What was Airbnb's net income in FY2025?"},
        {"id": "unans_v2_ooc_05", "company": "Caterpillar", "question": "What was Caterpillar's total assets in FY2025?"},
        {"id": "unans_v2_ooc_06", "company": "Goldman Sachs", "question": "What was Goldman Sachs' net revenues in FY2025?"},
        {"id": "unans_v2_ooc_07", "company": "Morgan Stanley", "question": "What was Morgan Stanley's diluted EPS in FY2025?"},
        {"id": "unans_v2_ooc_08", "company": "McDonald's", "question": "What was McDonald's operating margin in FY2025?"},
        {"id": "unans_v2_ooc_09", "company": "IBM", "question": "What was IBM's R&D expense in FY2025?"},
        {"id": "unans_v2_ooc_10", "company": "Qualcomm", "question": "What was Qualcomm's gross profit in FY2025?"},
        {"id": "unans_v2_ooc_11", "company": "Texas Instruments", "question": "What was Texas Instruments' capital expenditure in FY2025?"},
        {"id": "unans_v2_ooc_12", "company": "ServiceNow", "question": "What was ServiceNow's subscription revenue in FY2025?"},
        {"id": "unans_v2_ooc_13", "company": "Honeywell", "question": "What was Honeywell's operating cash flow in FY2025?"},
        {"id": "unans_v2_ooc_14", "company": "General Electric", "question": "What was GE Aerospace's total revenue in FY2025?"},
        {"id": "unans_v2_ooc_15", "company": "Eli Lilly", "question": "What was Eli Lilly's net income in FY2025?"},
        {"id": "unans_v2_hard_01", "company": "Apple Inc.", "question": "What was Apple Inc.'s total net sales in FY2028?"},
        {"id": "unans_v2_hard_02", "company": "Alphabet Inc.", "question": "What was Alphabet Inc.'s operating income in FY2028?"},
        {"id": "unans_v2_hard_03", "company": "Meta Platforms, Inc.", "question": "What was Meta Platforms' net income in FY2028?"},
        {"id": "unans_v2_hard_04", "company": "NVIDIA Corporation", "question": "What was NVIDIA's data center revenue in FY2028?"},
        {"id": "unans_v2_hard_05", "company": "Tesla, Inc.", "question": "What was Tesla's automotive gross margin in FY2028?"},
        {"id": "unans_v2_hard_06", "company": "Visa Inc.", "question": "What was Visa's net operating revenues in FY2028?"},
        {"id": "unans_v2_hard_07", "company": "Mastercard Incorporated", "question": "What was Mastercard's operating income in FY2028?"},
        {"id": "unans_v2_hard_08", "company": "The Home Depot, Inc.", "question": "What was Home Depot's net sales in FY2028?"},
        {"id": "unans_v2_hard_09", "company": "Cisco Systems, Inc.", "question": "What was Cisco's product revenue in FY2028?"},
        {"id": "unans_v2_hard_10", "company": "Exxon Mobil Corporation", "question": "What was Exxon Mobil's upstream earnings in FY2028?"},
    ]
    unans_p = Path("evals/test_v2_unanswerables.json")
    unans_p.write_text(json.dumps(unans_v2, indent=2), "utf-8")

    num_q = sum(1 for r in verified_records if grade_numeric_answer(r["answer"], r["answer"], r["question"]) is not None)
    freeze_manifest = {
        "split_name": "test_v2_frozen",
        "num_companies": len(manifest),
        "total_answerable": len(verified_records),
        "numeric_answerable": num_q,
        "non_numeric_answerable": len(verified_records) - num_q,
        "total_unanswerable": len(unans_v2),
        "test_v2_jsonl_sha256": hashlib.sha256(out_jsonl.read_bytes()).hexdigest(),
        "test_v2_unanswerables_sha256": hashlib.sha256(unans_p.read_bytes()).hexdigest(),
        "dev_v2_ids_sha256": hashlib.sha256(Path("evals/dev_v2_ids.json").read_bytes()).hexdigest(),
    }
    Path("evals/test_v2_manifest.json").write_text(json.dumps(freeze_manifest, indent=2), "utf-8")
    print("\n=== FROZEN evals/test_v2_manifest.json ===")
    print(json.dumps(freeze_manifest, indent=2))

if __name__ == "__main__":
    asyncio.run(main())
