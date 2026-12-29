import re
from dataclasses import dataclass

from app.retriever import build_dynamic_company_map, doc_company_prefix

CORP_SUFFIX_RE = re.compile(
    r"\b([A-Z][A-Za-z0-9&\.\-]+(?:\s+[A-Z][A-Za-z0-9&\.\-]+){0,3})\s+"
    r"(?:Inc\.?|Corp\.?|Corporation|Platforms|Holdings|Technologies|Motors|PLC|Group|Systems|Pharmaceuticals|Semiconductor|Airlines|Bank|Energy)\b"
)

KNOWN_OUTSIDE_TICKERS = (
    "meta platforms", "alphabet", "google", "apple", "tesla", "nvidia", "oracle",
    "salesforce", "cisco", "intel", "ibm", "chevron", "exxon", "exxonmobil",
    "mastercard", "visa", "disney", "walt disney", "starbucks", "mcdonald",
    "target corp", "home depot", "goldman sachs", "morgan stanley", "citigroup",
    "bank of america", "wells fargo", "berkshire hathaway", "unitedhealth",
    "eli lilly", "abbvie", "merck", "astrazeneca", "novartis", "moderna",
    "uber", "airbnb", "spotify", "snowflake", "palantir", "datadog",
)

GENERIC_NON_COMPANIES = {
    "united states", "sec", "gaap", "non-gaap", "consolidated", "securities",
    "national securities", "federal", "internal revenue", "new york",
}

ABSTAIN_PHRASES = (
    "not disclosed",
    "not provided",
    "do not disclose",
    "does not disclose",
    "cannot be determined",
    "cannot be calculated",
    "insufficient information",
    "not mentioned",
    "no mention",
    "no information",
    "could not be verified",
    "abstain",
)

@dataclass(frozen=True)
class GateDecision:
    abstain: bool
    reason: str
    message: str = ""

def is_abstained_text(text: str) -> bool:
    low = text.lower()
    return any(p in low for p in ABSTAIN_PHRASES)

def _has_phrase(haystack_low: str, phrase_low: str) -> bool:
    pat = r"(?:^|[^a-z0-9])" + re.escape(phrase_low) + r"(?:$|[^a-z0-9])"
    return bool(re.search(pat, haystack_low))

def _matched_tenant_prefixes(
    question: str,
    docs_meta: list[tuple[str, str, int, list[int], str]],
) -> set[str]:
    low = question.lower()
    tenant_prefixes = {doc_company_prefix(d[0]) for d in docs_meta}
    matched: set[str] = set()

    for prefix, aliases in build_dynamic_company_map(docs_meta).items():
        if prefix not in tenant_prefixes:
            continue
        for al in aliases:
            if _has_phrase(low, al):
                matched.add(prefix)
                break

    for doc_id, company, _, _, _ in docs_meta:
        comp_clean = company.lower().strip()
        if len(comp_clean) >= 3 and _has_phrase(low, comp_clean):
            matched.add(doc_company_prefix(doc_id))
    return matched

def check_pre_llm_abstention(
    question: str,
    docs_meta: list[tuple[str, str, int, list[int], str]],
    rows: list[tuple[int, str, int, str, float]],
    min_rrf_score: float = 0.010,
) -> GateDecision:
    if not rows:
        return GateDecision(
            abstain=True,
            reason="empty_retrieval",
            message="Not disclosed in the provided SEC filing excerpts (no matching tenant filings).",
        )

    matched_prefixes = _matched_tenant_prefixes(question, docs_meta)
    low = question.lower()

    if not matched_prefixes:
        tenant_all_aliases = {a for als in build_dynamic_company_map(docs_meta).values() for a in als}
        for ext in KNOWN_OUTSIDE_TICKERS:
            if ext not in tenant_all_aliases and _has_phrase(low, ext):
                return GateDecision(
                    abstain=True,
                    reason=f"out_of_corpus_entity:{ext}",
                    message=f"Not disclosed in the provided context ({ext.title()} is not in the available tenant filings).",
                )
        for m in CORP_SUFFIX_RE.finditer(question):
            cand = m.group(1).strip().lower()
            if cand not in GENERIC_NON_COMPANIES and cand not in tenant_all_aliases and len(cand) >= 3:
                return GateDecision(
                    abstain=True,
                    reason=f"out_of_corpus_entity:{cand}",
                    message=f"Not disclosed in the provided context ({m.group(0)} is not in the available tenant filings).",
                )

    if matched_prefixes:
        req_years = {int(y) for y in re.findall(r"(?:fy\s*|\b)(20\d{2})\b", low)}
        if req_years:
            covered: set[int] = set()
            for doc_id, _, fy, yrs_cov, _ in docs_meta:
                if doc_company_prefix(doc_id) in matched_prefixes:
                    covered.add(fy)
                    covered.update(yrs_cov or [])
            buffered = set(covered)
            for y in covered:
                buffered.update((y - 1, y + 1))
            if covered and req_years.isdisjoint(buffered):
                return GateDecision(
                    abstain=True,
                    reason=f"out_of_corpus_period:{sorted(req_years)}",
                    message="Not disclosed in the provided context (requested fiscal year is outside available filings).",
                )

    top_score = float(rows[0][4])
    if top_score < min_rrf_score:
        return GateDecision(
            abstain=True,
            reason=f"low_retrieval_score:{top_score:.4f}",
            message="Not disclosed in the provided SEC filing excerpts (insufficient retrieval confidence).",
        )

    return GateDecision(abstain=False, reason="pass")

def enforce_post_verifier_gate(
    final_answer: str,
    verify_meta: dict,
) -> tuple[str, bool]:
    if not verify_meta.get("verified", False):
        err = verify_meta.get("error") or "unverified"
        if is_abstained_text(final_answer):
            return final_answer, True
        return f"The requested figure could not be verified ({err}) and is not disclosed in the provided context.", True

    if verify_meta.get("answer_type") == "abstain" or is_abstained_text(final_answer):
        return final_answer, True

    return final_answer, False
