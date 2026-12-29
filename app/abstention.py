"""Pre-LLM out-of-corpus/fiscal-period gates and post-verifier abstention enforcement."""

import re
from dataclasses import dataclass
from typing import Any, TypeAlias

from app.retriever import build_dynamic_company_map, doc_company_prefix
from app.security import RetrievedChunkRow

# (doc_id, company_name, fiscal_year, years_covered, doc_type)
DocMetaRow: TypeAlias = tuple[str, str, int, list[int], str]

CORP_SUFFIX_RE = re.compile(
    r"\b([A-Z][A-Za-z0-9&\.\-]+(?:\s+[A-Z][A-Za-z0-9&\.\-]+){0,3})\s+"
    r"(?:Inc\.?|Corp\.?|Corporation|Platforms|Holdings|Technologies|Motors|"
    r"PLC|Group|Systems|Pharmaceuticals|Semiconductor|Airlines|Bank|Energy)\b"
)

_YEAR_4_RE = re.compile(r"(?:fy\s*|q[1-4]\s*|\b)(20\d{2})(?:q[1-4]|\b)")
_YEAR_2_RE = re.compile(r"\bfy\s*[']?(2\d)\b")

KNOWN_OUTSIDE_TICKERS: tuple[str, ...] = (
    "meta platforms", "alphabet", "google", "apple", "tesla", "nvidia", "oracle",
    "salesforce", "cisco", "intel", "ibm", "chevron", "exxon", "exxonmobil",
    "mastercard", "visa", "disney", "walt disney", "starbucks", "mcdonald",
    "target corp", "home depot", "goldman sachs", "morgan stanley", "citigroup",
    "bank of america", "wells fargo", "berkshire hathaway", "unitedhealth",
    "eli lilly", "abbvie", "merck", "astrazeneca", "novartis", "moderna",
    "uber", "airbnb", "spotify", "snowflake", "palantir", "datadog",
)

GENERIC_NON_COMPANIES: frozenset[str] = frozenset({
    "united states", "sec", "gaap", "non-gaap", "consolidated", "securities",
    "national securities", "federal", "internal revenue", "new york",
})

ABSTAIN_PHRASES: tuple[str, ...] = (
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
    """Outcome of a pre-LLM abstention check."""

    abstain: bool
    reason: str
    message: str = ""


def is_abstained_text(text: str) -> bool:
    """Return True if an answer string expresses abstention / non-disclosure."""
    low = text.lower()
    return any(phrase in low for phrase in ABSTAIN_PHRASES)


def _normalize_query(question: str) -> str:
    """Normalize curly apostrophes and strip trailing possessive 's markers."""
    low = question.lower().replace("\u2019", "'")
    return re.sub(r"'s(?![a-z0-9])", "", low)


def _has_phrase(haystack_low: str, phrase_low: str) -> bool:
    """Match a lowercase phrase on non-alphanumeric boundaries."""
    pat = r"(?:^|[^a-z0-9])" + re.escape(phrase_low) + r"(?:$|[^a-z0-9])"
    return bool(re.search(pat, haystack_low))


def _extract_requested_years(norm_low: str) -> set[int]:
    """Extract 4-digit (2022, FY2022, Q22023) and 2-digit (FY22) fiscal years."""
    years4 = {int(y) for y in _YEAR_4_RE.findall(norm_low)}
    years2 = {2000 + int(y) for y in _YEAR_2_RE.findall(norm_low)}
    return years4 | years2


def _resolve_tenant_entities(
    norm_low: str,
    docs_meta: list[DocMetaRow],
) -> tuple[set[str], set[str]]:
    """Return (matched_doc_prefixes, active_tenant_aliases) scoped strictly to docs_meta."""
    tenant_prefixes = {doc_company_prefix(d[0]) for d in docs_meta}
    dyn_map = build_dynamic_company_map(docs_meta)

    matched: set[str] = set()
    tenant_aliases: set[str] = set()

    for prefix, aliases in dyn_map.items():
        if prefix not in tenant_prefixes:
            continue
        tenant_aliases.update(aliases)
        if any(_has_phrase(norm_low, al) for al in aliases):
            matched.add(prefix)

    return matched, tenant_aliases


def check_pre_llm_abstention(
    question: str,
    docs_meta: list[DocMetaRow],
    rows: list[RetrievedChunkRow],
    min_rrf_score: float = 0.010,
) -> GateDecision:
    """Short-circuit queries targeting missing companies, missing fiscal periods, or empty hits."""
    if not rows:
        return GateDecision(
            abstain=True,
            reason="empty_retrieval",
            message="Not disclosed in the provided SEC filing excerpts (no matching tenant filings).",
        )

    norm_low = _normalize_query(question)
    matched_prefixes, tenant_aliases = _resolve_tenant_entities(norm_low, docs_meta)

    if not matched_prefixes:
        for ext in KNOWN_OUTSIDE_TICKERS:
            if ext not in tenant_aliases and _has_phrase(norm_low, ext):
                return GateDecision(
                    abstain=True,
                    reason=f"out_of_corpus_entity:{ext}",
                    message=f"Not disclosed in the provided context ({ext.title()} is not in the available tenant filings).",
                )
        for m in CORP_SUFFIX_RE.finditer(question):
            cand = m.group(1).strip().lower()
            if cand not in GENERIC_NON_COMPANIES and cand not in tenant_aliases and len(cand) >= 3:
                return GateDecision(
                    abstain=True,
                    reason=f"out_of_corpus_entity:{cand}",
                    message=f"Not disclosed in the provided context ({m.group(0)} is not in the available tenant filings).",
                )

    if matched_prefixes:
        req_years = _extract_requested_years(norm_low)
        if req_years:
            covered: set[int] = set()
            for doc_id, _, fy, yrs_cov, _ in docs_meta:
                if doc_company_prefix(doc_id) in matched_prefixes:
                    covered.add(fy)
                    covered.update(yrs_cov or [])

            # +/-1 year buffer accommodates shifted retail fiscal calendars (e.g. Ulta FY2023 ended Jan 2023)
            buffered = set(covered)
            for yr in covered:
                buffered.update((yr - 1, yr + 1))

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
    verify_meta: dict[str, Any],
) -> tuple[str, bool]:
    """Force deterministic abstention whenever AST or quote-grounding verification fails."""
    if not verify_meta.get("verified", False):
        err = verify_meta.get("error") or "unverified"
        if is_abstained_text(final_answer):
            return final_answer, True
        return (
            f"The requested figure could not be verified ({err}) and is not disclosed in the provided context.",
            True,
        )

    if verify_meta.get("answer_type") == "abstain" or is_abstained_text(final_answer):
        return final_answer, True

    return final_answer, False
