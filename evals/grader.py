import re
from decimal import Decimal, InvalidOperation

SCALE_FACTORS: dict[str, Decimal] = {
    "thousand": Decimal("1e3"),
    "thousands": Decimal("1e3"),
    "million": Decimal("1e6"),
    "millions": Decimal("1e6"),
    "billion": Decimal("1e9"),
    "billions": Decimal("1e9"),
    "trillion": Decimal("1e12"),
}

ABSTAIN_PATTERNS = (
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
    "abstain",
)

MONTHS_RE = (
    r"(?:january|february|march|april|may|june|july|august|september|october|november|december)"
)

def is_abstention(text: str) -> bool:
    low = text.lower()
    return any(p in low for p in ABSTAIN_PATTERNS)

def compute_retrieval_metrics(
    retrieved_pages: list[tuple[str, int]],
    gold_pages: set[tuple[str, int]],
    k: int = 5,
) -> tuple[bool, float]:
    if not gold_pages:
        return False, 0.0
    top_k = retrieved_pages[:k]
    hit = any(pair in gold_pages for pair in top_k)
    rr = 0.0
    for rank, pair in enumerate(top_k, start=1):
        if pair in gold_pages:
            rr = 1.0 / rank
            break
    return hit, rr

def _strip_temporal_and_list_tokens(text: str) -> str:
    cleaned = re.sub(r"The answer here assumes.*$", "", text, flags=re.IGNORECASE | re.DOTALL)
    cleaned = re.sub(rf"\b{MONTHS_RE}\s+\d{{1,2}},?\s+\d{{4}}\b", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", " ", cleaned)
    cleaned = re.sub(r"\b(?:FY|Q)\s*['’]?\d{1,4}\b", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b(?:fiscal(?:\s+year)?|year|in|from|between|and|ended)\s+(?:19|20)\d{2}\b", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b(?:19|20)\d{2}\s*(?:Q[1-4]|10-K|10-Q|8-K)\b", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"(?:^|\s)\([1-9]\)(?=\s)", " ", cleaned)
    cleaned = re.sub(r"\b12\s+months\s+ended\b", " ", cleaned, flags=re.IGNORECASE)
    return cleaned

def extract_scaled_numbers(text: str, strip_dates: bool = False) -> list[tuple[Decimal, Decimal, bool]]:
    src = _strip_temporal_and_list_tokens(text) if strip_dates else text
    pattern = re.compile(
        r"(?P<minus>-)?\$?\s*(?P<neg_open>\()?\s*\$?\s*(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*(?P<pct>%)?\s*(?P<neg_close>\))?\s*(?P<scale>thousand|thousands|million|millions|billion|billions|trillion)?",
        re.IGNORECASE,
    )
    results: list[tuple[Decimal, Decimal, bool]] = []
    for m in pattern.finditer(src):
        raw_num = m.group("num").replace(",", "")
        try:
            val = Decimal(raw_num)
        except InvalidOperation:
            continue

        if strip_dates and not m.group("pct") and not m.group("scale") and "$" not in m.group(0):
            if Decimal("1990") <= val <= Decimal("2035") and "." not in raw_num:
                continue

        if m.group("minus") or (m.group("neg_open") and m.group("neg_close")):
            val = -abs(val)

        if "." in raw_num:
            dec_places = len(raw_num.split(".")[1])
            half_ulp = Decimal("0.5") * (Decimal(10) ** (-dec_places))
        else:
            half_ulp = Decimal("0.5")

        scale_word = (m.group("scale") or "").lower()
        mult = SCALE_FACTORS.get(scale_word, Decimal(1))
        is_pct = bool(m.group("pct"))
        results.append((val * mult, half_ulp * mult, is_pct))
    return results

def grade_numeric_answer(pred_text: str, gold_text: str, question_text: str = "") -> bool | None:
    gold_nums = extract_scaled_numbers(gold_text, strip_dates=True)
    if not gold_nums:
        return None

    g_val, g_half_ulp, g_pct = gold_nums[0]
    if g_val != Decimal(0) and is_abstention(pred_text):
        return False

    pred_nums = extract_scaled_numbers(pred_text, strip_dates=True)
    if not pred_nums:
        return False

    tol = max(abs(g_val) * Decimal("0.01"), g_half_ulp)

    gold_scale_words = {w for w in SCALE_FACTORS if w in gold_text.lower()}
    q_scale_words = {w for w in SCALE_FACTORS if w in question_text.lower()}
    pred_scale_words = {w for w in SCALE_FACTORS if w in pred_text.lower()}

    q_implied_mults = {SCALE_FACTORS[w] for w in q_scale_words} if not gold_scale_words else set()
    same_unit_implied = bool(gold_scale_words & pred_scale_words)

    for p_val, _, p_pct in pred_nums:
        if g_pct != p_pct and abs(g_val) > Decimal("1"):
            continue
        if abs(p_val - g_val) <= tol:
            return True
        for q_mult in q_implied_mults:
            if abs(p_val - (g_val * q_mult)) <= (tol * q_mult):
                return True
        if same_unit_implied:
            for mult in SCALE_FACTORS.values():
                if abs((p_val * mult) - g_val) <= tol:
                    return True
    return False
