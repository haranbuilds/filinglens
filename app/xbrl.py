"""SEC EDGAR XBRL CompanyFacts client, disk cache, and question-filtered GAAP formatter."""

from datetime import date
import json
import re
from pathlib import Path
from typing import Any, TypedDict

import httpx

SEC_WWW_HOST = "https://" + "www.sec.gov"
SEC_DATA_HOST = "https://" + "data.sec.gov"

SEC_HEADERS: dict[str, str] = {
    "User-Agent": "FilingLensResearch/2.0 (contact@filinglens-eval.org)",
    "Accept-Encoding": "gzip, deflate",
}

CACHE_DIR = Path(".xbrl_cache")
MANIFEST_PATH = Path("data/sec_edgar_manifest.json")
MAX_FACTS_PER_TAG = 8
MAX_PROMPT_TAGS = 8
MIN_ANNUAL_FLOW_DAYS = 330

_ALNUM_UPPER_RE = re.compile(r"[^A-Z0-9]")

NON_XBRL_EVENT_TERMS: tuple[str, ...] = (
    "exchange offer", "spin off", "spinoff", "board member", "nominee", "ceo", "registered to trade",
)

KEY_GAAP_TAGS: dict[str, str] = {
    "Revenues": "Total Revenue / Net Sales",
    "RevenueFromContractWithCustomerExcludingAssessedTax": "Revenue from Contracts with Customers",
    "SalesRevenueNet": "Net Sales",
    "CostOfRevenue": "Cost of Revenue",
    "CostOfGoodsAndServicesSold": "Cost of Goods and Services Sold",
    "GrossProfit": "Gross Profit",
    "ResearchAndDevelopmentExpense": "Research and Development Expense",
    "SellingGeneralAndAdministrativeExpense": "SG&A Expense",
    "OperatingIncomeLoss": "Operating Income (Loss)",
    "NetIncomeLoss": "Net Income Attributable to Parent",
    "EarningsPerShareDiluted": "Diluted EPS",
    "CashAndCashEquivalentsAtCarryingValue": "Cash and Cash Equivalents",
    "AccountsReceivableNetCurrent": "Accounts Receivable, Net",
    "InventoryNet": "Inventories, Net",
    "AssetsCurrent": "Total Current Assets",
    "PropertyPlantAndEquipmentNet": "Property, Plant and Equipment, Net",
    "Assets": "Total Assets",
    "AccountsPayableCurrent": "Accounts Payable",
    "LiabilitiesCurrent": "Total Current Liabilities",
    "LongTermDebtNoncurrent": "Long-Term Debt",
    "Liabilities": "Total Liabilities",
    "StockholdersEquity": "Total Stockholders Equity",
    "NetCashProvidedByUsedInOperatingActivities": "Operating Cash Flow",
    "PaymentsToAcquirePropertyPlantAndEquipment": "Capital Expenditures (CapEx)",
    "PaymentsOfDividendsCommonStock": "Common Dividends Paid",
    "PaymentsForRepurchaseOfCommonStock": "Common Stock Repurchases",
}

TAG_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Total Revenue / Net Sales": ("revenue", "sales", "topline", "turnover", "growth"),
    "Revenue from Contracts with Customers": ("revenue", "sales", "topline", "turnover", "growth"),
    "Net Sales": ("revenue", "sales", "topline", "turnover", "growth"),
    "Cost of Revenue": ("cost of", "cogs", "gross margin", "gross profit", "dio", "dpo", "ccc"),
    "Cost of Goods and Services Sold": ("cost of", "cogs", "gross margin", "gross profit", "dio", "dpo", "ccc"),
    "Gross Profit": ("gross profit", "gross margin"),
    "Research and Development Expense": ("r&d", "research and development"),
    "SG&A Expense": ("sg&a", "sga", "selling", "general and administrative", "wages"),
    "Operating Income (Loss)": ("operating income", "operating margin", "ebit", "interest coverage"),
    "Net Income Attributable to Parent": ("net income", "net earnings", "roa", "return on assets", "retention", "payout", "profit"),
    "Diluted EPS": ("eps", "earnings per share"),
    "Cash and Cash Equivalents": ("cash", "liquidity", "quick ratio"),
    "Accounts Receivable, Net": ("receivable", "dso", "ccc", "quick ratio", "liquidity"),
    "Inventories, Net": ("inventor", "dio", "ccc", "quick ratio", "liquidity"),
    "Total Current Assets": ("current asset", "working capital", "current ratio", "liquidity"),
    "Property, Plant and Equipment, Net": ("pp&e", "ppne", "property", "fixed asset", "turnover", "capital intensive"),
    "Total Assets": ("total asset", "roa", "return on assets", "turnover", "capital intensive"),
    "Accounts Payable": ("payable", "dpo", "ccc"),
    "Total Current Liabilities": ("current liabilit", "working capital", "current ratio", "quick ratio", "liquidity"),
    "Long-Term Debt": ("debt", "leverage"),
    "Total Liabilities": ("liabilit", "debt"),
    "Total Stockholders Equity": ("equity", "roe", "return on equity"),
    "Operating Cash Flow": ("operating cash", "cash flow", "cashflow", "fcf", "free cash flow"),
    "Capital Expenditures (CapEx)": ("capex", "capital expenditure", "fcf", "free cash flow"),
    "Common Dividends Paid": ("dividend", "payout", "retention"),
    "Common Stock Repurchases": ("repurchase", "buyback"),
}

class XbrlFactEntry(TypedDict):
    fy: int
    fp: str
    form: str
    end: str
    val: float
    unit: str

_TICKER_TO_CIK: dict[str, str] | None = None

def _atomic_write_text(target: Path, content: str) -> None:
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(target)

def _is_full_year_or_instant(item: dict[str, Any], form: str) -> bool:
    start_s, end_s = item.get("start"), item.get("end")
    if form != "10-K" or not start_s or not end_s:
        return True
    try:
        return (date.fromisoformat(end_s) - date.fromisoformat(start_s)).days >= MIN_ANNUAL_FLOW_DAYS
    except ValueError:
        return True


def _load_ticker_index() -> dict[str, str]:
    global _TICKER_TO_CIK
    if _TICKER_TO_CIK is not None:
        return _TICKER_TO_CIK
    CACHE_DIR.mkdir(exist_ok=True)
    tickers_cache = CACHE_DIR / "company_tickers.json"
    if not tickers_cache.exists():
        try:
            resp = httpx.get(f"{SEC_WWW_HOST}/files/company_tickers.json", headers=SEC_HEADERS, timeout=2.5)
            if resp.status_code == 200:
                _atomic_write_text(tickers_cache, resp.text)
        except httpx.HTTPError:
            pass
    mapping: dict[str, str] = {}
    if tickers_cache.exists():
        for item in json.loads(tickers_cache.read_text("utf-8")).values():
            ticker = str(item.get("ticker", "")).upper().strip()
            cik10 = str(item.get("cik_str", "")).zfill(10)
            title_norm = _ALNUM_UPPER_RE.sub("", str(item.get("title", "")).upper())
            if ticker:
                mapping[ticker] = cik10
            if title_norm:
                mapping[title_norm] = cik10
    _TICKER_TO_CIK = mapping
    return mapping


def get_cik_for_company(prefix: str, company_name: str = "") -> str | None:
    if MANIFEST_PATH.exists():
        for row in json.loads(MANIFEST_PATH.read_text("utf-8")):
            if str(row.get("ticker", "")).upper() == prefix.upper():
                return str(row["cik"]).zfill(10)
    mapping = _load_ticker_index()
    clean_pref = _ALNUM_UPPER_RE.sub("", prefix.upper())
    if clean_pref in mapping:
        return mapping[clean_pref]
    if company_name:
        clean_co = _ALNUM_UPPER_RE.sub("", company_name.upper())
        if len(clean_co) >= 4:
            if clean_co in mapping:
                return mapping[clean_co]
            for key, cik10 in mapping.items():
                if len(key) >= 4 and (clean_co in key or key in clean_co):
                    return cik10
    return None


def fetch_xbrl_facts_for_cik(cik: str) -> dict[str, list[XbrlFactEntry]]:
    CACHE_DIR.mkdir(exist_ok=True)
    cik10 = str(cik).zfill(10)
    compact_p = CACHE_DIR / f"CIK{cik10}_compact.json"
    if compact_p.exists():
        return json.loads(compact_p.read_text("utf-8"))
    try:
        resp = httpx.get(f"{SEC_DATA_HOST}/api/xbrl/companyfacts/CIK{cik10}.json", headers=SEC_HEADERS, timeout=2.5)
        if resp.status_code != 200:
            return {}
        data = resp.json()
    except (httpx.HTTPError, ValueError):
        return {}

    us_gaap = data.get("facts", {}).get("us-gaap", {})
    compact: dict[str, list[XbrlFactEntry]] = {}
    for tag, label in KEY_GAAP_TAGS.items():
        units = us_gaap.get(tag, {}).get("units", {})
        unit_key = "USD" if "USD" in units else ("USD/shares" if "USD/shares" in units else next(iter(units), None))
        if not unit_key:
            continue
        latest_by_period: dict[tuple[str, int, str, str], tuple[str, XbrlFactEntry]] = {}
        for item in units[unit_key]:
            form = item.get("form", "")
            if form not in ("10-K", "10-Q"):
                continue
            fy, val = item.get("fy"), item.get("val")
            end, fp, filed = str(item.get("end", "")), str(item.get("fp", "")), str(item.get("filed", ""))
            if fy is None or val is None or not _is_full_year_or_instant(item, form):
                continue
            key = (form, int(fy), fp, end)
            entry: XbrlFactEntry = {"fy": int(fy), "fp": fp, "form": form, "end": end, "val": float(val), "unit": unit_key}
            prev = latest_by_period.get(key)
            if prev is None or filed >= prev[0]:
                latest_by_period[key] = (filed, entry)
        if latest_by_period:
            entries = sorted([p[1] for p in latest_by_period.values()], key=lambda x: (x["end"], x["fy"]), reverse=True)
            compact[label] = entries[:MAX_FACTS_PER_TAG]

    _atomic_write_text(compact_p, json.dumps(compact, indent=2))
    return compact


def format_xbrl_reference(prefix: str, company_name: str, target_years: list[int], question: str = "") -> str:
    q_low = question.lower()
    if any(term in q_low for term in NON_XBRL_EVENT_TERMS):
        return ""
    cik = get_cik_for_company(prefix, company_name)
    if not cik:
        return ""
    facts = fetch_xbrl_facts_for_cik(cik)
    if not facts:
        return ""
    yr_set = set(target_years) if target_years else set()
    lines: list[str] = []
    for label, rows in facts.items():
        kws = TAG_KEYWORDS.get(label, ())
        if q_low and kws and not any(k in q_low for k in kws):
            continue
        annual_rows = [r for r in rows if r["form"] == "10-K"]
        matched = [r for r in annual_rows if not yr_set or r["fy"] in yr_set or (r["fy"] - 1) in yr_set] or annual_rows[:3]
        if matched:
            parts = []
            for m in matched[:3]:
                v = m["val"]
                v_str = f"{v / 1e6:,.2f}M (raw={v:,.0f})" if abs(v) >= 1e5 and m["unit"] == "USD" else f"{v:,.4g}"
                parts.append(f"FY{m['fy']} [end={m['end']}]: {v_str} {m['unit']}")
            lines.append(f"- {label}: " + " | ".join(parts))
    if not lines:
        return ""
    return "<sec_xbrl_gaap_reference>\n" + "\n".join(lines[:MAX_PROMPT_TAGS]) + "\n</sec_xbrl_gaap_reference>"
