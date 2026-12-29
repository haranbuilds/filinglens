import json
import re
from pathlib import Path
import httpx

SEC_HEADERS = {
    "User-Agent": "FilingLensResearch/2.0 (contact@filinglens-eval.org)",
    "Accept-Encoding": "gzip, deflate",
}

CACHE_DIR = Path(".xbrl_cache")

# Core US-GAAP XBRL tags mapped to readable financial line items
KEY_GAAP_TAGS = {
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

_TICKER_TO_CIK: dict[str, str] | None = None

def get_cik_for_company(prefix: str, company_name: str = "") -> str | None:
    global _TICKER_TO_CIK
    CACHE_DIR.mkdir(exist_ok=True)
    # Check local manifest first
    man_p = Path("data/sec_edgar_manifest.json")
    if man_p.exists():
        for row in json.loads(man_p.read_text("utf-8")):
            if row["ticker"].upper() == prefix.upper():
                return str(row["cik"]).zfill(10)

    tickers_cache = CACHE_DIR / "company_tickers.json"
    if _TICKER_TO_CIK is None:
        if not tickers_cache.exists():
            try:
                url = "https://" + "www.sec.gov" + "/files/company_tickers.json"
                r = httpx.get(url, headers=SEC_HEADERS, timeout=20.0)
                if r.status_code == 200:
                    tickers_cache.write_text(r.text, "utf-8")
            except Exception:
                pass
        _TICKER_TO_CIK = {}
        if tickers_cache.exists():
            raw = json.loads(tickers_cache.read_text("utf-8"))
            for item in raw.values():
                t = str(item.get("ticker", "")).upper().strip()
                c = str(item.get("cik_str", "")).zfill(10)
                title = str(item.get("title", "")).upper().strip()
                if t:
                    _TICKER_TO_CIK[t] = c
                if title:
                    _TICKER_TO_CIK[re.sub(r"[^A-Z0-9]", "", title)] = c

    clean_pref = re.sub(r"[^A-Z0-9]", "", prefix.upper())
    if clean_pref in _TICKER_TO_CIK:
        return _TICKER_TO_CIK[clean_pref]
    if company_name:
        clean_co = re.sub(r"[^A-Z0-9]", "", company_name.upper())
        for k, v in _TICKER_TO_CIK.items():
            if len(clean_co) >= 4 and (clean_co in k or k in clean_co):
                return v
    return None

def fetch_xbrl_facts_for_cik(cik: str) -> dict[str, list[dict]]:
    """Returns compact {label: [{fy, form, end, val, unit}]} cached locally on disk."""
    CACHE_DIR.mkdir(exist_ok=True)
    cik10 = str(cik).zfill(10)
    compact_p = CACHE_DIR / f"CIK{cik10}_compact.json"
    if compact_p.exists():
        return json.loads(compact_p.read_text("utf-8"))

    url = "https://" + "data.sec.gov" + f"/api/xbrl/companyfacts/CIK{cik10}.json"
    try:
        r = httpx.get(url, headers=SEC_HEADERS, timeout=30.0)
        if r.status_code != 200:
            return {}
        data = r.json()
    except Exception:
        return {}

    us_gaap = data.get("facts", {}).get("us-gaap", {})
    compact: dict[str, list[dict]] = {}
    for tag, label in KEY_GAAP_TAGS.items():
        tag_obj = us_gaap.get(tag)
        if not tag_obj:
            continue
        units = tag_obj.get("units", {})
        unit_key = "USD" if "USD" in units else ("USD/shares" if "USD/shares" in units else next(iter(units), None))
        if not unit_key:
            continue
        entries = []
        seen_keys = set()
        for item in units[unit_key]:
            form = item.get("form", "")
            if form not in ("10-K", "10-Q"):
                continue
            fy = item.get("fy")
            end = item.get("end", "")
            val = item.get("val")
            fp = item.get("fp", "")
            if fy is None or val is None:
                continue
            dedup = (form, fy, fp, end)
            if dedup in seen_keys:
                continue
            seen_keys.add(dedup)
            entries.append({"fy": int(fy), "fp": fp, "form": form, "end": end, "val": float(val), "unit": unit_key})
        if entries:
            entries.sort(key=lambda x: (x["end"], x["fy"]), reverse=True)
            compact[label] = entries[:8]

    compact_p.write_text(json.dumps(compact, indent=2), "utf-8")
    return compact

TAG_KEYWORDS = {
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

def format_xbrl_reference(prefix: str, company_name: str, target_years: list[int], question: str = "") -> str:
    q_low = question.lower()
    # Skip 10-K XBRL injection for 8-K corporate action / governance questions
    if any(w in q_low for w in ("exchange offer", "spin off", "spinoff", "board member", "nominee", "ceo", "registered to trade")):
        return ""
    cik = get_cik_for_company(prefix, company_name)
    if not cik:
        return ""
    facts = fetch_xbrl_facts_for_cik(cik)
    if not facts:
        return ""
    lines = []
    yr_set = set(target_years) if target_years else set()
    for label, rows in facts.items():
        kws = TAG_KEYWORDS.get(label, ())
        if q_low and kws and not any(k in q_low for k in kws):
            continue
        matched = [r for r in rows if (not yr_set or r["fy"] in yr_set or (r["fy"] - 1) in yr_set) and r["form"] == "10-K"]
        if not matched:
            matched = [r for r in rows if r["form"] == "10-K"][:3]
        if matched:
            parts = []
            for m in matched[:3]:
                v = m["val"]
                v_str = f"{v/1e6:,.2f}M (raw={v:,.0f})" if abs(v) >= 1e5 and m["unit"] == "USD" else f"{v:,.4g}"
                parts.append(f"FY{m['fy']} [end={m['end']}]: {v_str} {m['unit']}")
            lines.append(f"- {label}: " + " | ".join(parts))
    if not lines:
        return ""
    return "<sec_xbrl_gaap_reference>\n" + "\n".join(lines[:8]) + "\n</sec_xbrl_gaap_reference>"
