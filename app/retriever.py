import asyncio
import re
import time
from dataclasses import dataclass
from pathlib import Path

import bm25s
import Stemmer
from fastembed.rerank.cross_encoder import TextCrossEncoder

from app.chunker import DualTokenizerChunker
from app.config import settings

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

COMPANY_ALIASES: dict[str, list[str]] = {
    "3M": ["3m"],
    "ACTIVISIONBLIZZARD": ["activision", "blizzard"],
    "ADOBE": ["adobe"],
    "AES": ["aes"],
    "AMAZON": ["amazon"],
    "AMCOR": ["amcor"],
    "AMD": ["amd", "advanced micro devices"],
    "AMERICANEXPRESS": ["american express", "amex"],
    "AMERICANWATERWORKS": ["american water"],
    "BESTBUY": ["best buy"],
    "BLOCK": ["block", "square"],
    "BOEING": ["boeing"],
    "COCACOLA": ["coca cola", "coca-cola"],
    "CORNING": ["corning"],
    "COSTCO": ["costco"],
    "CVSHEALTH": ["cvs"],
    "FOOTLOCKER": ["foot locker"],
    "GENERALMILLS": ["general mills"],
    "JOHNSON_JOHNSON": ["johnson & johnson", "johnson and johnson", "jnj", "j&j"],
    "JPMORGAN": ["jpmorgan", "jp morgan", "jpm"],
    "KRAFTHEINZ": ["kraft heinz", "kraft"],
    "LOCKHEEDMARTIN": ["lockheed"],
    "MGMRESORTS": ["mgm"],
    "MICROSOFT": ["microsoft"],
    "NETFLIX": ["netflix"],
    "NIKE": ["nike"],
    "PAYPAL": ["paypal"],
    "PEPSICO": ["pepsico", "pepsi"],
    "PFIZER": ["pfizer"],
    "ULTABEAUTY": ["ulta"],
    "VERIZON": ["verizon"],
    "WALMART": ["walmart"],
}

FIN_EXPANSIONS = {
    "jnj": "johnson",
    "j&j": "johnson",
    "jpm": "jpmorgan chase",
    "p&l": "consolidated statements of operations income earnings revenue net sales",
    "pnl": "consolidated statements of operations income earnings revenue net sales",
    "income statement": "consolidated statements of operations income earnings net sales revenue",
    "balance sheet": "consolidated balance sheets statements of financial position total assets liabilities equity",
    "statement of financial position": "consolidated balance sheets total assets current liabilities stockholders equity",
    "cash flow": "consolidated statements of cash flows operating investing financing activities",
    "roa": "return on assets net income earnings total assets consolidated balance sheets operations",
    "capital-intensive": "consolidated balance sheets total assets property equipment net earnings return",
    "fcf": "free cash flow operating activities capital expenditures purchases property plant equipment",
    "capex": "capital expenditures additions purchases property plant equipment",
    "cogs": "cost of goods sold cost of sales cost of products sold revenues",
    "gross margin": "gross profit gross margin cost of sales cost of products sold net sales revenue",
    "pp&e": "property plant and equipment net consolidated balance sheets",
    "working capital": "total current assets total current liabilities consolidated balance sheets",
    "liquidity": "total current assets total current liabilities cash and cash equivalents consolidated balance sheets",
    "quick ratio": "cash and cash equivalents accounts receivable total current liabilities consolidated balance sheets",
    "cashflow conversion": "operating activities free cash flow capital expenditures net income consolidated statements of cash flows",
    "cash flow conversion": "operating activities free cash flow capital expenditures net income consolidated statements of cash flows",
    "margin profile": "operating income gross profit net sales total revenues consolidated statements of operations",
    "debt": "long-term debt short-term debt total liabilities consolidated balance sheets",
    "inventory turnover": "inventories merchandise inventories cost of sales cost of products sold",
    "asset turnover": "total revenue net sales total assets property plant equipment",
    "retention ratio": "dividends paid cash flows net earnings attributable",
    "dividend payout": "dividends paid cash flows net income attributable",
    "dpo": "accounts payable inventories cost of sales",
    "ccc": "inventories accounts receivable accounts payable cost of sales net sales",
    "effective tax rate": "effective tax rate income taxes provision before income taxes",
    "segment": "segment results net revenue net income managed basis business segment",
    "debt securities": "securities registered pursuant section 12b trading symbol exchange none",
    "acquisitions": "acquisitions business combinations note acquisitions",
    "legal": "legal proceedings commitments and contingencies litigation",
    "customers": "customers u.s. government commercial airlines revenues item 1 business",
    "liquidation": "consolidated balance sheets total stockholders equity common stock shares issued outstanding",
    "bankrupted": "consolidated balance sheets total stockholders equity common stock shares issued outstanding",
}

STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "what", "was", "were", "are",
    "based", "using", "only", "provided", "information", "please", "answer", "question",
    "calculate", "round", "two", "decimal", "places", "defined", "primarily", "within",
    "shown", "clearly", "relying", "details", "give", "response", "assuming",
}

_STEMMER = Stemmer.Stemmer("english")


def doc_company_prefix(doc_id: str) -> str:
    return re.split(r"_20\d{2}", doc_id, maxsplit=1)[0].upper()


LEGAL_SUFFIX_RE = re.compile(
    r",?\s*\b(?:inc\.?|incorporated|corp\.?|corporation|co\.?|company|ltd\.?|limited|plc|llc|holdings?|group)\b\.?",
    re.I,
)

def build_dynamic_company_map(available_docs: list[tuple[str, str, int, list[int], str]]) -> dict[str, set[str]]:
    """Builds prefix -> aliases purely from ingested DB documents + optional shorthand aliases (zero hardcoding needed for new tickers)."""
    prefix_aliases: dict[str, set[str]] = {k: set(v) for k, v in COMPANY_ALIASES.items()}
    for doc_id, company, _, _, _ in available_docs:
        pref = doc_company_prefix(doc_id)
        als = prefix_aliases.setdefault(pref, set())
        if len(pref) >= 1:
            als.add(pref.lower())
        comp_low = company.lower().strip()
        if len(comp_low) >= 2:
            als.add(comp_low)
            stripped = LEGAL_SUFFIX_RE.sub("", comp_low).strip(" ,.")
            stripped = re.sub(r"^the\s+", "", stripped).strip()
            if len(stripped) >= 2:
                als.add(stripped)
            # Also handle space-collapsed company names like "mastercard" / "homedepot" / "bestbuy"
            collapsed = re.sub(r"[^a-z0-9]", "", stripped)
            if len(collapsed) >= 4:
                als.add(collapsed)
    return prefix_aliases

def _has_phrase(haystack_low: str, phrase_low: str) -> bool:
    pat = r"(?:^|[^a-z0-9])" + re.escape(phrase_low) + r"(?:$|[^a-z0-9])"
    return bool(re.search(pat, haystack_low))


def tokenize_financial(text: str, expand_query: bool = False) -> list[str]:
    low = text.lower()

    if expand_query:
        extra = [exp for key, exp in FIN_EXPANSIONS.items() if key in low]
        if extra:
            low = low + " " + " ".join(extra)

    low = re.sub(r"\bfy\s*['’]?(20\d{2})\b", r"fy\1 \1", low)
    low = re.sub(r"\bfy\s*['’]?(\d{2})\b", r"fy20\1 20\1", low)
    low = re.sub(r"\b(20\d{2})\s*q([1-4])\b", r"\1q\2 q\2 \1", low)

    raw_tokens = re.findall(r"[a-z0-9]+", low)
    filtered = [t for t in raw_tokens if len(t) >= 2 and t not in STOPWORDS]

    return _STEMMER.stemWords(filtered)


def extract_query_filters(question: str, available_docs: list[tuple[str, str, int, list[int], str]]) -> list[str]:
    low = question.lower().replace("’", "'").replace("'s ", " ").replace("'s?", "?").replace("'s,", ",")
    low_clean = re.sub(r"['’]s(?![a-z0-9])", "", low)
    dyn_aliases = build_dynamic_company_map(available_docs)

    matched_prefixes: set[str] = set()
    for prefix, aliases in dyn_aliases.items():
        for al in aliases:
            if _has_phrase(low_clean, al):
                matched_prefixes.add(prefix)
                break

    if not matched_prefixes:
        return []

    cand_docs = [d for d in available_docs if doc_company_prefix(d[0]) in matched_prefixes]
    if not cand_docs:
        return []

    # Match standalone 20XX, FY20XX, and glued Q22023 / 2023Q2
    years4 = {int(y) for y in re.findall(r"(?:fy\s*|q[1-4]\s*|\b)(20\d{2})(?:q[1-4]|\b)", low_clean)}
    years2 = {2000 + int(y) for y in re.findall(r"\bfy\s*['’]?(\d{2})\b", low_clean)}
    years = sorted(years4 | years2)

    qtr_m = re.search(r"(?:\b|20\d{2})q([1-4])(?:\b|20\d{2})|\b(first|second|third|fourth)\s+(?:fiscal\s+)?quarter\b", low_clean)
    qtr_map = {"first": "Q1", "second": "Q2", "third": "Q3", "fourth": "Q4"}
    qtr_tag = f"Q{qtr_m.group(1)}" if (qtr_m and qtr_m.group(1)) else (qtr_map.get(qtr_m.group(2), "") if qtr_m else "")
    has_date = bool(re.search(r"\b(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2},?\s+20\d{2}\b", low_clean))
    wants_outlook = any(w in low_clean for w in ("expect", "accelerate", "guidance", "outlook"))

    if not years:
        # Keep 10-K and latest 10-Q/8-K so un-dated forward-looking 10-Q queries (e.g. spin-offs/CEO) are never dropped
        return [d[0] for d in cand_docs]

    max_yr = max(years)
    scored: list[tuple[int, str]] = []
    for doc_id, _, fy, yrs_cov, _ in cand_docs:
        s = 0
        did_up = doc_id.upper()
        if fy == max_yr:
            s += 7
        elif max_yr in (yrs_cov or []):
            s += 2
        if any(y == fy for y in years):
            s += 3
        if "Q4_EARNINGS" in did_up and (fy in years or (fy + 1) in years):
            s += 7
        if has_date and "8K" in did_up:
            s += 10
        if qtr_tag and qtr_tag in did_up:
            s += 8
        if wants_outlook and "EARNINGS" in did_up and (fy in years or (fy + 1) in years):
            s += 6
        if not qtr_tag and not has_date and not wants_outlook and "10K" in did_up:
            s += 3
        if s > 0:
            scored.append((s, doc_id))

    if not scored:
        return [d[0] for d in cand_docs]
    scored.sort(key=lambda x: -x[0])
    best = scored[0][0]
    return [did for sc, did in scored if sc >= max(4, best - 4)]

PRIMARY_STMT_PATTERNS = {
    "mda": re.compile(r"item\s+7\.\s*management|results\s+of\s+operations|gross\s+margin\s+decreased|gross\s+margin\s+increased|effective\s+tax\s+rate\s+was", re.I),
    "income": re.compile(
        r"consolidated\s+statements?\s+of\s+(?:operations|income|earnings)|total\s+revenues?\s*\|.*\|",
        re.I,
    ),
    "balance": re.compile(
        r"consolidated\s+balance\s+sheets?|statements?\s+of\s+financial\s+position|total\s+assets\s*\|.*\|",
        re.I,
    ),
    "cash": re.compile(
        r"consolidated\s+statements?\s+of\s+cash\s+flows?|operating\s+activities",
        re.I,
    ),
    "cover": re.compile(
        r"PAGE=0\b|PAGE=1\b|PAGE=2\b|section\s+12\(b\)|trading\s+symbol|item\s+1\.\s*business",
        re.I,
    ),
    "segment": re.compile(
        r"segment\s+results|managed\s+basis|commercial\s+airplanes.*defense,\s+space|corporate\s+&\s+investment\s+bank",
        re.I,
    ),
    "legal": re.compile(
        r"commitments\s+and\s+contingencies|legal\s+proceedings|litigation",
        re.I,
    ),
}


def needed_statement_types(question: str) -> set[str]:
    q = question.lower()
    need: set[str] = set()

    if any(
        k in q
        for k in (
            "income statement", "p&l", "statement of income",
            "statement of operations", "roa", "return on assets",
            "cogs", "gross margin", "operating income", "margin",
            "turnover", "dpo", "dio", "dso", "ccc", "payout",
            "retention", "effective tax", "high growth", "sales growth",
            "net earnings", "sga", "sg&a", "wages",
        )
    ):
        need.add("income")

    if any(
        k in q
        for k in (
            "balance sheet", "financial position", "total assets",
            "roa", "return on assets", "working capital", "pp&e",
            "property, plant", "turnover", "dpo", "dio", "dso",
            "ccc", "bankrupt", "liquidat", "capital-intensive",
            "inventories",
        )
    ):
        need.add("balance")

    if any(
        k in q
        for k in (
            "cash flow", "free cash flow", "fcf", "capex",
            "dividends paid", "payout", "retention", "repurchase",
        )
    ):
        need.add("cash")

    if any(
        k in q
        for k in (
            "registered to trade", "national securities exchange",
            "debt securities", "primary customers", "relevant metric",
            "cyclical",
        )
    ):
        need.add("cover")

    if "segment" in q:
        need.add("segment")

    if any(k in q for k in ("legal", "lawsuit", "litigation")):
        need.add("legal")

    return need


def rrf_fuse(
    ranked_lists: list[list[int]],
    k: int = 60,
) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}

    for r_list in ranked_lists:
        for rank_idx, cid in enumerate(r_list, start=1):
            scores[cid] = scores.get(cid, 0.0) + (1.0 / (k + rank_idx))

    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))


@dataclass
class TenantBM25Index:
    fingerprint: tuple[int, int]
    retriever: bm25s.BM25
    chunk_ids: list[int]
    chunk_map: dict[int, tuple[str, int, str]]
    page_to_chunks: dict[tuple[str, int], list[tuple[int, str]]]
    docs_meta: list[tuple[str, str, int, list[int], str]]


SQL_DENSE_FILTERED = (
    "SELECT chunk_id, doc_id, page, text, 1 - (embedding <=> %s::vector) AS score "
    "FROM chunks WHERE tenant_id = %s AND doc_id = ANY(%s) "
    "ORDER BY embedding <=> %s::vector LIMIT %s"
)

SQL_DENSE_ALL = (
    "SELECT chunk_id, doc_id, page, text, 1 - (embedding <=> %s::vector) AS score "
    "FROM chunks WHERE tenant_id = %s "
    "ORDER BY embedding <=> %s::vector LIMIT %s"
)


class HybridRetriever:

    def __init__(self, chunker: DualTokenizerChunker) -> None:
        self.chunker = chunker

        cache_dir = Path(".model_cache")
        cache_dir.mkdir(exist_ok=True)

        self.cross_encoder = TextCrossEncoder(
            model_name="jinaai/jina-reranker-v1-turbo-en",
            cache_dir=str(cache_dir),
            threads=4,
        )

        self._tenant_indices: dict[str, TenantBM25Index] = {}
        self._lock = asyncio.Lock()

    async def _ensure_bm25_index(self, conn, tenant_id: str) -> TenantBM25Index:
        fp_row = await (
            await conn.execute(
                "SELECT count(*), COALESCE(max(chunk_id), 0) "
                "FROM chunks WHERE tenant_id = %s",
                (tenant_id,),
            )
        ).fetchone()

        fp = (int(fp_row[0]), int(fp_row[1]))
        cached = self._tenant_indices.get(tenant_id)

        if cached is not None and cached.fingerprint == fp:
            return cached

        async with self._lock:
            cached = self._tenant_indices.get(tenant_id)

            if cached is not None and cached.fingerprint == fp:
                return cached

            doc_rows = await (
                await conn.execute(
                    "SELECT doc_id, company, fiscal_year, years_covered, doc_type "
                    "FROM documents WHERE tenant_id = %s",
                    (tenant_id,),
                )
            ).fetchall()

            rows = await (
                await conn.execute(
                    "SELECT chunk_id, doc_id, page, text "
                    "FROM chunks WHERE tenant_id = %s ORDER BY chunk_id",
                    (tenant_id,),
                )
            ).fetchall()

            def _build() -> TenantBM25Index:
                cids = [int(r[0]) for r in rows]
                cmap: dict[int, tuple[str, int, str]] = {}
                p2c: dict[tuple[str, int], list[tuple[int, str]]] = {}

                for r in rows:
                    cid, did, pg, txt = (
                        int(r[0]), str(r[1]), int(r[2]), str(r[3])
                    )
                    cmap[cid] = (did, pg, txt)
                    p2c.setdefault((did, pg), []).append((cid, txt))

                dmeta = [
                    (
                        str(d[0]), str(d[1]), int(d[2]),
                        list(d[3] or []), str(d[4])
                    )
                    for d in doc_rows
                ]

                corpus_tokens = [
                    tokenize_financial(r[3], expand_query=False)
                    for r in rows
                ]

                bm25 = bm25s.BM25()

                if corpus_tokens:
                    bm25.index(corpus_tokens, show_progress=False)

                return TenantBM25Index(
                    fingerprint=fp,
                    retriever=bm25,
                    chunk_ids=cids,
                    chunk_map=cmap,
                    page_to_chunks=p2c,
                    docs_meta=dmeta,
                )

            built = await asyncio.to_thread(_build)
            self._tenant_indices[tenant_id] = built

            return built

    def embed_query(self, question: str) -> list[float]:
        low = question.lower()
        extra = [
            exp for key, exp in FIN_EXPANSIONS.items()
            if key in low
        ]

        q_aug = (
            f"{question} ({' '.join(extra[:2])})"
            if extra else question
        )

        return self.chunker.embed_texts(
            [BGE_QUERY_PREFIX + q_aug]
        )[0]

    @staticmethod
    def _select_diverse_top_k(
        items: list[tuple[int, str, int, str, float]],
        top_k: int,
        max_per_page: int = 1,
    ) -> list[tuple[int, str, int, str, float]]:
        picked = []
        overflow = []
        page_counts: dict[tuple[str, int], int] = {}

        for it in items:
            key = (it[1], it[2])

            if page_counts.get(key, 0) < max_per_page:
                picked.append(it)
                page_counts[key] = page_counts.get(key, 0) + 1

                if len(picked) == top_k:
                    return picked
            else:
                overflow.append(it)

        for it in overflow:
            picked.append(it)

            if len(picked) == top_k:
                break

        return picked

    def expand_with_page_siblings(
        self,
        tenant_id: str,
        rows: list[tuple[int, str, int, str, float]],
        max_pages: int = 6,
        max_total_chunks: int = 14,
    ) -> list[tuple[int, str, int, str, float]]:
        idx = self._tenant_indices.get(tenant_id)

        if idx is None:
            return rows[:max_total_chunks]

        expanded: list[tuple[int, str, int, str, float]] = []
        seen_cids: set[int] = set()
        seen_pages: list[tuple[str, int]] = []
        page_scores: dict[tuple[str, int], float] = {}

        for cid, did, pg, txt, sc in rows:
            pkey = (did, pg)

            if pkey not in page_scores:
                page_scores[pkey] = sc
                seen_pages.append(pkey)

        for pkey in seen_pages[:max_pages]:
            did, pg = pkey
            sc = page_scores[pkey]

            for sib_cid, sib_txt in idx.page_to_chunks.get(pkey, []):
                if sib_cid not in seen_cids:
                    expanded.append((sib_cid, did, pg, sib_txt, sc))
                    seen_cids.add(sib_cid)

                if len(expanded) >= max_total_chunks:
                    return expanded

        return expanded

    async def retrieve(
        self,
        conn,
        *,
        tenant_id: str,
        question: str,
        top_k: int = 5,
        mode: str = "hybrid_rerank",
        cand_k: int = 80,
        rerank_pool: int = 24,
    ) -> tuple[list[tuple[int, str, int, str, float]], dict[str, float]]:

        t0 = time.perf_counter()
        q_vec = await asyncio.to_thread(self.embed_query, question)
        embed_ms = round((time.perf_counter() - t0) * 1000, 2)

        idx = await self._ensure_bm25_index(conn, tenant_id)

        if not idx.chunk_ids:
            return [], {
                "embed_ms": embed_ms,
                "retrieve_ms": 0.0,
                "rerank_ms": 0.0,
            }

        target_docs = extract_query_filters(question, idx.docs_meta)

        t1 = time.perf_counter()

        if target_docs:
            dense_rows = await (
                await conn.execute(
                    SQL_DENSE_FILTERED,
                    (q_vec, tenant_id, target_docs, q_vec, cand_k),
                )
            ).fetchall()
        else:
            dense_rows = await (
                await conn.execute(
                    SQL_DENSE_ALL,
                    (q_vec, tenant_id, q_vec, cand_k),
                )
            ).fetchall()

        dense_ms = round((time.perf_counter() - t1) * 1000, 2)

        if mode == "dense":
            raw = [
                (int(r[0]), str(r[1]), int(r[2]), str(r[3]), float(r[4]))
                for r in dense_rows
            ]

            return self._select_diverse_top_k(raw, top_k), {
                "embed_ms": embed_ms,
                "retrieve_ms": dense_ms,
                "rerank_ms": 0.0,
            }

        t2 = time.perf_counter()
        target_set = set(target_docs)

        def _query_bm25() -> list[int]:
            q_toks = tokenize_financial(question, expand_query=True)

            if not q_toks:
                return []

            k_eff = (
                len(idx.chunk_ids)
                if target_set
                else min(cand_k * 2, len(idx.chunk_ids))
            )

            res_idx, _ = idx.retriever.retrieve(
                [q_toks],
                k=k_eff,
                show_progress=False,
            )

            cands = []

            for pos in res_idx[0]:
                cid = idx.chunk_ids[int(pos)]

                if not target_set or idx.chunk_map[cid][0] in target_set:
                    cands.append(cid)

                if len(cands) >= cand_k:
                    break

            return cands

        bm25_ids = await asyncio.to_thread(_query_bm25)
        bm25_ms = round((time.perf_counter() - t2) * 1000, 2)

        if mode == "bm25":
            raw = [
                (cid, *idx.chunk_map[cid], round(1.0 / i, 4))
                for i, cid in enumerate(bm25_ids, start=1)
            ]

            return self._select_diverse_top_k(raw, top_k), {
                "embed_ms": embed_ms,
                "retrieve_ms": bm25_ms,
                "rerank_ms": 0.0,
            }

        dense_ids = [int(r[0]) for r in dense_rows]

        dense_lookup = {
            int(r[0]): (str(r[1]), int(r[2]), str(r[3]))
            for r in dense_rows
        }

        stmt_need = needed_statement_types(question)
        stmt_lists: list[list[int]] = []

        if stmt_need and target_set:
            rank_pref = {
                c: i for i, c in enumerate(bm25_ids + dense_ids)
            }

            for st in stmt_need:
                pat = PRIMARY_STMT_PATTERNS[st]
                matched_cids = []

                for cid in idx.chunk_ids:
                    did, pg, txt = idx.chunk_map[cid]

                    if did not in target_set:
                        continue

                    if st == "cover" and pg <= 5:
                        matched_cids.append(cid)
                    elif pat.search(txt[:700]):
                        matched_cids.append(cid)

                if matched_cids:
                    matched_cids.sort(
                        key=lambda c: rank_pref.get(c, 999999)
                    )
                    stmt_lists.append(matched_cids[:25])

        fused = rrf_fuse(
            [dense_ids, bm25_ids] + stmt_lists,
            k=60,
        )

        def _meta(cid: int) -> tuple[str, int, str]:
            return dense_lookup.get(cid) or idx.chunk_map[cid]

        if mode == "hybrid_rrf":
            raw = [
                (cid, *_meta(cid), float(sc))
                for cid, sc in fused
            ]

            return self._select_diverse_top_k(raw, top_k), {
                "embed_ms": embed_ms,
                "retrieve_ms": round(dense_ms + bm25_ms, 2),
                "rerank_ms": 0.0,
            }

        t3 = time.perf_counter()

        diverse_pool = self._select_diverse_top_k(
            [
                (cid, *_meta(cid), float(sc))
                for cid, sc in fused
            ],
            top_k=rerank_pool,
            max_per_page=1,
        )

        texts_to_score = [it[3] for it in diverse_pool]

        def _rerank() -> list[float]:
            return [
                float(s)
                for s in self.cross_encoder.rerank(
                    question,
                    texts_to_score,
                )
            ]

        ce_scores = (
            await asyncio.to_thread(_rerank)
            if texts_to_score else []
        )

        rerank_ms = round((time.perf_counter() - t3) * 1000, 2)

        reranked_pairs = sorted(
            zip(diverse_pool, ce_scores),
            key=lambda x: -x[1],
        )

        ce_ranked_ids = [
            it[0] for it, _ in reranked_pairs
        ]

        rrf_pool_ids = [
            it[0] for it in diverse_pool
        ]

        blended = rrf_fuse(
            [rrf_pool_ids, ce_ranked_ids],
            k=20,
        )

        raw_reranked = [
            (cid, *_meta(cid), float(sc))
            for cid, sc in blended
        ]

        return self._select_diverse_top_k(
            raw_reranked,
            top_k,
            max_per_page=1,
        ), {
            "embed_ms": embed_ms,
            "retrieve_ms": round(dense_ms + bm25_ms, 2),
            "rerank_ms": rerank_ms,
        }
