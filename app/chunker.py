import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf
from fastembed import TextEmbedding
from flashrank import Ranker
from tokenizers import Tokenizer

from app.config import settings

UNIT_PATTERNS = [
    ("USD billions", re.compile(r"\b(?:in|dollars\s+in|\$\s*in)\s+billions\b", re.IGNORECASE)),
    ("USD millions", re.compile(r"\b(?:in|dollars\s+in|\$\s*in)\s+millions\b", re.IGNORECASE)),
    ("USD thousands", re.compile(r"\b(?:in|dollars\s+in|\$\s*in)\s+thousands\b", re.IGNORECASE)),
]

STATEMENT_TITLE_RE = re.compile(
    r"(consolidated\s+statements?\s+of\s+[a-z\s,&\-]+|consolidated\s+balance\s+sheets?|"
    r"statements?\s+of\s+financial\s+position|statements?\s+of\s+cash\s+flows?|"
    r"statements?\s+of\s+operations|statements?\s+of\s+income|statements?\s+of\s+earnings|"
    r"segment\s+(?:results|information|financial)|item\s+\d+[a-z]?\.?\s+[a-z\s,&\-]{3,45})",
    re.IGNORECASE,
)

ALIAS_MAP = {
    "JOHNSON_JOHNSON": "Johnson & Johnson (JnJ / J&J)",
    "JPMORGAN": "JPMorgan Chase (JPM)",
    "CVSHEALTH": "CVS Health (CVS)",
    "COCACOLA": "Coca-Cola (KO)",
    "GENERALMILLS": "General Mills (GIS)",
    "ULTABEAUTY": "Ulta Beauty (ULTA)",
    "KRAFTHEINZ": "Kraft Heinz (KHC)",
    "LOCKHEEDMARTIN": "Lockheed Martin (LMT)",
    "AMERICANWATERWORKS": "American Water Works (AWK)",
    "BESTBUY": "Best Buy (BBY)",
}

@dataclass(frozen=True)
class StructuredChunk:
    page: int
    text: str
    unit_scale: str | None

def detect_unit_scale(page_text: str) -> str | None:
    head = page_text[:1800]
    for label, pat in UNIT_PATTERNS:
        if pat.search(head):
            return label
    return None

def detect_section_title(page_text: str) -> str:
    for line in page_text.splitlines()[:18]:
        clean = " ".join(line.split()).strip()
        if 5 <= len(clean) <= 95 and STATEMENT_TITLE_RE.search(clean):
            return clean[:90]
    for line in page_text.splitlines()[:8]:
        clean = " ".join(line.split()).strip()
        if 6 <= len(clean) <= 80 and not clean.isdigit():
            return clean
    return "Filing Excerpt"

def is_candidate_table_page(page_text: str) -> bool:
    lines = [ln.strip() for ln in page_text.splitlines() if ln.strip()]
    if len(lines) < 4:
        return False
    num_lines = sum(1 for ln in lines if len(re.findall(r"[\$\(]?\d[\d,]*\.?\d*[\)\%]?", ln)) >= 1)
    multi_lines = sum(1 for ln in lines if len(re.findall(r"[\$\(]?\d[\d,]*\.?\d*[\)\%]?", ln)) >= 2)
    return multi_lines >= 3 or (num_lines >= 6 and num_lines / len(lines) >= 0.22)

def reconstruct_aligned_rows(page: pymupdf.Page) -> list[str]:
    words = [(w[0], w[1], w[2], w[3], w[4].replace("\x00", ""), *w[5:]) for w in page.get_text("words") if w[4].replace("\x00", "")]
    if not words:
        return []
    words_sorted = sorted(words, key=lambda w: (round(w[1] / 3.5) * 3.5, w[0]))
    rows, cur_row, cur_y = [], [], None
    for x0, y0, x1, y1, txt, *_ in words_sorted:
        ymid = (y0 + y1) / 2.0
        if cur_y is None or abs(ymid - cur_y) <= 4.0:
            cur_row.append((x0, x1, txt))
            cur_y = ymid if cur_y is None else cur_y
        else:
            rows.append(sorted(cur_row, key=lambda item: item[0]))
            cur_row, cur_y = [(x0, x1, txt)], ymid
    if cur_row:
        rows.append(sorted(cur_row, key=lambda item: item[0]))
    formatted = []
    for r in rows:
        cells, buf, prev_x1 = [], [], None
        for x0, x1, tok in r:
            if prev_x1 is not None and (x0 - prev_x1) > 14.0:
                cells.append(" ".join(buf))
                buf = [tok]
            else:
                buf.append(tok)
            prev_x1 = x1
        if buf:
            cells.append(" ".join(buf))
        if len(cells) >= 2 and any(re.search(r"\d", c) for c in cells[1:]):
            formatted.append("| " + " | ".join(cells) + " |")
        else:
            formatted.append(" ".join(cells))
    return formatted

def detect_table_column_header(lines: list[str]) -> str | None:
    year_re = re.compile(r"\b(?:19|20)\d{2}\b")
    for ln in lines[:25]:
        if "|" in ln and len(year_re.findall(ln)) >= 2:
            return ln[:160]
        if len(year_re.findall(ln)) >= 2 and len(ln) <= 140:
            return "| " + " | ".join(ln.split()) + " |"
    return None

class DualTokenizerChunker:
    def __init__(self) -> None:
        cache_dir = Path(".model_cache")
        cache_dir.mkdir(exist_ok=True)
        ranker = Ranker(model_name=settings.reranker_model_id, cache_dir=str(cache_dir))
        rerank_tok_path = Path(ranker.model_dir) / "tokenizer.json"
        self.rerank_tokenizer = Tokenizer.from_file(str(rerank_tok_path))
        self.rerank_tokenizer.no_truncation()
        import os
        self.embed_model = TextEmbedding(model_name=settings.embedding_model_id, cache_dir=str(cache_dir), threads=4, providers=[("CPUExecutionProvider", {"enable_cpu_mem_arena": False})])
        self.embed_tokenizer: Tokenizer = self.embed_model.model.tokenizer

    def count_rerank_tokens(self, text: str) -> int:
        return len(self.rerank_tokenizer.encode(text, add_special_tokens=False).ids)

    def count_embed_tokens(self, text: str) -> int:
        return len(self.embed_tokenizer.encode(text, add_special_tokens=True).ids)

    def _fits_budget(self, text: str, max_tokens: int) -> bool:
        return (
            self.count_rerank_tokens(text) <= max_tokens
            and self.count_embed_tokens(text) <= settings.embedding_max_tokens
        )

    def chunk_page_naive(self, page_text: str, max_tokens: int = settings.max_chunk_tokens) -> list[str]:
        clean = " ".join(page_text.split())
        if not clean:
            return []
        token_ids = self.rerank_tokenizer.encode(clean, add_special_tokens=False).ids
        chunks = []
        safe_window = max_tokens - 4
        stride = safe_window - 32
        for start in range(0, len(token_ids), stride):
            chunk_str = self.rerank_tokenizer.decode(token_ids[start : start + safe_window]).strip()
            if not chunk_str:
                continue
            assert self.count_rerank_tokens(chunk_str) <= max_tokens
            assert self.count_embed_tokens(chunk_str) <= settings.embedding_max_tokens
            chunks.append(chunk_str)
            if start + safe_window >= len(token_ids):
                break
        return chunks

    def _build_prefix(self, doc_id: str, company: str, fiscal_year: int, doc_type: str, page_idx: int, unit_scale: str | None, section: str, col_header: str | None = None) -> str:
        comp_label = ALIAS_MAP.get(doc_id.split("_")[0].upper(), company)
        scale_str = unit_scale or "stated"
        banner = f"[DOC={doc_id} | COMPANY={comp_label} | FY={fiscal_year} | FORM={doc_type} | PAGE={page_idx} | SCALE={scale_str} | SECTION={section}]"
        return f"{banner}\n{col_header}" if col_header else banner

    def _split_oversized_line(self, line: str, prefix: str, max_tokens: int) -> list[str]:
        avail = max(48, max_tokens - self.count_rerank_tokens(prefix + "\n") - 8)
        ids = self.rerank_tokenizer.encode(line, add_special_tokens=False).ids
        out, stride = [], max(32, avail - 16)
        for s in range(0, len(ids), stride):
            piece = self.rerank_tokenizer.decode(ids[s : s + avail]).strip()
            if not piece:
                continue
            cand = f"{prefix}\n{piece}"
            while not self._fits_budget(cand, max_tokens) and len(piece) > 20:
                piece = piece[: int(len(piece) * 0.85)].rstrip()
                cand = f"{prefix}\n{piece}"
            out.append(cand)
            if s + avail >= len(ids):
                break
        return out

    def chunk_lines_with_header(self, lines: list[str], prefix: str, page_idx: int, unit_scale: str | None, is_table: bool, max_tokens: int = settings.max_chunk_tokens) -> list[StructuredChunk]:
        clean_lines = [ln.strip() for ln in lines if ln.strip()]
        if not clean_lines:
            return []
        chunks, cur_lines, overlap = [], [], (2 if is_table else 1)
        for ln in clean_lines:
            if not self._fits_budget(f"{prefix}\n{ln}", max_tokens):
                if cur_lines:
                    chunks.append(StructuredChunk(page_idx, f"{prefix}\n" + "\n".join(cur_lines), unit_scale))
                    cur_lines = []
                for sub in self._split_oversized_line(ln, prefix, max_tokens):
                    chunks.append(StructuredChunk(page_idx, sub, unit_scale))
                continue
            if self._fits_budget(f"{prefix}\n" + "\n".join(cur_lines + [ln]), max_tokens):
                cur_lines.append(ln)
            else:
                chunks.append(StructuredChunk(page_idx, f"{prefix}\n" + "\n".join(cur_lines), unit_scale))
                seed = cur_lines[-overlap:] if len(cur_lines) > overlap else []
                cur_lines = (seed + [ln]) if self._fits_budget(f"{prefix}\n" + "\n".join(seed + [ln]), max_tokens) else [ln]
        if cur_lines:
            cand = f"{prefix}\n" + "\n".join(cur_lines)
            if not chunks or cand != chunks[-1].text:
                chunks.append(StructuredChunk(page_idx, cand, unit_scale))
        for ch in chunks:
            assert self.count_rerank_tokens(ch.text) <= max_tokens
            assert self.count_embed_tokens(ch.text) <= settings.embedding_max_tokens
        return chunks

    def chunk_pdf_page_structured(self, page: pymupdf.Page, page_idx: int, doc_id: str, company: str, fiscal_year: int, doc_type: str, carry_scale: str | None = None, max_tokens: int = settings.max_chunk_tokens) -> tuple[list[StructuredChunk], str | None]:
        raw_text = (page.get_text("text") or "").replace("\x00", "")
        if not raw_text.strip():
            return [], carry_scale
        unit_scale = detect_unit_scale(raw_text) or carry_scale
        section = detect_section_title(raw_text)
        if is_candidate_table_page(raw_text):
            aligned = reconstruct_aligned_rows(page)
            col_hdr = detect_table_column_header(aligned)
            prefix = self._build_prefix(doc_id, company, fiscal_year, doc_type, page_idx, unit_scale, section, col_hdr)
            return self.chunk_lines_with_header(aligned, prefix, page_idx, unit_scale, True, max_tokens), unit_scale
        paras = [" ".join(p.split()) for p in re.split(r"\n\s*\n|\n", raw_text) if p.strip()]
        prefix = self._build_prefix(doc_id, company, fiscal_year, doc_type, page_idx, unit_scale, section, None)
        return self.chunk_lines_with_header(paras, prefix, page_idx, unit_scale, False, max_tokens), carry_scale

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        import gc
        if not texts:
            return []
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        sorted_texts = [texts[i] for i in order]
        out: list[list[float]] = [[] for _ in texts]
        for idx, vec in zip(order, self.embed_model.embed(sorted_texts, batch_size=8)):
            out[idx] = vec.tolist()
        gc.collect()
        return out

def compute_pipeline_hash() -> str:
    sig = f"structured_table_v1|max={settings.max_chunk_tokens}|emb_max={settings.embedding_max_tokens}|emb={settings.embedding_model_id}|rr={settings.reranker_model_id}"
    return hashlib.sha256(sig.encode("utf-8")).hexdigest()
