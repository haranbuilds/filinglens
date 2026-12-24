import hashlib
from pathlib import Path
from fastembed import TextEmbedding
from flashrank import Ranker
from tokenizers import Tokenizer
from app.config import settings

class DualTokenizerChunker:
    def __init__(self) -> None:
        cache_dir = Path(".model_cache")
        cache_dir.mkdir(exist_ok=True)
        ranker = Ranker(model_name=settings.reranker_model_id, cache_dir=str(cache_dir))
        rerank_tok_path = Path(ranker.model_dir) / "tokenizer.json"
        self.rerank_tokenizer = Tokenizer.from_file(str(rerank_tok_path))
        self.rerank_tokenizer.no_truncation()

        self.embed_model = TextEmbedding(model_name=settings.embedding_model_id, cache_dir=str(cache_dir))
        self.embed_tokenizer: Tokenizer = self.embed_model.model.tokenizer

    def count_rerank_tokens(self, text: str) -> int:
        return len(self.rerank_tokenizer.encode(text, add_special_tokens=False).ids)

    def count_embed_tokens(self, text: str) -> int:
        return len(self.embed_tokenizer.encode(text, add_special_tokens=True).ids)

    def chunk_page_naive(self, page_text: str, max_tokens: int = settings.max_chunk_tokens) -> list[str]:
        clean = " ".join(page_text.split())
        if not clean:
            return []

        token_ids = self.rerank_tokenizer.encode(clean, add_special_tokens=False).ids
        chunks: list[str] = []
        safe_window = max_tokens - 4
        stride = safe_window - 32

        for start in range(0, len(token_ids), stride):
            window_ids = token_ids[start : start + safe_window]
            chunk_str = self.rerank_tokenizer.decode(window_ids).strip()
            if not chunk_str:
                continue

            r_tok = self.count_rerank_tokens(chunk_str)
            e_tok = self.count_embed_tokens(chunk_str)
            assert r_tok <= max_tokens, f"Reranker cap breached: {r_tok} > {max_tokens}"
            assert e_tok <= settings.embedding_max_tokens, f"Embed cap breached: {e_tok} > {settings.embedding_max_tokens}"
            chunks.append(chunk_str)
            if start + safe_window >= len(token_ids):
                break
        return chunks

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [vec.tolist() for vec in self.embed_model.embed(texts)]

def compute_pipeline_hash() -> str:
    sig = f"naive_pymupdf_v0|max={settings.max_chunk_tokens}|emb={settings.embedding_model_id}|rr={settings.reranker_model_id}"
    return hashlib.sha256(sig.encode("utf-8")).hexdigest()
