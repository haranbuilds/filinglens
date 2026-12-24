import json
from pathlib import Path
import pytest
from pydantic import ValidationError
from app.chunker import DualTokenizerChunker
from app.main import QueryRequest

def test_split_has_zero_company_overlap():
    dev = json.loads(Path("evals/dev_ids.json").read_text("utf-8"))
    test = json.loads(Path("evals/test_ids.json").read_text("utf-8"))
    assert set(dev["companies"]).isdisjoint(set(test["companies"]))
    assert set(dev["question_ids"]).isdisjoint(set(test["question_ids"]))
    assert dev["count"] + test["count"] == 150

def test_query_request_forbids_gold_doc_name():
    with pytest.raises(ValidationError):
        QueryRequest.model_validate({"question": "What was AMD revenue?", "doc_id": "AMD_2022_10K"})

def test_chunker_enforces_384_reranker_and_512_embed_cap():
    chunker = DualTokenizerChunker()
    long_text = "Consolidated operating revenue increased to $5,005 million in fiscal 2022. " * 120
    chunks = chunker.chunk_page_naive(long_text)
    assert len(chunks) >= 2
    for ch in chunks:
        assert chunker.count_rerank_tokens(ch) <= 384
        assert chunker.count_embed_tokens(ch) <= 512
