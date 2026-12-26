from app.retriever import rrf_fuse, tokenize_financial

def test_rrf_fuse_k60_ordering_and_tiebreak():
    dense = [101, 102, 103]
    lexical = [103, 101, 204]
    fused = rrf_fuse([dense, lexical], k=60)
    ids = [cid for cid, _ in fused]
    # 101 has ranks (1, 2) => 1/61 + 1/62; 103 has ranks (3, 1) => 1/63 + 1/61 => 101 > 103
    assert ids[0] == 101
    assert ids[1] == 103
    assert set(ids) == {101, 102, 103, 204}

def test_financial_tokenizer_expands_years_and_ratios():
    toks = tokenize_financial("What is JnJ FY2022 FCF and COGS?", expand_query=True)
    assert "2022" in toks
    assert any(t.startswith("johnson") for t in toks)
    assert any(t.startswith("expenditur") or t.startswith("oper") for t in toks)
