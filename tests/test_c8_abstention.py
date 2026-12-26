from app.abstention import check_pre_llm_abstention, enforce_post_verifier_gate

SAMPLE_DOCS = [
    ("BOEING_2022_10K", "Boeing", 2022, [2022, 2021, 2020], "10-K"),
    ("COSTCO_2021_10K", "Costco", 2021, [2021, 2020, 2019], "10-K"),
]
SAMPLE_ROWS = [(101, "BOEING_2022_10K", 54, "Boeing revenue...", 0.032)]

def test_pre_llm_gate_abstains_on_out_of_corpus_company_and_year():
    d_comp = check_pre_llm_abstention(
        "What was Meta Platforms' total advertising revenue in FY2022?",
        SAMPLE_DOCS,
        SAMPLE_ROWS,
    )
    assert d_comp.abstain is True
    assert "out_of_corpus_entity" in d_comp.reason
    assert "not disclosed" in d_comp.message.lower()

    d_year = check_pre_llm_abstention(
        "What was Boeing's total revenue in FY2026?",
        SAMPLE_DOCS,
        SAMPLE_ROWS,
    )
    assert d_year.abstain is True
    assert "out_of_corpus_period" in d_year.reason

def test_pre_llm_gate_allows_valid_in_corpus_and_fiscal_calendar_alias():
    # Ulta FY2023 vs fiscal 2022 (+/-1 buffer must pass!)
    docs = [("ULTABEAUTY_2023_10K", "Ulta Beauty", 2022, [2022, 2021, 2020], "10-K")]
    rows = [(202, "ULTABEAUTY_2023_10K", 1, "Ulta sales...", 0.031)]
    d_ok = check_pre_llm_abstention("What drove Ulta Beauty's inventory increase in FY2023?", docs, rows)
    assert d_ok.abstain is False

def test_post_verifier_gate_forces_abstention_on_unverified_output():
    ans, abstained = enforce_post_verifier_gate("999.9 million", {"verified": False, "error": "ungrounded_operand:rev"})
    assert abstained is True
    assert "not disclosed" in ans.lower()

    ans_ok, abstained_ok = enforce_post_verifier_gate("$59268 million", {"verified": True, "answer_type": "lookup"})
    assert abstained_ok is False
    assert ans_ok == "$59268 million"
