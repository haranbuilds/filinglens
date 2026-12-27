from evals.grader import compute_retrieval_metrics, grade_numeric_answer

def test_numeric_grader_units_and_scale():
    assert grade_numeric_answer("Total revenue was $5,005 million in FY22.", "$5005 million") is True
    assert grade_numeric_answer("Revenue reached $5.005 billion.", "$5,005 million") is True
    assert grade_numeric_answer("Revenue was $4,100 million.", "$5,005 million") is False

def test_numeric_grader_half_ulp_vs_one_percent():
    assert grade_numeric_answer("Operating margin was 0.24%.", "0.2%") is True
    assert grade_numeric_answer("Operating margin was 0.35%.", "0.2%") is False

def test_numeric_grader_accounting_negatives_and_abstention():
    assert grade_numeric_answer("Net loss was $(45.2) million.", "-$45.2 million") is True
    assert grade_numeric_answer("The provided excerpts do not disclose net loss.", "-$45.2 million") is False

def test_non_numeric_routes_to_none():
    assert grade_numeric_answer("Yes, the company restructured.", "Yes, management approved restructuring.") is None

def test_retrieval_recall_and_mrr_zero_indexed():
    retrieved = [("AMD_2022_10K", 10), ("AMD_2022_10K", 53), ("3M_2018_10K", 12)]
    gold = {("AMD_2022_10K", 53)}
    hit, mrr = compute_retrieval_metrics(retrieved, gold, k=5)
    assert hit is True
    assert mrr == 0.5
