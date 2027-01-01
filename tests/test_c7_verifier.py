import pytest
from app.verifier import (
    ExtractedOperand,
    StructuredFinancialOutput,
    eval_ast_expression,
    format_verified_answer,
    parse_structured_json,
)

def test_ast_evaluator_computes_financial_ratios_and_blocks_exploits():
    val = eval_ast_expression(
        "365 * ((ap_2019 + ap_2020) / 2) / (cogs_2020 + (inv_2020 - inv_2019))",
        {"ap_2019": 1587, "ap_2020": 1174, "cogs_2020": 7772, "inv_2020": 2438, "inv_2019": 2320},
    )
    assert round(val, 2) == 63.86

    with pytest.raises(ValueError, match="Disallowed AST node"):
        eval_ast_expression("__import__('os').system('echo pwned')", {})

    with pytest.raises(ZeroDivisionError):
        eval_ast_expression("rev / assets", {"rev": 100.0, "assets": 0.0})

def test_verifier_grounds_operands_and_rejects_hallucinated_numbers():
    chunks = {
        10: "[DOC=GENERALMILLS_2020_10K | SCALE=USD millions]\n| Net cash provided by operating activities | $ 3,676.2 |",
        11: "[DOC=GENERALMILLS_2020_10K | SCALE=USD millions]\n| Purchases of land, buildings, and equipment | (460.8) |",
    }
    good = StructuredFinancialOutput(
        answer_type="computed",
        operands=[
            ExtractedOperand(name="ocf", value=3676.2, chunk_id=10, quote="$ 3,676.2"),
            ExtractedOperand(name="capex", value=460.8, chunk_id=11, quote="(460.8)"),
        ],
        expression="ocf - capex",
        unit="USD millions",
        rounding_decimals=0,
        prose_answer="General Mills FY2020 FCF",
    )
    ans, meta = format_verified_answer(good, chunks)
    assert meta["verified"] is True
    assert ans.startswith("$3215 million")

    hallucinated = StructuredFinancialOutput(
        answer_type="lookup",
        operands=[ExtractedOperand(name="rev", value=99999.0, chunk_id=10, quote="$99,999")],
        unit="USD millions",
    )
    ans_bad, meta_bad = format_verified_answer(hallucinated, chunks)
    assert meta_bad["verified"] is False
    assert "not disclosed" in ans_bad.lower()

def test_parse_structured_json_handles_markdown_fences():
    raw = "```json\n{\"answer_type\": \"lookup\", \"operands\": [{\"name\": \"assets\", \"value\": 59268, \"chunk_id\": 5}], \"unit\": \"USD millions\"}\n```"
    parsed = parse_structured_json(raw)
    assert parsed is not None
    assert parsed.operands[0].value == 59268.0


def test_boeing_gross_margin_blocks_contradictory_llm_prose_math():
    from app.verifier import ExtractedOperand, StructuredFinancialOutput, format_verified_answer

    chunks = {501: "Total revenues | 66,608 | Cost of products | (53,969) | Cost of services | (9,109)"}
    parsed = StructuredFinancialOutput(
        answer_type="computed",
        operands=[
            ExtractedOperand(name="total_revenues", value=66608, chunk_id=501, quote="Total revenues 66,608"),
            ExtractedOperand(name="cost_of_products", value=53969, chunk_id=501, quote="Cost of products (53,969)"),
            ExtractedOperand(name="cost_of_services", value=9109, chunk_id=501, quote="Cost of services (9,109)"),
        ],
        expression="(total_revenues - (cost_of_products + cost_of_services)) / total_revenues * 100",
        unit="%",
        rounding_decimals=2,
        prose_answer="Boeing FY2022 gross margin is computed as ..., resulting in 5.34%.",
    )
    ans, meta = format_verified_answer(parsed, chunks)
    assert ans.startswith("5.30%")
    assert "5.34" not in ans, f"Hallucinated LLM prose number leaked into verified answer: {ans}"
    assert meta["cited_chunk_ids"] == [501, 501, 501]

def test_verifier_rejects_all_four_adversarial_bypasses():
    from app.verifier import ExtractedOperand, StructuredFinancialOutput, format_verified_answer
    chunks = {
        10: "[DOC=AAPL_10K | PAGE=31 | SCALE=USD millions]\nTotal net sales | $391,035 | Operating income | $123,216",
        11: "[DOC=AAPL_10K | PAGE=32 | SCALE=USD millions]\nResearch and development | $31,370",
    }
    # 1. Invented figure in a "qualitative" answer -> MUST REJECT
    q_invented = StructuredFinancialOutput(
        answer_type="qualitative",
        prose_answer="Apple reported $999,888 million in secret off-balance-sheet revenue in FY2025.",
    )
    _, m1 = format_verified_answer(q_invented, chunks)
    assert m1["verified"] is False and "ungrounded_qualitative_figure" in (m1["error"] or "")

    # 2. Bare constant "123456" as the formula -> MUST REJECT
    bare_const = StructuredFinancialOutput(
        answer_type="computed",
        operands=[ExtractedOperand(name="sales", value=391035, chunk_id=10)],
        expression="123456",
    )
    _, m2 = format_verified_answer(bare_const, chunks)
    assert m2["verified"] is False and "ast_error" in (m2["error"] or "")

    # 3. Number credited to chunk 10 when it actually lives in chunk 11 -> MUST REJECT
    wrong_chunk = StructuredFinancialOutput(
        answer_type="lookup",
        operands=[ExtractedOperand(name="rd", value=31370, chunk_id=10)],
    )
    _, m3 = format_verified_answer(wrong_chunk, chunks)
    assert m3["verified"] is False and "ungrounded_operand" in (m3["error"] or "")

    # 4. Random 3-digit substring ("910" or "216" inside "391,035" / "123,216") -> MUST REJECT
    substr_3digit = StructuredFinancialOutput(
        answer_type="lookup",
        operands=[ExtractedOperand(name="fake", value=910, chunk_id=10)],
    )
    _, m4 = format_verified_answer(substr_3digit, chunks)
    assert m4["verified"] is False, "3-digit substring inside larger number must not pass!"
