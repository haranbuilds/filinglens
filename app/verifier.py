"""Deterministic Python AST arithmetic, strict token grounding, and unit-scale verifier."""

import ast
import json
import math
import operator
import re
from typing import Any, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

MAX_EXPR_LENGTH = 300
DIV_ZERO_EPSILON = 1e-12
REL_ROUNDING_TOLERANCE = 0.005
SCALE_FACTORS = (1.0, 1_000.0, 0.001, 1_000_000.0, 1e-6)
# Only standard financial formula constants allowed inside arithmetic expressions (blocks bare "123456")
ALLOWED_FORMULA_CONSTANTS = frozenset({0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 12.0, 52.0, 100.0, 360.0, 365.0, 1000.0, 1_000_000.0})

_CURRENCY_COMMA_RE = re.compile(r"(?<=\d),(?=\d{3}\b)")
_TOKEN_NUM_RE = re.compile(r"(?<![A-Za-z0-9_.\-])\d+(?:\.\d+)?(?![A-Za-z0-9_])")
_PROSE_CHECK_NUM_RE = re.compile(r"(?:\$\s*\d[\d,]*(?:\.\d+)?|\d[\d,]*(?:\.\d+)?\s*%|\b\d{1,3}(?:,\d{3})+(?:\.\d+)?\b|\b\d+\.\d+\b)")
_JSON_FENCE_RE = re.compile(r"\x60{3}(?:json)?\s*(\{.*?\})\s*\x60{3}", re.DOTALL)
_CHUNK_SCALE_RE = re.compile(r"SCALE=USD\s+(thousands|millions|billions)", re.IGNORECASE)
_SCALE_RANK = {"thousand": 1, "thousands": 1, "million": 2, "millions": 2, "billion": 3, "billions": 3, "trillion": 4, "trillions": 4}

_BIN_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

class ExtractedOperand(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: str = Field(pattern=r"^[a-zA-Z_][a-zA-Z0-9_]*$")
    value: float
    chunk_id: int
    quote: str = ""

    @field_validator("value")
    @classmethod
    def _must_be_finite(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("Operand value must be finite")
        return v

class StructuredFinancialOutput(BaseModel):
    model_config = ConfigDict(extra="ignore")
    answer_type: Literal["computed", "lookup", "qualitative", "abstain"]
    operands: list[ExtractedOperand] = Field(default_factory=list)
    expression: str | None = None
    unit: str = ""
    rounding_decimals: int | None = None
    prose_answer: str = ""

def eval_ast_expression(
    expr: str,
    variables: dict[str, float],
    *,
    require_all_variables: bool = False,
) -> float | tuple[float, ...]:
    """Evaluate pure arithmetic over named operands; blocks arbitrary constants when require_all_variables=True."""
    if not expr or len(expr) > MAX_EXPR_LENGTH:
        raise ValueError("Empty or oversized arithmetic expression")

    tree = ast.parse(expr.strip(), mode="eval")
    used_vars: set[str] = set()

    def _eval_scalar(node: ast.AST) -> float:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            val = float(node.value)
            if not math.isfinite(val):
                raise ValueError("Non-finite constant")
            if require_all_variables and abs(val) not in ALLOWED_FORMULA_CONSTANTS:
                raise ValueError(f"Unverified literal constant {val} in expression; extract as an operand instead")
            return val
        if isinstance(node, ast.Name):
            if node.id not in variables:
                raise ValueError(f"Unknown operand variable: {node.id}")
            used_vars.add(node.id)
            return float(variables[node.id])
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            left, right = _eval_scalar(node.left), _eval_scalar(node.right)
            if isinstance(node.op, ast.Div) and abs(right) < DIV_ZERO_EPSILON:
                raise ZeroDivisionError("Division by zero")
            out = float(_BIN_OPS[type(node.op)](left, right))
            if not math.isfinite(out):
                raise ValueError("Arithmetic overflow")
            return out
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return float(_UNARY_OPS[type(node.op)](_eval_scalar(node.operand)))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("abs", "round") and not node.keywords:
            args = [_eval_scalar(arg) for arg in node.args]
            if node.func.id == "abs" and len(args) == 1:
                return abs(args[0])
            if node.func.id == "round" and len(args) in (1, 2):
                return round(args[0], int(args[1])) if len(args) == 2 else float(round(args[0]))
        raise ValueError(f"Disallowed AST node: {type(node).__name__}")

    body = tree.body
    res: float | tuple[float, ...] = (
        tuple(_eval_scalar(elt) for elt in body.elts) if isinstance(body, ast.Tuple) else _eval_scalar(body)
    )
    if require_all_variables:
        if not used_vars:
            raise ValueError("Expression does not reference any verified operand")
        unused = set(variables.keys()) - used_vars
        if unused:
            raise ValueError(f"Unused operands declared: {sorted(unused)}")
    return res

def _extract_chunk_numbers(text: str) -> list[float]:
    """Extract discrete numeric tokens from text (stripping thousands commas, never matching inside digits)."""
    decomma = _CURRENCY_COMMA_RE.sub("", text.replace("$", " "))
    out: list[float] = []
    for tok in _TOKEN_NUM_RE.findall(decomma):
        try:
            out.append(float(tok))
        except ValueError:
            continue
    return out

def _number_in_text(abs_val: float, text: str) -> bool:
    """Check if abs_val (or a 10^3/10^6 unit-scaled equivalent) matches a discrete numeric token in text."""
    tokens = _extract_chunk_numbers(text)
    if not tokens:
        return False
    for factor in SCALE_FACTORS:
        sv = abs_val * factor
        if sv == 0.0:
            if any(t == 0.0 for t in tokens):
                return True
            continue
        for tok_val in tokens:
            if tok_val == 0.0:
                continue
            # Exact or printed half-ULP / 0.5% display-rounding match on discrete token (only at factor=1.0 for 0.5%)
            if abs(tok_val - sv) <= 1e-6:
                return True
            if factor == 1.0 and abs(tok_val - sv) / sv <= REL_ROUNDING_TOLERANCE:
                return True
    return False

def verify_operand_grounded(op: ExtractedOperand, chunk_map: dict[int, str]) -> bool:
    """Strictly verify operand magnitude exists in its attributed chunk_id (or XBRL ref chunk -1)."""
    if op.chunk_id not in chunk_map:
        return False
    abs_val = abs(op.value)
    return _number_in_text(abs_val, chunk_map[op.chunk_id])

def _verify_qualitative_numbers_grounded(prose: str, chunk_map: dict[int, str]) -> str | None:
    """Ensure currency, percentage, decimal, and multi-digit figures in qualitative prose exist in retrieved text."""
    all_text = "\n".join(chunk_map.values())
    for raw_m in _PROSE_CHECK_NUM_RE.findall(prose):
        clean = raw_m.replace("$", "").replace("%", "").replace(",", "").strip()
        try:
            val = abs(float(clean))
        except ValueError:
            continue
        if 1990 <= val <= 2035 and "." not in clean:
            continue
        if val == 0.0:
            continue
        if not _number_in_text(val, all_text):
            return f"ungrounded_qualitative_figure:{raw_m.strip()}"
    return None

def _detect_output_scale_rank(unit: str) -> int | None:
    u_low = (unit or "").lower()
    for word, rank in _SCALE_RANK.items():
        if word in u_low:
            return rank
    return None

def _detect_chunk_scale_rank(op: ExtractedOperand, chunk_map: dict[int, str]) -> int | None:
    txt = chunk_map.get(op.chunk_id, "")
    m = _CHUNK_SCALE_RE.search(txt[:250])
    return _SCALE_RANK.get(m.group(1).lower()) if m else None

def verify_unit_scale_consistency(
    parsed: StructuredFinancialOutput,
    chunk_map: dict[int, str],
    computed_val: float | tuple[float, ...],
) -> str | None:
    if isinstance(computed_val, tuple) or not parsed.operands:
        return None
    out_rank = _detect_output_scale_rank(parsed.unit)
    expr_str = (parsed.expression or "").replace(" ", "")
    has_scale_div = any(tok in expr_str for tok in ("/1000", "/1e3", "/1000000", "/1e6", "*0.001"))
    has_scale_mul = any(tok in expr_str for tok in ("*1000", "*1e3", "*1000000", "*1e6"))

    op_ranks = [r for r in (_detect_chunk_scale_rank(op, chunk_map) for op in parsed.operands) if r is not None]
    is_additive = ("+" in expr_str or "-" in expr_str) and "/" not in expr_str
    if is_additive and len(set(op_ranks)) > 1 and not (has_scale_div or has_scale_mul):
        return "mixed_chunk_scales_in_addition"
    if is_additive and len(parsed.operands) >= 2 and not (has_scale_div or has_scale_mul):
        vals = [abs(op.value) for op in parsed.operands if abs(op.value) > 0]
        if len(vals) >= 2 and (max(vals) / min(vals) >= 250.0) and out_rank in (3, 4):
            return "mixed_million_billion_operands"
    if out_rank is not None and op_ranks and all(r == op_ranks[0] for r in op_ranks):
        src_rank = op_ranks[0]
        if ((parsed.answer_type == "lookup") or is_additive) and out_rank > src_rank and not has_scale_div:
            return f"unconverted_scale:chunk_rank_{src_rank}_to_unit_rank_{out_rank}"
        if ((parsed.answer_type == "lookup") or is_additive) and out_rank < src_rank and not has_scale_mul:
            return f"unconverted_scale:chunk_rank_{src_rank}_to_unit_rank_{out_rank}"
    return None

def parse_structured_json(raw_text: str) -> StructuredFinancialOutput | None:
    cleaned = raw_text.strip()
    fence = _JSON_FENCE_RE.search(cleaned)
    if fence:
        cleaned = fence.group(1)
    else:
        b_start, b_end = cleaned.find("{"), cleaned.rfind("}")
        if b_start != -1 and b_end > b_start:
            cleaned = cleaned[b_start : b_end + 1]
    try:
        return StructuredFinancialOutput.model_validate(json.loads(cleaned))
    except (json.JSONDecodeError, ValidationError, TypeError):
        return None

def _build_deterministic_explanation(parsed: StructuredFinancialOutput) -> str:
    op_parts = [
        f"{op.name}={int(round(op.value)) if abs(op.value - round(op.value)) < 1e-9 else f'{op.value:g}'}"
        for op in parsed.operands
    ]
    ops_joined = ", ".join(op_parts)
    if parsed.answer_type == "computed" and parsed.expression:
        return f" (Computed from {parsed.expression}; {ops_joined})"
    return f" (Verified figure from filing: {ops_joined})"

def _format_scalar_with_unit(val: float, unit: str, rounding_decimals: int | None) -> str:
    if rounding_decimals is not None and 0 <= rounding_decimals <= 6:
        val_fmt = f"{round(val, rounding_decimals):.{rounding_decimals}f}"
    else:
        val_fmt = f"{round(val, 4):g}" if abs(val - round(val)) > 1e-9 else str(int(round(val)))
    unit_low = (unit or "").strip().lower()
    if unit_low in ("%", "percent", "percents", "percentage"):
        return f"{val_fmt}%"
    if "trillion" in unit_low:
        return f"${val_fmt} trillion"
    if "billion" in unit_low:
        return f"${val_fmt} billion"
    if "million" in unit_low:
        return f"${val_fmt} million"
    if "thousand" in unit_low:
        return f"${val_fmt} thousand"
    if "usd" in unit_low or "$" in unit_low or "share" in unit_low:
        return f"${val_fmt}"
    if "time" in unit_low:
        return f"{val_fmt} times"
    return val_fmt

def format_verified_answer(
    parsed: StructuredFinancialOutput,
    chunk_map: dict[int, str],
) -> tuple[str, dict[str, Any]]:
    meta: dict[str, Any] = {"verified": False, "answer_type": parsed.answer_type, "computed_value": None, "error": None}

    if parsed.answer_type == "abstain":
        ans = parsed.prose_answer.strip() or "This information is not disclosed in the provided SEC filing excerpts."
        if "not disclosed" not in ans.lower() and "no mention" not in ans.lower():
            ans = f"Not disclosed in the provided context. {ans}"
        meta["verified"] = True
        return ans, meta

    if parsed.answer_type == "qualitative":
        prose = parsed.prose_answer.strip()
        if not prose:
            return "Not disclosed in the provided context.", {**meta, "verified": True, "answer_type": "abstain"}
        q_err = _verify_qualitative_numbers_grounded(prose, chunk_map)
        if q_err is not None:
            meta["error"] = q_err
            return "The figures cited in the qualitative response could not be verified (not disclosed).", meta
        meta["verified"] = True
        return prose, meta

    if not parsed.operands:
        meta["error"] = "missing_operands"
        return "Not disclosed in the provided context.", meta

    for op in parsed.operands:
        if not verify_operand_grounded(op, chunk_map):
            meta["error"] = f"ungrounded_operand:{op.name}={op.value}@chunk_{op.chunk_id}"
            return "The required figures could not be verified in the attributed excerpt (not disclosed).", meta

    vars_map = {op.name: op.value for op in parsed.operands}
    try:
        if parsed.answer_type == "lookup" and not parsed.expression:
            if len(parsed.operands) != 1:
                raise ValueError("Lookup without expression must declare exactly 1 operand")
            val: float | tuple[float, ...] = float(parsed.operands[0].value)
        else:
            expr = parsed.expression or parsed.operands[0].name
            val = eval_ast_expression(expr, vars_map, require_all_variables=True)
    except Exception as exc:
        meta["error"] = f"ast_error:{exc}"
        return "Cannot be calculated from the provided excerpts (not disclosed).", meta

    scale_err = verify_unit_scale_consistency(parsed, chunk_map, val)
    if scale_err is not None:
        meta["error"] = f"unit_scale_error:{scale_err}"
        return "The required figures had inconsistent unit scales and could not be verified (not disclosed).", meta

    detail = _build_deterministic_explanation(parsed)
    meta["cited_chunk_ids"] = [op.chunk_id for op in parsed.operands if op.chunk_id >= 0]
    meta["highlight_terms"] = [op.quote.strip()[:48] for op in parsed.operands if op.quote and op.quote.strip()]

    if isinstance(val, tuple):
        dec = parsed.rounding_decimals if (parsed.rounding_decimals is not None and 0 <= parsed.rounding_decimals <= 6) else 2
        suffix = "%" if (parsed.unit or "").strip().lower() in ("%", "percent") else ""
        parts = [f"{round(v, dec):.{dec}f}{suffix}" for v in val]
        meta["verified"] = True
        meta["computed_value"] = [round(v, 6) for v in val]
        return f"{', '.join(parts)}{detail}", meta

    headline = _format_scalar_with_unit(val, parsed.unit, parsed.rounding_decimals)
    meta["verified"] = True
    meta["computed_value"] = round(val, 6)
    return f"{headline}{detail}", meta
