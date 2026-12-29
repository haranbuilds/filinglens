"""Deterministic Python AST arithmetic and chunk-grounding verifier for LLM outputs."""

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

_STRIP_CURRENCY_RE = re.compile(r"[\$,\s]")
_NUMERIC_TOKEN_RE = re.compile(r"\d+(?:\.\d+)?")
_JSON_FENCE_RE = re.compile(r"\x60{3}(?:json)?\s*(\{.*?\})\s*\x60{3}", re.DOTALL)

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
    """A single named numeric figure extracted from a retrieved filing chunk."""

    model_config = ConfigDict(extra="ignore")

    name: str = Field(pattern=r"^[a-zA-Z_][a-zA-Z0-9_]*$")
    value: float
    chunk_id: int
    quote: str = ""

    @field_validator("value")
    @classmethod
    def _must_be_finite(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("Operand value must be a finite number")
        return v


class StructuredFinancialOutput(BaseModel):
    """Structured JSON contract emitted by the LLM prior to deterministic verification."""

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
) -> float | tuple[float, ...]:
    """Safely evaluate a pure arithmetic expression over named operands without eval()."""
    if not expr or len(expr) > MAX_EXPR_LENGTH:
        raise ValueError("Empty or oversized arithmetic expression")

    tree = ast.parse(expr.strip(), mode="eval")

    def _eval_scalar(node: ast.AST) -> float:
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, (int, float))
            and not isinstance(node.value, bool)
        ):
            val = float(node.value)
            if not math.isfinite(val):
                raise ValueError("Non-finite constant in expression")
            return val

        if isinstance(node, ast.Name):
            if node.id not in variables:
                raise ValueError(f"Unknown operand variable: {node.id}")
            return float(variables[node.id])

        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            left = _eval_scalar(node.left)
            right = _eval_scalar(node.right)
            if isinstance(node.op, ast.Div) and abs(right) < DIV_ZERO_EPSILON:
                raise ZeroDivisionError("Division by zero in financial formula")
            out = float(_BIN_OPS[type(node.op)](left, right))
            if not math.isfinite(out):
                raise ValueError("Arithmetic overflow in expression")
            return out

        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return float(_UNARY_OPS[type(node.op)](_eval_scalar(node.operand)))

        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in ("abs", "round")
            and not node.keywords
        ):
            args = [_eval_scalar(arg) for arg in node.args]
            if node.func.id == "abs" and len(args) == 1:
                return abs(args[0])
            if node.func.id == "round" and len(args) in (1, 2):
                return round(args[0], int(args[1])) if len(args) == 2 else float(round(args[0]))

        raise ValueError(f"Disallowed AST node: {type(node).__name__}")

    body = tree.body
    if isinstance(body, ast.Tuple):
        return tuple(_eval_scalar(elt) for elt in body.elts)
    return _eval_scalar(body)


def _number_in_text(abs_val: float, text: str) -> bool:
    """Check whether abs_val (or a 10^3 / 10^6 unit-scaled equivalent) appears in text."""
    norm_txt = _STRIP_CURRENCY_RE.sub("", text)
    candidates: set[str] = set()

    for factor in SCALE_FACTORS:
        sv = abs_val * factor
        if sv <= 0 and abs_val > 0:
            continue
        candidates.add(f"{sv:g}")
        candidates.add(f"{sv:.2f}".rstrip("0").rstrip("."))
        candidates.add(f"{sv:.1f}".rstrip("0").rstrip("."))
        if abs(sv - round(sv)) < 1e-6:
            candidates.add(str(int(round(sv))))

    for cand in candidates:
        if not cand:
            continue
        # Non-digit boundary check on short numbers (<3 chars) so "5" never matches "2025"
        if len(cand) < 3:
            if re.search(r"(?:^|[^\d])" + re.escape(cand) + r"(?:$|[^\d])", norm_txt):
                return True
        elif cand in norm_txt:
            return True

    if abs_val > 0:
        for match in _NUMERIC_TOKEN_RE.findall(norm_txt):
            try:
                tok_val = float(match)
                if tok_val > 0 and abs(tok_val - abs_val) / abs_val <= REL_ROUNDING_TOLERANCE:
                    return True
            except ValueError:
                continue
    return False


def verify_operand_grounded(op: ExtractedOperand, chunk_map: dict[int, str]) -> bool:
    """Verify an extracted operand's magnitude exists in its cited chunk or sibling context."""
    abs_val = abs(op.value)
    if abs_val == 0.0:
        return True
    if op.chunk_id in chunk_map and _number_in_text(abs_val, chunk_map[op.chunk_id]):
        return True
    return any(_number_in_text(abs_val, txt) for txt in chunk_map.values())


def parse_structured_json(raw_text: str) -> StructuredFinancialOutput | None:
    """Parse LLM JSON output, tolerating optional markdown code fences."""
    cleaned = raw_text.strip()
    fence = _JSON_FENCE_RE.search(cleaned)
    if fence:
        cleaned = fence.group(1)
    else:
        brace_start = cleaned.find("{")
        brace_end = cleaned.rfind("}")
        if brace_start != -1 and brace_end > brace_start:
            cleaned = cleaned[brace_start : brace_end + 1]
    try:
        return StructuredFinancialOutput.model_validate(json.loads(cleaned))
    except (json.JSONDecodeError, ValidationError, TypeError):
        return None


def _build_deterministic_explanation(parsed: StructuredFinancialOutput) -> str:
    """Build numeric explanation strictly from verified operands and formula (never free-form LLM prose math)."""
    op_parts = []
    for op in parsed.operands:
        v_str = str(int(round(op.value))) if abs(op.value - round(op.value)) < 1e-9 else f"{op.value:g}"
        op_parts.append(f"{op.name}={v_str}")
    ops_joined = ", ".join(op_parts)
    if parsed.answer_type == "computed" and parsed.expression:
        return f" (Computed from {parsed.expression}; {ops_joined})"
    return f" (Verified figure from filing: {ops_joined})"


def _format_scalar_with_unit(
    val: float,
    unit: str,
    rounding_decimals: int | None,
) -> str:
    """Format a verified numeric scalar with standard financial units."""
    if rounding_decimals is not None and 0 <= rounding_decimals <= 6:
        val_fmt = f"{round(val, rounding_decimals):.{rounding_decimals}f}"
    else:
        val_fmt = f"{round(val, 4):g}" if abs(val - round(val)) > 1e-9 else str(int(round(val)))

    unit_low = (unit or "").strip().lower()
    if unit_low in ("%", "percent", "percents", "percentage"):
        return f"{val_fmt}%"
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
    """Validate operand grounding, execute AST math, and assemble final cited response."""
    meta: dict[str, Any] = {
        "verified": False,
        "answer_type": parsed.answer_type,
        "computed_value": None,
        "error": None,
    }

    if parsed.answer_type == "abstain":
        ans = (
            parsed.prose_answer.strip()
            or "This information is not disclosed in the provided SEC filing excerpts."
        )
        if "not disclosed" not in ans.lower() and "no mention" not in ans.lower():
            ans = f"Not disclosed in the provided context. {ans}"
        meta["verified"] = True
        return ans, meta

    if parsed.answer_type == "qualitative":
        meta["verified"] = True
        return parsed.prose_answer.strip() or "Not disclosed in the provided context.", meta

    if not parsed.operands:
        meta["error"] = "missing_operands"
        return parsed.prose_answer.strip() or "Not disclosed in the provided context.", meta

    for op in parsed.operands:
        if not verify_operand_grounded(op, chunk_map):
            meta["error"] = f"ungrounded_operand:{op.name}={op.value}"
            return (
                "The required figures could not be verified in the provided excerpts (not disclosed).",
                meta,
            )

    vars_map = {op.name: op.value for op in parsed.operands}
    try:
        if parsed.answer_type == "lookup" and not parsed.expression:
            val: float | tuple[float, ...] = float(parsed.operands[0].value)
        else:
            expr = parsed.expression or parsed.operands[0].name
            val = eval_ast_expression(expr, vars_map)
    except Exception as exc:
        meta["error"] = f"ast_error:{exc}"
        return parsed.prose_answer.strip() or "Cannot be calculated from the provided excerpts.", meta

    detail = _build_deterministic_explanation(parsed)
    meta["cited_chunk_ids"] = [op.chunk_id for op in parsed.operands if op.chunk_id >= 0]
    meta["highlight_terms"] = [op.quote.strip()[:48] for op in parsed.operands if op.quote and op.quote.strip()]

    if isinstance(val, tuple):
        dec = (
            parsed.rounding_decimals
            if (parsed.rounding_decimals is not None and 0 <= parsed.rounding_decimals <= 6)
            else 2
        )
        suffix = "%" if (parsed.unit or "").strip().lower() in ("%", "percent") else ""
        parts = [f"{round(v, dec):.{dec}f}{suffix}" for v in val]
        meta["verified"] = True
        meta["computed_value"] = [round(v, 6) for v in val]
        return f"{', '.join(parts)}{detail}", meta

    headline = _format_scalar_with_unit(val, parsed.unit, parsed.rounding_decimals)
    meta["verified"] = True
    meta["computed_value"] = round(val, 6)
    return f"{headline}{detail}", meta
