import ast
import json
import operator
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

class ExtractedOperand(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: str = Field(pattern=r"^[a-zA-Z_][a-zA-Z0-9_]*$")
    value: float
    chunk_id: int
    quote: str = ""

class StructuredFinancialOutput(BaseModel):
    model_config = ConfigDict(extra="ignore")
    answer_type: Literal["computed", "lookup", "qualitative", "abstain"]
    operands: list[ExtractedOperand] = Field(default_factory=list)
    expression: str | None = None
    unit: str = ""
    rounding_decimals: int | None = None
    prose_answer: str = ""

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}

_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

def eval_ast_expression(expr: str, variables: dict[str, float]) -> float | tuple[float, ...]:
    if not expr or len(expr) > 300:
        raise ValueError("Empty or oversized expression")
    tree = ast.parse(expr.strip(), mode="eval")

    def _eval(node: ast.AST) -> float | tuple[float, ...]:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Tuple):
            return tuple(float(_eval(elt)) for elt in node.elts)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id not in variables:
                raise ValueError(f"Unknown operand variable: {node.id}")
            return float(variables[node.id])
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            left = float(_eval(node.left))
            right = float(_eval(node.right))
            if isinstance(node.op, ast.Div) and abs(right) < 1e-12:
                raise ZeroDivisionError("Division by zero in financial formula")
            return float(_BIN_OPS[type(node.op)](left, right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return float(_UNARY_OPS[type(node.op)](float(_eval(node.operand))))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("abs", "round") and not node.keywords:
            args = [float(_eval(a)) for a in node.args]
            if node.func.id == "abs" and len(args) == 1:
                return abs(args[0])
            if node.func.id == "round" and len(args) in (1, 2):
                return round(args[0], int(args[1])) if len(args) == 2 else float(round(args[0]))
        raise ValueError(f"Disallowed AST node: {type(node).__name__}")

    return _eval(tree)

def _normalize_digits(s: str) -> str:
    return re.sub(r"[\$,\s]", "", s)

def _number_in_text(abs_val: float, text: str) -> bool:
    norm_txt = _normalize_digits(text)
    scaled_vals = [abs_val, abs_val * 1000.0, abs_val / 1000.0, abs_val * 1_000_000.0, abs_val / 1_000_000.0]
    candidates: set[str] = set()
    for sv in scaled_vals:
        if sv <= 0 and abs_val > 0:
            continue
        candidates.add(f"{sv:g}")
        candidates.add(f"{sv:.2f}".rstrip("0").rstrip("."))
        candidates.add(f"{sv:.1f}".rstrip("0").rstrip("."))
        if abs(sv - round(sv)) < 1e-6:
            candidates.add(str(int(round(sv))))
    if any(c and c in norm_txt for c in candidates):
        return True

    # Also check numeric tokens within 0.5% tolerance (handles table rounding like 22.8% -> 23)
    if abs_val > 0:
        for m in re.findall(r"\d+(?:\.\d+)?", norm_txt):
            try:
                tok_val = float(m)
                if tok_val > 0 and abs(tok_val - abs_val) / abs_val <= 0.005:
                    return True
            except ValueError:
                pass
    return False

def verify_operand_grounded(op: ExtractedOperand, chunk_map: dict[int, str]) -> bool:
    abs_val = abs(op.value)
    if abs_val == 0.0:
        return True
    if op.chunk_id in chunk_map and _number_in_text(abs_val, chunk_map[op.chunk_id]):
        return True
    for txt in chunk_map.values():
        if _number_in_text(abs_val, txt):
            return True
    return False

def parse_structured_json(raw_text: str) -> StructuredFinancialOutput | None:
    cleaned = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        brace_start = cleaned.find("{")
        brace_end = cleaned.rfind("}")
        if brace_start != -1 and brace_end > brace_start:
            cleaned = cleaned[brace_start : brace_end + 1]
    try:
        data = json.loads(cleaned)
        return StructuredFinancialOutput.model_validate(data)
    except Exception:
        return None

def format_verified_answer(parsed: StructuredFinancialOutput, chunk_map: dict[int, str]) -> tuple[str, dict]:
    meta = {"verified": False, "answer_type": parsed.answer_type, "computed_value": None, "error": None}

    if parsed.answer_type == "abstain":
        ans = parsed.prose_answer.strip() or "This information is not disclosed in the provided SEC filing excerpts."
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
            return "The required figures could not be verified in the provided excerpts (not disclosed).", meta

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

    if isinstance(val, tuple):
        dec = parsed.rounding_decimals if (parsed.rounding_decimals is not None and 0 <= parsed.rounding_decimals <= 6) else 2
        suffix = "%" if (parsed.unit or "").strip() in ("%", "percent") else ""
        parts = [f"{round(v, dec):.{dec}f}{suffix}" for v in val]
        meta["verified"] = True
        meta["computed_value"] = [round(v, 6) for v in val]
        detail = f" ({parsed.prose_answer.strip()})" if parsed.prose_answer.strip() else ""
        return f"{', '.join(parts)}{detail}", meta

    if parsed.rounding_decimals is not None and 0 <= parsed.rounding_decimals <= 6:
        val_fmt = f"{round(val, parsed.rounding_decimals):.{parsed.rounding_decimals}f}"
    else:
        val_fmt = f"{round(val, 4):g}" if abs(val - round(val)) > 1e-9 else str(int(round(val)))

    unit_low = (parsed.unit or "").strip().lower()
    if unit_low in ("%", "percent", "percents", "percentage"):
        headline = f"{val_fmt}%"
    elif "billion" in unit_low:
        headline = f"${val_fmt} billion"
    elif "million" in unit_low:
        headline = f"${val_fmt} million"
    elif "thousand" in unit_low:
        headline = f"${val_fmt} thousand"
    elif "usd" in unit_low or "$" in unit_low or "share" in unit_low:
        headline = f"${val_fmt}"
    elif "time" in unit_low:
        headline = f"{val_fmt} times"
    else:
        headline = val_fmt

    meta["verified"] = True
    meta["computed_value"] = round(val, 6)
    detail = f" ({parsed.prose_answer.strip()})" if parsed.prose_answer.strip() else ""
    return f"{headline}{detail}", meta
