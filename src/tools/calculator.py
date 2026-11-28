"""Safe arithmetic calculator tool."""

import ast
import operator
from typing import Any

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        return float(_BIN_OPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return float(_UNARY_OPS[type(node.op)](_eval_node(node.operand)))
    raise ValueError(f"Unsupported expression element: {type(node).__name__}")


def run_calculator(args: dict[str, Any], **_: Any) -> dict[str, Any]:
    """Safely evaluate an arithmetic expression."""
    expression = str(args.get("expression", "")).strip()
    if not expression:
        return {"error": "Missing 'expression' argument."}
    try:
        tree = ast.parse(expression, mode="eval")
        result = _eval_node(tree)
        if result.is_integer():
            return {"expression": expression, "result": int(result)}
        return {"expression": expression, "result": round(result, 6)}
    except Exception as exc:
        return {"expression": expression, "error": f"Calculation failed: {exc}"}
