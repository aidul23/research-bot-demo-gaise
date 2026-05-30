"""
Safe calculator tool using AST-based evaluation.

Prevents code injection by only allowing whitelisted math operations.
Supports +, -, *, /, **, sqrt, log, and common math functions.
"""

import ast
import math
import operator
import time
from typing import Any, Callable, Dict, Union

from utils.logger import logger
from utils.validators import validate_calculator_expression

Number = Union[int, float]

# Safe binary operators
_BIN_OPS: Dict[type, Callable] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

# Safe functions available in expressions
_SAFE_FUNCTIONS: Dict[str, Callable] = {
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "abs": abs,
    "round": round,
    "pow": pow,
    "pi": lambda: math.pi,
    "e": lambda: math.e,
}


class SafeEvaluator(ast.NodeVisitor):
    """
    Evaluate math expressions safely via AST walking.

    Rejects any node types not explicitly whitelisted — no eval() or exec().
    """

    def visit(self, node: ast.AST) -> Number:
        if isinstance(node, ast.Expression):
            return self.visit(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)):
                return node.value
            raise ValueError(f"Unsupported constant type: {type(node.value)}")
        if isinstance(node, ast.BinOp):
            op_type = type(node.op)
            if op_type not in _BIN_OPS:
                raise ValueError(f"Unsupported operator: {op_type.__name__}")
            left = self.visit(node.left)
            right = self.visit(node.right)
            if op_type is ast.Div and right == 0:
                raise ZeroDivisionError("Division by zero")
            return _BIN_OPS[op_type](left, right)
        if isinstance(node, ast.UnaryOp):
            op_type = type(node.op)
            if op_type not in _BIN_OPS:
                raise ValueError(f"Unsupported unary operator: {op_type.__name__}")
            return _BIN_OPS[op_type](self.visit(node.operand))
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise ValueError("Only simple function calls are allowed")
            func_name = node.func.id
            if func_name not in _SAFE_FUNCTIONS:
                raise ValueError(f"Unknown function: {func_name}")
            args = [self.visit(arg) for arg in node.args]
            func = _SAFE_FUNCTIONS[func_name]
            # Constants like pi/e are zero-arg lambdas
            if func_name in ("pi", "e"):
                return func()
            return func(*args)
        if isinstance(node, ast.Name):
            if node.id in _SAFE_FUNCTIONS:
                val = _SAFE_FUNCTIONS[node.id]
                return val() if node.id in ("pi", "e") else val
            raise ValueError(f"Unknown name: {node.id}")
        raise ValueError(f"Unsupported expression element: {type(node).__name__}")


def _normalize_expression(expr: str) -> str:
    """Replace ^ with ** and strip whitespace."""
    return expr.replace("^", "**").strip()


def calculate(expression: str, validate: bool = True) -> Dict[str, Any]:
    """
    Safely evaluate a mathematical expression.

    Example: "25 * sqrt(144)" → 300

    Args:
        expression: Math expression string
        validate: Run input validation (Phase 3)
    """
    start = time.time()
    if validate:
        valid, msg = validate_calculator_expression(expression)
        if not valid:
            return {"error": msg, "success": False}
        expr = msg  # validator returns cleaned expression
    else:
        expr = _normalize_expression(expression)

    expr = _normalize_expression(expr)

    try:
        tree = ast.parse(expr, mode="eval")
        evaluator = SafeEvaluator()
        result = evaluator.visit(tree)
        # Clean up float display
        if isinstance(result, float) and result == int(result):
            result = int(result)

        latency = (time.time() - start) * 1000
        logger.tool_call("calculator", expression, str(result), latency, success=True)
        return {
            "expression": expr,
            "result": result,
            "success": True,
        }

    except ZeroDivisionError:
        return {"error": "Division by zero", "success": False}
    except SyntaxError:
        return {
            "error": "Invalid syntax — use operators like +, -, *, /, ** and functions like sqrt(), log()",
            "success": False,
        }
    except ValueError as e:
        return {"error": str(e), "success": False}
    except Exception as e:
        latency = (time.time() - start) * 1000
        logger.tool_call("calculator", expression, str(e), latency, success=False)
        return {"error": f"Could not evaluate expression: {e}", "success": False}


def calculator_tool_schema() -> Dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate a mathematical expression safely",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Math expression e.g. '25 * sqrt(144)'",
                    }
                },
                "required": ["expression"],
            },
        },
    }
