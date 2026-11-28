import ast
import math
import operator
import re

MAX_EXPRESSION_LENGTH = 256
_OPERATIONS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def calculate(expression: str) -> float:
    if len(expression) > MAX_EXPRESSION_LENGTH or not re.fullmatch(r"[0-9+*/(). \t-]+", expression):
        raise ValueError("表达式仅支持数字、加减乘除和括号，且长度不得超过 256 个字符。")
    try:
        return _number(ast.parse(expression.strip(), mode="eval").body)
    except SyntaxError:
        raise ValueError("数学表达式格式无效。") from None
    except ZeroDivisionError:
        raise ValueError("除数不能为零。") from None


def _number(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        result = float(node.value)
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        operand = _number(node.operand)
        result = -operand if isinstance(node.op, ast.USub) else operand
    elif isinstance(node, ast.BinOp) and type(node.op) in _OPERATIONS:
        result = _OPERATIONS[type(node.op)](_number(node.left), _number(node.right))
    else:
        raise ValueError("数学表达式包含不支持的运算。")
    if not math.isfinite(result):
        raise ValueError("计算结果超出数值范围。")
    return result
