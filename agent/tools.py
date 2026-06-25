"""Tool registry and a handful of safe, built-in tools."""

from __future__ import annotations

import ast
import datetime as _dt
import operator as _op
import os
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional


@dataclass
class Tool:
    """A callable tool exposed to the agent.

    The ``func`` receives the raw ``Action Input`` string and returns a
    string Observation. Keeping the IO as plain strings keeps the agent
    transport-agnostic and easy to test.
    """

    name: str
    description: str
    func: Callable[[str], str]

    def __call__(self, action_input: str) -> str:
        try:
            return str(self.func(action_input))
        except Exception as exc:  # surface error to the model as observation
            return f"ERROR: {type(exc).__name__}: {exc}"


class ToolRegistry:
    """Holds tools by name and renders their descriptions for the prompt."""

    def __init__(self, tools: Optional[Iterable[Tool]] = None) -> None:
        self._tools: Dict[str, Tool] = {}
        for t in tools or ():
            self.register(t)

    def register(self, tool_obj: Tool) -> None:
        if tool_obj.name in self._tools:
            raise ValueError(f"Tool already registered: {tool_obj.name}")
        self._tools[tool_obj.name] = tool_obj

    def get(self, name: str) -> Optional[Tool]:
        return self._tools.get(name)

    def names(self) -> List[str]:
        return list(self._tools.keys())

    def describe(self) -> str:
        if not self._tools:
            return ""
        lines = []
        for t in self._tools.values():
            lines.append(f"- {t.name}: {t.description}")
        return "\n".join(lines)

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __iter__(self):
        return iter(self._tools.values())

    def __len__(self) -> int:
        return len(self._tools)


def tool(name: str, description: str) -> Callable[[Callable[[str], str]], Tool]:
    """Decorator that turns a ``(str) -> str`` function into a :class:`Tool`."""

    def decorator(fn: Callable[[str], str]) -> Tool:
        return Tool(name=name, description=description, func=fn)

    return decorator


# --- Safe expression evaluator for the calculator tool ---------------------

_ALLOWED_BINOPS = {
    ast.Add: _op.add,
    ast.Sub: _op.sub,
    ast.Mult: _op.mul,
    ast.Div: _op.truediv,
    ast.FloorDiv: _op.floordiv,
    ast.Mod: _op.mod,
    ast.Pow: _op.pow,
}
_ALLOWED_UNARYOPS = {ast.UAdd: _op.pos, ast.USub: _op.neg}


def _safe_eval(expr: str) -> float:
    """Safely evaluate a numeric expression. Supports + - * / // % ** and parens."""

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
            return _ALLOWED_BINOPS[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARYOPS:
            return _ALLOWED_UNARYOPS[type(node.op)](_eval(node.operand))
        raise ValueError(f"disallowed expression: {ast.dump(node)}")

    tree = ast.parse(expr, mode="eval")
    return _eval(tree)


# --- Built-in tools --------------------------------------------------------


@tool(
    name="calculator",
    description=(
        "Evaluate a numeric expression and return the result. "
        "Supports +, -, *, /, //, %, ** and parentheses. "
        "Action Input example: 3 * (4 + 5)"
    ),
)
def calculator(expression: str) -> str:
    expression = expression.strip()
    if not expression:
        return "ERROR: empty expression"
    result = _safe_eval(expression)
    if isinstance(result, float) and result.is_integer():
        result = int(result)
    return str(result)


@tool(
    name="current_time",
    description=(
        "Return the current UTC date/time in ISO-8601 format. "
        "Action Input is ignored; pass an empty string."
    ),
)
def current_time(_: str) -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


@tool(
    name="list_dir",
    description=(
        "List the entries of a directory. "
        "Action Input: a filesystem path (defaults to '.')."
    ),
)
def list_dir(path: str) -> str:
    path = (path or ".").strip() or "."
    entries = sorted(os.listdir(path))
    if not entries:
        return "(empty)"
    return "\n".join(entries)


@tool(
    name="read_file",
    description=(
        "Read a UTF-8 text file and return its contents (capped at 4000 chars). "
        "Action Input: the file path."
    ),
)
def read_file(path: str) -> str:
    path = path.strip()
    if not path:
        return "ERROR: empty path"
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        data = fh.read(4001)
    if len(data) > 4000:
        return data[:4000] + "\n...[truncated]"
    return data


def default_tools() -> ToolRegistry:
    """Return a registry pre-populated with the built-in tools."""
    return ToolRegistry([calculator, current_time, list_dir, read_file])
