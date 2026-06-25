"""Unit tests for built-in tools and the tool registry."""

from __future__ import annotations

import os
import tempfile

import pytest

from agent.tools import (
    Tool,
    ToolRegistry,
    calculator,
    current_time,
    default_tools,
    list_dir,
    read_file,
    tool,
)


def test_calculator_basic_arithmetic():
    assert calculator("2 + 3") == "5"
    assert calculator("3 * (4 + 5)") == "27"
    assert calculator("2 ** 10") == "1024"
    assert calculator("10 / 4") == "2.5"


def test_calculator_empty_input_returns_error():
    out = calculator("   ")
    assert out.startswith("ERROR")


def test_calculator_rejects_disallowed_expressions():
    out = calculator("__import__('os')")
    assert out.startswith("ERROR")


def test_current_time_iso_format():
    out = current_time("")
    # Loose check: ISO-8601 with year-month-day and a colon for time.
    assert out.count("-") >= 2 and "T" in out


def test_list_dir_lists_entries(tmp_path):
    (tmp_path / "a.txt").write_text("hi")
    (tmp_path / "b.txt").write_text("there")
    out = list_dir(str(tmp_path))
    assert "a.txt" in out and "b.txt" in out


def test_read_file_round_trip(tmp_path):
    p = tmp_path / "x.txt"
    p.write_text("hello world", encoding="utf-8")
    assert read_file(str(p)) == "hello world"


def test_read_file_truncates_long_files(tmp_path):
    p = tmp_path / "big.txt"
    p.write_text("a" * 5000, encoding="utf-8")
    out = read_file(str(p))
    assert out.endswith("[truncated]")
    assert len(out) <= 4000 + len("\n...[truncated]")


def test_tool_decorator_creates_tool():
    @tool(name="echo", description="echoes input")
    def echo(s: str) -> str:
        return s.upper()

    assert isinstance(echo, Tool)
    assert echo("hi") == "HI"


def test_tool_wraps_exceptions_as_observation_error():
    def boom(_: str) -> str:
        raise RuntimeError("bad")

    t = Tool(name="boom", description="raises", func=boom)
    out = t("anything")
    assert out.startswith("ERROR: RuntimeError: bad")


def test_registry_register_get_describe_contains():
    reg = ToolRegistry()
    reg.register(calculator)
    assert "calculator" in reg
    assert reg.get("calculator") is calculator
    assert reg.get("nope") is None
    desc = reg.describe()
    assert "calculator" in desc


def test_registry_rejects_duplicates():
    reg = default_tools()
    with pytest.raises(ValueError):
        reg.register(calculator)


def test_default_tools_has_expected_names():
    reg = default_tools()
    assert set(reg.names()) == {"calculator", "current_time", "list_dir", "read_file"}
