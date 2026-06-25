"""Tests for the CLI's offline mock backend."""

from __future__ import annotations

import io
import sys

import pytest

from agent.cli import main


def test_cli_mock_arithmetic(capsys):
    rc = main(["--task", "what is 12 * 11?", "--backend", "mock", "--quiet"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Answer: 132" in out


def test_cli_mock_non_arithmetic(capsys):
    rc = main(["--task", "tell me a joke", "--backend", "mock", "--quiet"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Answer:" in out
    assert "(mock backend)" in out
