"""Command-line interface for the agent.

Usage:
    python -m agent --task "What is 2+2?"
    python -m agent --backend openai --model gpt-4o-mini --task "..."
    python -m agent --backend anthropic --task "..."
    python -m agent --backend mock --task "..."            # offline demo

The "mock" backend runs a deterministic scripted agent that demonstrates
the calculator tool and produces a final answer without any API key.
This makes the CLI fully usable for smoke-testing without credentials.
"""

from __future__ import annotations

import argparse
import sys
from typing import List, Sequence

from .agent import Agent
from .llm import AnthropicLLM, BaseLLM, MockLLM, OpenAIChatLLM, Message
from .tools import default_tools


def _build_demo_mock(task: str) -> MockLLM:
    """Construct a tiny scripted MockLLM that demonstrates the loop.

    It tries to find a numeric arithmetic expression in the user task and,
    if found, uses the calculator tool, then returns a final answer. If
    no expression is detected, it answers directly. This makes the CLI
    useful for smoke-testing without API keys.
    """
    import re

    # Grab the longest run of arithmetic-expression characters that
    # contains at least one operator. This is intentionally loose - it is
    # only used by the offline demo, not for evaluation.
    candidates = re.findall(r"[-+*/%()0-9.\s]+", task)
    expression = ""
    for c in candidates:
        c = c.strip()
        if c and re.search(r"\d", c) and re.search(r"[-+*/%]", c):
            if len(c) > len(expression):
                expression = c
    if expression:

        def script(messages: Sequence[Message]) -> str:
            last = messages[-1]["content"]
            if last.startswith("Observation:"):
                value = last[len("Observation:") :].strip()
                return (
                    f"Thought: The calculator returned {value}.\n"
                    f"Final Answer: {value}"
                )
            return (
                f"Thought: The user asked me to evaluate {expression}. I will use the calculator tool.\n"
                f"Action: calculator\n"
                f"Action Input: {expression}"
            )

        return MockLLM(script)

    return MockLLM(
        [
            "Thought: This question does not require tools.\n"
            "Final Answer: (mock backend) I would need a real LLM to answer that."
        ]
    )


def _build_llm(backend: str, model: str | None, task: str) -> BaseLLM:
    if backend == "mock":
        return _build_demo_mock(task)
    if backend == "openai":
        kwargs = {"model": model} if model else {}
        return OpenAIChatLLM(**kwargs)
    if backend == "anthropic":
        kwargs = {"model": model} if model else {}
        return AnthropicLLM(**kwargs)
    raise SystemExit(f"unknown backend: {backend}")


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="agent",
        description="Run the ReAct agent on a single task.",
    )
    parser.add_argument("--task", required=True, help="The user task to solve.")
    parser.add_argument(
        "--backend",
        default="mock",
        choices=["mock", "openai", "anthropic"],
        help="Which LLM backend to use (default: mock - offline demo).",
    )
    parser.add_argument("--model", default=None, help="Model name for the chosen backend.")
    parser.add_argument("--max-steps", type=int, default=8, help="Maximum agent iterations.")
    parser.add_argument("--quiet", action="store_true", help="Suppress trace output.")
    args = parser.parse_args(argv)

    llm = _build_llm(args.backend, args.model, args.task)
    agent = Agent(llm=llm, tools=default_tools(), max_steps=args.max_steps, verbose=not args.quiet)
    result = agent.run(args.task)

    if not args.quiet:
        print()
    print("Answer:", result.answer if result.answer is not None else "(no answer)")
    if not result.succeeded:
        print(f"(stopped_reason={result.stopped_reason})", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
