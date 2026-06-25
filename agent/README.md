# `agent` — a tiny ReAct-style tool-using AI agent

A small, dependency-light Python package that implements a ReAct-style
agent loop (Thought → Action → Observation → Final Answer). It is
designed to be easy to read, easy to test, and usable without any API
keys thanks to an offline `MockLLM` backend.

## Features

- ReAct loop with strict response parsing and graceful recovery on
  malformed responses.
- Pluggable LLM backends: `MockLLM` (offline, deterministic),
  `OpenAIChatLLM`, and `AnthropicLLM`. Real backends import their SDKs
  lazily so the package works without them installed.
- Tool registry with a `@tool` decorator for registering custom tools.
- Built-in tools: `calculator`, `current_time`, `list_dir`, `read_file`.
- CLI: `python -m agent --task "..."`.
- Full unit tests using the mock backend (no network or API keys).

## Quickstart

### Offline demo (no API key required)

```bash
python -m agent --task "What is 12 * 11?"
```

This uses the offline `mock` backend which detects an arithmetic
expression, invokes the `calculator` tool, and produces a final answer.

### With OpenAI

```bash
export OPENAI_API_KEY=sk-...
python -m agent --backend openai --model gpt-4o-mini --task "Summarize ..."
```

### With Anthropic

```bash
export ANTHROPIC_API_KEY=...
python -m agent --backend anthropic --model claude-3-5-sonnet-latest --task "..."
```

## Library usage

```python
from agent import Agent, MockLLM, default_tools, tool, ToolRegistry

@tool(name="greet", description="Greet someone. Input: a name.")
def greet(name: str) -> str:
    return f"Hello, {name.strip() or 'world'}!"

reg = default_tools()
reg.register(greet)

agent = Agent(llm=MockLLM(["Thought: easy\nFinal Answer: hi"]), tools=reg)
print(agent.run("anything").answer)
```

## Project layout

```
agent/
    __init__.py     # public API
    __main__.py     # `python -m agent` entry
    agent.py        # ReAct loop
    cli.py          # argparse CLI
    llm.py          # MockLLM / OpenAI / Anthropic backends
    prompts.py      # system prompt
    tools.py        # tool registry + built-in tools
tests/
    test_agent.py
    test_tools.py
    test_cli.py
```

## Run the tests

```bash
pip install pytest
pytest -q
```
