"""A small, dependency-light ReAct-style tool-using agent.

Public API:
    Agent          - the agent class (ReAct loop)
    AgentResult    - result object returned by Agent.run
    tool           - decorator to register a function as a tool
    Tool           - tool wrapper class
    ToolRegistry   - registry for tools
    MockLLM        - deterministic, offline LLM useful for tests/demos
    OpenAIChatLLM  - thin wrapper around the OpenAI chat completions API
    AnthropicLLM   - thin wrapper around the Anthropic messages API
    BaseLLM        - interface every backend implements

The package is intentionally small and has no required third-party
dependencies. Optional backends import their SDKs lazily.
"""

from .agent import Agent, AgentResult, AgentStep
from .llm import BaseLLM, MockLLM, OpenAIChatLLM, AnthropicLLM
from .tools import Tool, ToolRegistry, tool, default_tools

__all__ = [
    "Agent",
    "AgentResult",
    "AgentStep",
    "BaseLLM",
    "MockLLM",
    "OpenAIChatLLM",
    "AnthropicLLM",
    "Tool",
    "ToolRegistry",
    "tool",
    "default_tools",
]

__version__ = "0.1.0"
