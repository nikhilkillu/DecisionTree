"""End-to-end tests for the ReAct agent loop using the MockLLM."""

from __future__ import annotations

from typing import Sequence

from agent import Agent, MockLLM
from agent.llm import Message
from agent.tools import Tool, ToolRegistry, calculator


def test_agent_finishes_immediately_with_final_answer():
    llm = MockLLM(["Thought: trivial\nFinal Answer: 42"])
    agent = Agent(llm=llm, tools=ToolRegistry([calculator]), max_steps=4)
    result = agent.run("what is the meaning of life")
    assert result.succeeded
    assert result.answer == "42"
    assert result.stopped_reason == "final_answer"
    assert len(result.steps) == 1


def test_agent_uses_tool_then_finalizes():
    def script(messages: Sequence[Message]) -> str:
        last = messages[-1]["content"]
        if last.startswith("Observation:"):
            value = last.split(":", 1)[1].strip()
            return f"Thought: calculator returned {value}\nFinal Answer: {value}"
        return (
            "Thought: I will use calculator.\n"
            "Action: calculator\n"
            "Action Input: 2 + 2"
        )

    llm = MockLLM(script)
    agent = Agent(llm=llm, tools=ToolRegistry([calculator]), max_steps=4)
    result = agent.run("compute 2+2")

    assert result.succeeded
    assert result.answer == "4"
    assert len(result.steps) == 2
    first = result.steps[0]
    assert first.action == "calculator"
    assert first.action_input == "2 + 2"
    assert first.observation == "4"


def test_agent_handles_unknown_tool_via_observation():
    def script(messages: Sequence[Message]) -> str:
        last = messages[-1]["content"]
        if last.startswith("Observation:") and "ERROR: unknown tool" in last:
            return "Thought: tool missing, answer directly.\nFinal Answer: done"
        return (
            "Thought: try a fake tool.\n"
            "Action: not_a_tool\n"
            "Action Input: x"
        )

    llm = MockLLM(script)
    agent = Agent(llm=llm, tools=ToolRegistry([calculator]), max_steps=4)
    result = agent.run("trigger unknown tool")

    assert result.succeeded
    assert result.answer == "done"
    assert "unknown tool" in result.steps[0].observation


def test_agent_stops_at_max_steps_when_model_loops():
    # Model always asks for a tool, never finalizes.
    looping_reply = (
        "Thought: keep going.\nAction: calculator\nAction Input: 1 + 1"
    )
    llm = MockLLM([looping_reply])  # MockLLM repeats last reply when exhausted
    agent = Agent(llm=llm, tools=ToolRegistry([calculator]), max_steps=3)
    result = agent.run("loop forever")

    assert not result.succeeded
    assert result.stopped_reason == "max_steps"
    assert len(result.steps) == 3


def test_agent_recovers_from_parse_error():
    replies = [
        "I am ignoring the format completely.",
        "Thought: ok now I will comply.\nFinal Answer: recovered",
    ]
    llm = MockLLM(replies)
    agent = Agent(llm=llm, tools=ToolRegistry([calculator]), max_steps=4)
    result = agent.run("misbehave first")

    assert result.succeeded
    assert result.answer == "recovered"
    assert result.steps[0].observation == "ERROR: could not parse response"


def test_agent_tool_runtime_error_surfaces_as_observation():
    def boom(_: str) -> str:
        raise ValueError("nope")

    bad_tool = Tool(name="boom", description="raises", func=boom)

    def script(messages):
        last = messages[-1]["content"]
        if last.startswith("Observation:"):
            return f"Thought: saw error.\nFinal Answer: {last[len('Observation:'):].strip()}"
        return "Thought: try boom.\nAction: boom\nAction Input: x"

    llm = MockLLM(script)
    agent = Agent(llm=llm, tools=ToolRegistry([bad_tool]), max_steps=4)
    result = agent.run("trigger tool error")

    assert result.succeeded
    assert result.answer.startswith("ERROR: ValueError: nope")
