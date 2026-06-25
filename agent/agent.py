"""The core ReAct-style agent loop."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from .llm import BaseLLM, Message
from .prompts import render_system_prompt
from .tools import ToolRegistry, default_tools


# Matches optional "Thought:" + one of {Action/Action Input | Final Answer}.
# Use re.DOTALL so multi-line Final Answers are captured.
_ACTION_RE = re.compile(
    r"Action\s*:\s*(?P<action>[^\n]+?)\s*\n+\s*Action\s*Input\s*:\s*(?P<input>.*?)(?:\n\s*Observation\s*:|\Z)",
    re.DOTALL,
)
_FINAL_RE = re.compile(r"Final\s*Answer\s*:\s*(?P<answer>.*)\Z", re.DOTALL)


@dataclass
class AgentStep:
    """A single step in the agent's trace."""

    raw_response: str
    action: Optional[str] = None
    action_input: Optional[str] = None
    observation: Optional[str] = None
    final_answer: Optional[str] = None


@dataclass
class AgentResult:
    """Result of running the agent on a task."""

    answer: Optional[str]
    steps: List[AgentStep] = field(default_factory=list)
    stopped_reason: str = "final_answer"  # "final_answer" | "max_steps" | "parse_error"

    @property
    def succeeded(self) -> bool:
        return self.stopped_reason == "final_answer" and self.answer is not None


class AgentError(Exception):
    pass


class Agent:
    """A ReAct-style agent that loops over Thought / Action / Observation.

    Parameters
    ----------
    llm:
        The :class:`BaseLLM` backend that produces assistant messages.
    tools:
        A :class:`ToolRegistry`. Defaults to the built-in tool set.
    max_steps:
        Hard cap on iterations to avoid runaway loops.
    verbose:
        If True, prints each step to stdout. Useful from the CLI.
    """

    def __init__(
        self,
        llm: BaseLLM,
        tools: Optional[ToolRegistry] = None,
        max_steps: int = 8,
        verbose: bool = False,
    ) -> None:
        self.llm = llm
        self.tools = tools if tools is not None else default_tools()
        self.max_steps = max_steps
        self.verbose = verbose

    # -- public API ---------------------------------------------------------

    def run(self, task: str) -> AgentResult:
        messages: List[Message] = [
            {"role": "system", "content": render_system_prompt(self.tools.describe())},
            {"role": "user", "content": task},
        ]
        result = AgentResult(answer=None)

        for _ in range(self.max_steps):
            raw = self.llm.complete(messages).strip()
            step = AgentStep(raw_response=raw)
            self._log(f"\n--- LLM ---\n{raw}")

            final_match = _FINAL_RE.search(raw)
            action_match = _ACTION_RE.search(raw)

            # Prefer Final Answer only if it isn't followed by an Action block.
            if final_match and not action_match:
                step.final_answer = final_match.group("answer").strip()
                result.answer = step.final_answer
                result.steps.append(step)
                result.stopped_reason = "final_answer"
                self._log(f"--- Final ---\n{step.final_answer}")
                return result

            if action_match:
                action = action_match.group("action").strip()
                action_input = action_match.group("input").strip()
                step.action = action
                step.action_input = action_input

                tool_obj = self.tools.get(action)
                if tool_obj is None:
                    observation = (
                        f"ERROR: unknown tool {action!r}. "
                        f"Available tools: {', '.join(self.tools.names()) or '(none)'}"
                    )
                else:
                    observation = tool_obj(action_input)

                step.observation = observation
                result.steps.append(step)
                self._log(f"--- Tool {action} ---\n{observation}")

                messages.append({"role": "assistant", "content": raw})
                messages.append({"role": "user", "content": f"Observation: {observation}"})
                continue

            # Couldn't parse - nudge the model once, then bail if it persists.
            step.observation = "ERROR: could not parse response"
            result.steps.append(step)
            self._log("--- Parse error ---")
            messages.append({"role": "assistant", "content": raw})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Your last response did not match the required format. "
                        "Respond with either:\n"
                        "  Thought: ...\n  Action: <tool>\n  Action Input: <input>\n"
                        "OR\n"
                        "  Thought: ...\n  Final Answer: <answer>"
                    ),
                }
            )

        result.stopped_reason = "max_steps"
        return result

    # -- helpers ------------------------------------------------------------

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg)
