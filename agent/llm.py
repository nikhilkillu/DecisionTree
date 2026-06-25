"""LLM backends for the agent.

Every backend implements :class:`BaseLLM` with a single ``complete``
method that takes a chat-style message list and returns the assistant's
next message as a string.

Three backends are provided:

* :class:`MockLLM` - a deterministic, offline backend you script with a
  list of replies. Ideal for unit tests and demos without API keys.
* :class:`OpenAIChatLLM` - uses the official ``openai`` SDK if installed.
* :class:`AnthropicLLM`  - uses the official ``anthropic`` SDK if installed.

Both real-LLM backends import their SDKs lazily so the package works
without them installed.
"""

from __future__ import annotations

import os
from typing import Callable, Dict, List, Optional, Sequence


Message = Dict[str, str]  # {"role": "system"|"user"|"assistant", "content": str}


class BaseLLM:
    """Interface every LLM backend implements."""

    def complete(self, messages: Sequence[Message]) -> str:  # pragma: no cover
        raise NotImplementedError


class MockLLM(BaseLLM):
    """Deterministic offline LLM driven by a scripted list of replies.

    Each call to :meth:`complete` returns the next reply in the list. If
    the script is exhausted, the last reply is repeated. You can also
    pass a callable ``script`` that receives the messages and returns the
    next reply, which is convenient for richer test fixtures.
    """

    def __init__(self, script):
        if callable(script):
            self._callable: Optional[Callable[[Sequence[Message]], str]] = script
            self._replies: List[str] = []
        else:
            self._callable = None
            self._replies = list(script)
            if not self._replies:
                raise ValueError("MockLLM requires at least one reply")
        self.calls: List[List[Message]] = []

    def complete(self, messages: Sequence[Message]) -> str:
        self.calls.append([dict(m) for m in messages])
        if self._callable is not None:
            return self._callable(messages)
        if len(self.calls) - 1 < len(self._replies):
            return self._replies[len(self.calls) - 1]
        return self._replies[-1]


class OpenAIChatLLM(BaseLLM):
    """Backend backed by the OpenAI Chat Completions API.

    The ``openai`` package is imported lazily so the agent package
    remains usable without it. Pass an API key via ``api_key`` or the
    ``OPENAI_API_KEY`` environment variable.
    """

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: Optional[str] = None,
        temperature: float = 0.0,
        **client_kwargs,
    ) -> None:
        try:
            from openai import OpenAI  # type: ignore
        except ImportError as exc:  # pragma: no cover - exercised only when SDK missing
            raise ImportError(
                "OpenAIChatLLM requires the 'openai' package. "
                "Install it with: pip install openai"
            ) from exc

        self._client = OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"), **client_kwargs)
        self.model = model
        self.temperature = temperature

    def complete(self, messages: Sequence[Message]) -> str:  # pragma: no cover - network
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=list(messages),
            temperature=self.temperature,
        )
        return resp.choices[0].message.content or ""


class AnthropicLLM(BaseLLM):
    """Backend backed by the Anthropic Messages API.

    The ``anthropic`` package is imported lazily. Pass an API key via
    ``api_key`` or the ``ANTHROPIC_API_KEY`` environment variable.
    """

    def __init__(
        self,
        model: str = "claude-3-5-sonnet-latest",
        api_key: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        **client_kwargs,
    ) -> None:
        try:
            import anthropic  # type: ignore
        except ImportError as exc:  # pragma: no cover - exercised only when SDK missing
            raise ImportError(
                "AnthropicLLM requires the 'anthropic' package. "
                "Install it with: pip install anthropic"
            ) from exc

        self._client = anthropic.Anthropic(
            api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"),
            **client_kwargs,
        )
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def complete(self, messages: Sequence[Message]) -> str:  # pragma: no cover - network
        system_chunks = [m["content"] for m in messages if m["role"] == "system"]
        chat = [
            {"role": m["role"], "content": m["content"]}
            for m in messages
            if m["role"] in ("user", "assistant")
        ]
        resp = self._client.messages.create(
            model=self.model,
            system="\n\n".join(system_chunks) if system_chunks else None,
            messages=chat,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        parts = [b.text for b in resp.content if getattr(b, "type", "") == "text"]
        return "".join(parts)
