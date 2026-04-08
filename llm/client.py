"""
Thin wrapper around the Anthropic SDK.

Every LLM call in the system goes through LLMClient.complete().
This gives us a single interception point for mocking in tests —
no monkeypatching of the anthropic module is needed.

MockLLMClient (below) is used exclusively in tests.  It pops
pre-canned responses from a list, so each call is deterministic
and the list exhausting raises immediately rather than silently passing.
"""
import os
from typing import Protocol


class LLMClientProtocol(Protocol):
    def complete(
        self,
        system_prompt: str,
        messages: list[dict],
        max_tokens: int = 1024,
    ) -> str: ...


class LLMError(Exception):
    def __init__(self, message: str, retryable: bool = False):
        super().__init__(message)
        self.retryable = retryable


class LLMClient:
    def __init__(self, model: str, api_key: str | None = None):
        import anthropic
        self._model = model
        self._client = anthropic.Anthropic(
            api_key=api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        )

    def complete(
        self,
        system_prompt: str,
        messages: list[dict],
        max_tokens: int = 1024,
    ) -> str:
        try:
            response = self._client.messages.create(
                model=self._model,
                max_tokens=max_tokens,
                system=system_prompt,
                messages=messages,
            )
            return response.content[0].text
        except Exception as exc:
            raise LLMError(str(exc), retryable=False) from exc


class MockLLMClient:
    """
    Test double for LLMClient.

    Callers push expected responses before the test, and complete()
    pops them in order.  Exhausting the list raises AssertionError
    rather than silently returning empty strings.
    """

    def __init__(self, responses: list[str] | None = None):
        self._responses: list[str] = list(responses or [])
        self.calls: list[dict] = []  # records every call for assertions

    def push(self, *responses: str) -> None:
        self._responses.extend(responses)

    def complete(
        self,
        system_prompt: str,
        messages: list[dict],
        max_tokens: int = 1024,
    ) -> str:
        self.calls.append(
            {"system": system_prompt, "messages": messages, "max_tokens": max_tokens}
        )
        if not self._responses:
            raise AssertionError(
                "MockLLMClient ran out of responses. "
                "Did you push enough canned replies before the test?"
            )
        return self._responses.pop(0)
