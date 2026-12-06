"""Claude backend using the official Anthropic SDK.

* Structured calls use ``messages.parse`` with a Pydantic ``output_format``
  (constrained decoding, so the JSON always matches the schema).
* Prose is streamed so the reader sees the story as it is written.
* Reasoning depth is set per agent role through ``output_config.effort``.
* Optional server-side refusal fallback (``fallbacks="default"``) re-runs a
  declined request on a fallback model inside the same API call.
* Optional prompt caching (``prompt_cache=True``): the role's system prompt and the
  story's stable prefix (world bible and cast, up to CACHE_BREAK) are marked with
  ``cache_control``; cache reads and writes are reported to the turn metrics.
* Errors are classified (timeout, rate_limit, overloaded, server, connection, auth,
  bad_request, refusal, ...) so the model router can decide whether to retry.
"""

from __future__ import annotations

import anthropic
import pydantic

from .base import (CACHE_BREAK, DeltaCallback, LLMClient, LLMError, T, kind_for_status, report_usage,
                   retry_after_seconds, strip_cache_marker)

FALLBACK_BETA = "server-side-fallback-2026-07-01"


def _report(message) -> None:
    usage = getattr(message, "usage", None)
    if usage is not None:
        report_usage(getattr(usage, "input_tokens", None), getattr(usage, "output_tokens", None),
                     cache_read_tokens=getattr(usage, "cache_read_input_tokens", None),
                     cache_write_tokens=getattr(usage, "cache_creation_input_tokens", None))


def _error(exc: Exception) -> LLMError:
    """Map an SDK exception to a classified LLMError (most specific class first)."""
    if isinstance(exc, anthropic.APITimeoutError):
        return LLMError(f"The Anthropic API timed out: {exc}", kind="timeout")
    if isinstance(exc, anthropic.APIConnectionError):
        return LLMError(f"Could not reach the Anthropic API: {exc}", kind="connection")
    if isinstance(exc, anthropic.APIStatusError):
        kind = kind_for_status(exc.status_code)
        return LLMError(f"Anthropic API error {exc.status_code}: {exc.message}", kind=kind,
                        retry_after=retry_after_seconds(exc))
    return LLMError(f"Anthropic API error: {exc}")


class AnthropicLLM(LLMClient):
    name = "anthropic"
    accepts_cache_marker = True

    def __init__(self, model: str, efforts: dict[str, str], refusal_fallback: bool = True, *,
                 api_key: str | None = None, base_url: str | None = None, http_client=None,
                 timeout: float | None = None, max_retries: int = 3, prompt_cache: bool = False):
        # api_key/base_url come from Settings (.env). When None, the SDK falls back to the
        # environment (ANTHROPIC_API_KEY or an `ant auth login` profile).
        # http_client is optional: inject one for proxies or for transport-level tests.
        # The model router passes max_retries=0 and retries itself, so every attempt is measured.
        options = {"timeout": timeout} if timeout else {}
        self.client = anthropic.Anthropic(api_key=api_key, base_url=base_url, max_retries=max_retries,
                                          http_client=http_client, **options)
        self.model = model
        self.efforts = efforts
        self.refusal_fallback = refusal_fallback
        self.prompt_cache = prompt_cache

    def _request(self, role: str, system: str, prompt: str, max_tokens: int) -> dict:
        if self.prompt_cache:
            cached = {"type": "ephemeral"}
            system_blocks: str | list = [{"type": "text", "text": system, "cache_control": cached}]
            if CACHE_BREAK in prompt:
                stable, dynamic = prompt.split(CACHE_BREAK, 1)
                content: str | list = [{"type": "text", "text": stable, "cache_control": cached},
                                       {"type": "text", "text": strip_cache_marker(dynamic)}]
            else:
                content = prompt
        else:
            system_blocks, content = system, strip_cache_marker(prompt)
        return {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": system_blocks,
            "messages": [{"role": "user", "content": content}],
            "output_config": {"effort": self.efforts.get(role, "medium")},
        }

    @staticmethod
    def _check_stop(response) -> None:
        if response.stop_reason == "refusal":
            details = getattr(response, "stop_details", None)
            category = getattr(details, "category", None) if details else None
            raise LLMError(f"The model declined this request (category: {category}).", kind="refusal")
        if response.stop_reason == "max_tokens":
            raise LLMError("The model ran out of output tokens before finishing.", kind="truncated")

    def structured(self, *, role: str, system: str, prompt: str, schema: type[T]) -> T:
        kwargs = self._request(role, system, prompt, max_tokens=16000)
        try:
            if self.refusal_fallback:
                response = self.client.beta.messages.parse(
                    **kwargs, output_format=schema, betas=[FALLBACK_BETA], fallbacks="default"
                )
            else:
                response = self.client.messages.parse(**kwargs, output_format=schema)
        except anthropic.APIError as exc:
            raise _error(exc) from exc
        except pydantic.ValidationError as exc:
            # The SDK parses before we can inspect stop_reason: an empty or cut-off reply
            # (refusal or max_tokens) surfaces here.
            raise LLMError(f"{role}: the model did not return usable structured output (it may have declined).",
                           kind="invalid_output") from exc

        _report(response)
        self._check_stop(response)
        parsed = response.parsed_output
        if parsed is None:
            raise LLMError(f"{role}: the model returned no structured output.", kind="invalid_output")
        return parsed

    def text(self, *, role: str, system: str, prompt: str, on_delta: DeltaCallback | None = None) -> str:
        kwargs = self._request(role, system, prompt, max_tokens=32000)
        if self.refusal_fallback:
            stream_ctx = self.client.beta.messages.stream(**kwargs, betas=[FALLBACK_BETA], fallbacks="default")
        else:
            stream_ctx = self.client.messages.stream(**kwargs)

        chunks: list[str] = []
        try:
            with stream_ctx as stream:
                for delta in stream.text_stream:
                    chunks.append(delta)
                    if on_delta:
                        on_delta(delta)
                final = stream.get_final_message()
        except anthropic.APIError as exc:
            raise _error(exc) from exc

        _report(final)
        self._check_stop(final)
        text = "".join(block.text for block in final.content if block.type == "text")
        return text or "".join(chunks)
