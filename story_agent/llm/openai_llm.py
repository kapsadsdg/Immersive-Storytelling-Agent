"""OpenAI backend, also usable with any OpenAI-compatible server (Ollama, vLLM, LM Studio).

Structured calls try strict JSON-schema decoding first. Servers that do not
support it fall back to JSON mode with the schema in the prompt, validated by
Pydantic with one repair attempt. Errors are classified for the model router.
"""

from __future__ import annotations

import json

import openai
from pydantic import ValidationError

from .base import DeltaCallback, LLMClient, LLMError, T, kind_for_status, report_usage, retry_after_seconds


def _report(completion) -> None:
    usage = getattr(completion, "usage", None)
    if usage is not None:
        details = getattr(usage, "prompt_tokens_details", None)
        report_usage(getattr(usage, "prompt_tokens", None), getattr(usage, "completion_tokens", None),
                     cache_read_tokens=getattr(details, "cached_tokens", None) if details is not None else None)


def _error(exc: Exception, provider: str = "OpenAI") -> LLMError:
    """Map an SDK exception to a classified LLMError (most specific class first)."""
    if isinstance(exc, openai.APITimeoutError):
        return LLMError(f"The {provider} API timed out: {exc}", kind="timeout")
    if isinstance(exc, openai.APIConnectionError):
        return LLMError(f"Could not reach the {provider} API: {exc}", kind="connection")
    if isinstance(exc, openai.APIStatusError):
        return LLMError(f"{provider} API error {exc.status_code}: {exc.message}", kind=kind_for_status(exc.status_code),
                        retry_after=retry_after_seconds(exc))
    return LLMError(f"{provider} API error: {exc}")


class OpenAILLM(LLMClient):
    name = "openai"

    def __init__(self, model: str, base_url: str | None = None, *, api_key: str | None = None, http_client=None,
                 timeout: float | None = None, max_retries: int = 3):
        # api_key comes from Settings (.env); when None the SDK reads OPENAI_API_KEY.
        # http_client is optional: inject one for proxies or for transport-level tests.
        # The model router passes max_retries=0 and retries itself, so every attempt is measured.
        options = {"timeout": timeout} if timeout else {}
        self.client = openai.OpenAI(api_key=api_key, base_url=base_url, max_retries=max_retries,
                                    http_client=http_client, **options)
        self.model = model
        self._strict_supported = True

    @staticmethod
    def _messages(system: str, prompt: str) -> list[dict]:
        return [{"role": "system", "content": system}, {"role": "user", "content": prompt}]

    def structured(self, *, role: str, system: str, prompt: str, schema: type[T]) -> T:
        if self._strict_supported:
            try:
                completion = self.client.chat.completions.parse(
                    model=self.model, messages=self._messages(system, prompt), response_format=schema
                )
                _report(completion)
                message = completion.choices[0].message
                if getattr(message, "refusal", None):
                    raise LLMError(f"The model declined this request: {message.refusal}", kind="refusal")
                if message.parsed is not None:
                    return message.parsed
            except openai.BadRequestError:
                # Typically a local server without json_schema support: use JSON mode from now on.
                self._strict_supported = False
            except (openai.LengthFinishReasonError, openai.ContentFilterFinishReasonError, ValidationError) as exc:
                kind = "truncated" if isinstance(exc, openai.LengthFinishReasonError) else (
                    "refusal" if isinstance(exc, openai.ContentFilterFinishReasonError) else "invalid_output")
                raise LLMError(f"{role}: the model did not return usable structured output ({type(exc).__name__}).",
                               kind=kind) from exc
            except openai.APIError as exc:
                raise _error(exc) from exc
        return self._json_mode(system, prompt, schema)

    def _json_mode(self, system: str, prompt: str, schema: type[T]) -> T:
        schema_text = json.dumps(schema.model_json_schema(), ensure_ascii=False)
        messages = self._messages(
            system + "\n\nReply with a single JSON object that matches this JSON schema exactly:\n" + schema_text,
            prompt,
        )
        last_error = ""
        for _ in range(2):
            try:
                completion = self.client.chat.completions.create(
                    model=self.model, messages=messages, response_format={"type": "json_object"}
                )
            except openai.APIError as exc:
                raise _error(exc, "OpenAI-compatible") from exc
            _report(completion)
            raw = completion.choices[0].message.content or ""
            try:
                return schema.model_validate_json(raw)
            except ValidationError as exc:
                last_error = str(exc)
                messages = messages + [
                    {"role": "assistant", "content": raw},
                    {"role": "user", "content": f"That JSON was invalid:\n{last_error}\nReturn corrected JSON only."},
                ]
        raise LLMError(f"Model did not return valid JSON for {schema.__name__}: {last_error[:300]}", kind="invalid_output")

    def text(self, *, role: str, system: str, prompt: str, on_delta: DeltaCallback | None = None) -> str:
        chunks: list[str] = []
        try:
            stream = self.client.chat.completions.create(
                model=self.model, messages=self._messages(system, prompt), stream=True
            )
            for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta.content or ""
                if delta:
                    chunks.append(delta)
                    if on_delta:
                        on_delta(delta)
        except openai.APIError as exc:
            raise _error(exc) from exc
        return "".join(chunks)
