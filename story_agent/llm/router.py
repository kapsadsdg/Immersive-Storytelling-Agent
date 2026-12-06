"""Model Router (roadmap 3.1, 3.7): which provider and model serve each agent, and how failures are handled.

Configured by a JSON file (MODEL_ROUTES=path), so agents never need code changes to move to another model:

    {
      "default": "main",
      "routes": {
        "main":  {"provider": "anthropic", "model_env": "ANTHROPIC_MODEL", "timeout_s": 180,
                  "max_retries": 2, "prompt_cache": true},
        "light": {"provider": "anthropic", "model_env": "ANTHROPIC_LIGHT_MODEL", "effort": "low",
                  "timeout_s": 60, "capabilities": ["structured"], "fallback": "main"}
      },
      "agents": {"intent_interpreter": "light", "chronicler": "light"}
    }

Model names are never hard-coded: a route names a model directly ("model") or an environment variable
("model_env"); empty means the provider's configured default (ANTHROPIC_MODEL / OPENAI_MODEL).

Per call the router:
  * picks the route for the agent role (or the default route);
  * retries transient failures (timeout, rate limit, overload, 5xx, connection) with exponential backoff
    and jitter, honouring the provider's retry-after hint, up to the route's max_retries; prose that has
    already started streaming is never retried (the reader would see it twice);
  * then, if configured, tries the fallback route once. A fallback to another provider is refused unless
    the route sets "fallback_cross_provider": true, because prompts carry private story context;
  * reports route, model, attempts and fallback use to the turn metrics (never prompt text).
"""

from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable

from .base import (
    CACHE_BREAK,
    DeltaCallback,
    LLMClient,
    RETRYABLE_KINDS,
    LLMError,
    T,
    report_call_info,
    strip_cache_marker,
)

PROVIDERS = ("anthropic", "openai", "mock")
# After retries, these failures may move to the fallback route; others (auth, bad request, refusal, invalid
# output, budget) are configuration or content problems a fallback would only hide.
FALLBACK_KINDS = RETRYABLE_KINDS | {"not_found"}
CAPABILITIES = ("structured", "text", "stream", "prompt_cache")
MAX_BACKOFF_S = 30.0


@dataclass(frozen=True)
class Route:
    name: str
    provider: str
    model: str = ""
    base_url: str | None = None
    timeout_s: float | None = None
    max_retries: int = 2
    backoff_s: float = 1.0
    effort: str | None = None
    context_budget: int | None = None
    capabilities: frozenset[str] = field(default_factory=lambda: frozenset({"structured", "text", "stream"}))
    prompt_cache: bool = False
    fallback: str | None = None
    fallback_cross_provider: bool = False

    def supports(self, kind: str) -> bool:
        return kind in self.capabilities


class RouteConfigError(ValueError):
    """The routing file is invalid. Raised at start-up, never in the middle of a turn."""


def _route(name: str, raw: dict, default_models: dict[str, str]) -> Route:
    if not isinstance(raw, dict):
        raise RouteConfigError(f"Route {name!r} must be an object.")
    unknown = {k for k in raw if not k.startswith("_")} - {"provider", "model", "model_env", "base_url", "timeout_s", "max_retries", "backoff_s",
                          "effort", "context_budget", "capabilities", "prompt_cache", "fallback",
                          "fallback_cross_provider"}
    if unknown:
        raise RouteConfigError(f"Route {name!r} has unknown keys: {sorted(unknown)}")
    provider = str(raw.get("provider", "")).lower()
    if provider not in PROVIDERS:
        raise RouteConfigError(f"Route {name!r}: provider must be one of {PROVIDERS}.")
    model = str(raw.get("model", "")).strip()
    if not model and raw.get("model_env"):
        model = os.getenv(str(raw["model_env"]), "").strip()
    model = model or default_models.get(provider, "")
    caps = raw.get("capabilities", ["structured", "text", "stream"])
    if not isinstance(caps, list) or any(c not in CAPABILITIES for c in caps):
        raise RouteConfigError(f"Route {name!r}: capabilities must be a list from {CAPABILITIES}.")
    caps = set(caps)
    if raw.get("prompt_cache"):
        caps.add("prompt_cache")
    try:
        timeout = float(raw["timeout_s"]) if raw.get("timeout_s") else None
        retries = max(0, min(int(raw.get("max_retries", 2)), 6))
        backoff = max(0.0, min(float(raw.get("backoff_s", 1.0)), MAX_BACKOFF_S))
        budget = int(raw["context_budget"]) if raw.get("context_budget") else None
    except (TypeError, ValueError) as exc:
        raise RouteConfigError(f"Route {name!r}: {exc}") from exc
    return Route(name=name, provider=provider, model=model, base_url=raw.get("base_url") or None,
                 timeout_s=timeout, max_retries=retries, backoff_s=backoff, effort=raw.get("effort") or None,
                 context_budget=budget if budget and budget > 0 else None, capabilities=frozenset(caps),
                 prompt_cache=bool(raw.get("prompt_cache")), fallback=raw.get("fallback") or None,
                 fallback_cross_provider=bool(raw.get("fallback_cross_provider")))


@dataclass
class RouteTable:
    routes: dict[str, Route]
    agents: dict[str, str]
    default: str

    @classmethod
    def parse(cls, data: dict, default_models: dict[str, str], roles: tuple[str, ...]) -> "RouteTable":
        if not isinstance(data, dict) or not isinstance(data.get("routes"), dict) or not data["routes"]:
            raise RouteConfigError("The routing file needs a non-empty \"routes\" object.")
        routes = {name: _route(name, raw, default_models) for name, raw in data["routes"].items()
                  if not name.startswith("_")}
        default = data.get("default") or next(iter(routes))
        agents = {k: v for k, v in (data.get("agents") or {}).items() if not k.startswith("_")}
        if default not in routes:
            raise RouteConfigError(f"Default route {default!r} is not defined.")
        for role, name in agents.items():
            if role not in roles:
                raise RouteConfigError(f"Unknown agent {role!r} in \"agents\" (known: {', '.join(roles)}).")
            if name not in routes:
                raise RouteConfigError(f"Agent {role!r} uses undefined route {name!r}.")
        for route in routes.values():
            if route.fallback and route.fallback not in routes:
                raise RouteConfigError(f"Route {route.name!r} falls back to undefined route {route.fallback!r}.")
            if route.fallback == route.name:
                raise RouteConfigError(f"Route {route.name!r} cannot fall back to itself.")
        return cls(routes=routes, agents=agents, default=default)

    @classmethod
    def load(cls, path: Path, default_models: dict[str, str], roles: tuple[str, ...]) -> "RouteTable":
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RouteConfigError(f"Cannot read the routing file {path}: {exc}") from exc
        return cls.parse(data, default_models, roles)

    def for_role(self, role: str) -> Route:
        return self.routes[self.agents.get(role, self.default)]


ClientFactory = Callable[[Route], LLMClient]


def _cancellable_sleep(seconds: float) -> None:
    from ..telemetry import cancellable_sleep  # local import: telemetry imports llm.base only

    cancellable_sleep(seconds)


class ModelRouter(LLMClient):
    """An LLMClient that dispatches each call to the route configured for the calling agent."""

    name = "router"
    accepts_cache_marker = True

    def __init__(self, table: RouteTable, factory: ClientFactory, *, sleep: Callable[[float], None] | None = None,
                 rand: Callable[[], float] = random.random):
        self.table = table
        self._factory = factory
        self._clients: dict[str, LLMClient] = {}
        self._sleep = sleep or _cancellable_sleep
        self._rand = rand

    # ------------------------------------------------------------------ introspection

    def route_for(self, role: str) -> Route:
        return self.table.for_role(role)

    def model_for(self, role: str) -> str:
        route = self.route_for(role)
        return route.model or route.provider

    @property
    def model(self) -> str:
        return self.model_for("")

    def context_budgets(self) -> dict[str, int]:
        """Per-agent context budgets set by routes (used by the context renderer)."""
        roles = set(self.table.agents) | {""}
        return {role: self.route_for(role).context_budget for role in roles
                if role and self.route_for(role).context_budget}

    def client(self, route: Route) -> LLMClient:
        if route.name not in self._clients:
            self._clients[route.name] = self._factory(route)
        return self._clients[route.name]

    # ------------------------------------------------------------------ calls

    def structured(self, *, role: str, system: str, prompt: str, schema: type[T]) -> T:
        return self._call(role, "structured", prompt,
                          lambda c, p: c.structured(role=role, system=system, prompt=p, schema=schema))

    def text(self, *, role: str, system: str, prompt: str, on_delta: DeltaCallback | None = None) -> str:
        streamed = [False]

        def forward(delta: str) -> None:
            streamed[0] = True
            if on_delta:
                on_delta(delta)

        return self._call(role, "text", prompt,
                          lambda c, p: c.text(role=role, system=system, prompt=p, on_delta=forward),
                          started=lambda: streamed[0])

    @staticmethod
    def _prompt_for(client: LLMClient, route: Route, prompt: str) -> str:
        if CACHE_BREAK in prompt and not (client.accepts_cache_marker and route.prompt_cache):
            return strip_cache_marker(prompt)
        return prompt

    def _call(self, role: str, kind: str, prompt: str, invoke: Callable[[LLMClient, str], object], *,
              started: Callable[[], bool] = lambda: False):
        route = self.route_for(role)
        if not route.supports(kind) and route.fallback:
            route = self.table.routes[route.fallback]  # a capability gap is configuration, not a failure
        state = {"attempts": 0}
        try:
            return self._attempts(route, prompt, invoke, started, state, route.max_retries)
        except LLMError as primary:
            fb = self._fallback_route(route, primary, started())
            if fb is None:
                raise
            report_call_info(fallback=fb.name, fallback_reason=primary.kind)
            try:
                return self._attempts(fb, prompt, invoke, started, state, 0)
            except LLMError as secondary:
                raise LLMError(f"{primary} | fallback route {fb.name!r} failed too: {secondary}",
                               kind=secondary.kind, retry_after=secondary.retry_after) from secondary

    def _fallback_route(self, route: Route, error: LLMError, streamed: bool) -> Route | None:
        if not route.fallback or streamed or error.kind not in FALLBACK_KINDS:
            return None
        fb = self.table.routes[route.fallback]
        if fb.provider != route.provider and not route.fallback_cross_provider:
            return None  # prompts carry private story context: another provider needs explicit consent
        return fb

    def _attempts(self, route: Route, prompt: str, invoke, started, state: dict, retries: int):
        from ..telemetry import checkpoint  # local import: telemetry imports llm.base only

        for attempt in range(retries + 1):
            checkpoint()
            state["attempts"] += 1
            report_call_info(route=route.name, model=route.model or route.provider, attempts=state["attempts"])
            client = self.client(route)
            try:
                return invoke(client, self._prompt_for(client, route, prompt))
            except LLMError as exc:
                if not exc.retryable or attempt == retries or started():
                    raise
                self._sleep(self._delay(route, attempt, exc))
        raise AssertionError("unreachable")

    def _delay(self, route: Route, attempt: int, exc: LLMError) -> float:
        if exc.retry_after is not None:
            return min(max(exc.retry_after, 0.0), MAX_BACKOFF_S)
        step = route.backoff_s * (2 ** attempt)
        return min(step * (0.5 + self._rand() / 2), MAX_BACKOFF_S)  # jitter: 50-100% of the exponential step


def build_router(settings, *, routes_path: Path | None = None, sleep=None) -> ModelRouter:
    """Create the router from MODEL_ROUTES and Settings; provider clients are created on first use."""
    from ..config import ROLES  # local import: config does not import llm

    default_models = {"anthropic": settings.anthropic_model, "openai": settings.openai_model, "mock": "mock"}
    table = RouteTable.load(routes_path or settings.model_routes, default_models, ROLES)

    def factory(route: Route) -> LLMClient:
        if route.provider == "anthropic":
            from .anthropic_llm import AnthropicLLM

            efforts = dict(settings.efforts)
            if route.effort:
                efforts = {role: route.effort for role in efforts}
            return AnthropicLLM(route.model, efforts, settings.anthropic_refusal_fallback,
                                api_key=settings.anthropic_api_key,
                                base_url=route.base_url or settings.anthropic_base_url,
                                timeout=route.timeout_s, max_retries=0, prompt_cache=route.prompt_cache)
        if route.provider == "openai":
            from .openai_llm import OpenAILLM

            return OpenAILLM(route.model, route.base_url or settings.openai_base_url,
                             api_key=settings.openai_api_key, timeout=route.timeout_s, max_retries=0)
        from .mock_llm import MockLLM

        return MockLLM()

    return ModelRouter(table, factory, sleep=sleep)


def single_route_table(provider: str, model: str = "", **overrides) -> RouteTable:
    """A one-route table (tests and programmatic use)."""
    route = replace(Route(name="main", provider=provider, model=model), **overrides)
    return RouteTable(routes={"main": route}, agents={}, default="main")
