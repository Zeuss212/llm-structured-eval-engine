"""Bounded model routing for a synthetic evaluation demonstration."""

import asyncio
import json
import os
from collections.abc import Awaitable, Callable
from typing import Protocol
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, ValidationError

from .context_builder import build_messages
from .schemas import EvaluationRequest, ModelAssessment, missing_dimension_ids, validate_assessment


class TransientProviderError(Exception):
    """A timeout, rate limit, or temporary server failure."""


class ModelNotFoundError(Exception):
    """The endpoint cannot serve the requested model."""


class TerminalProviderError(Exception):
    """An authentication, configuration, or malformed request failure."""


class Provider(Protocol):
    async def complete(self, messages: list[dict[str, str]]) -> str: ...


class Attempt(BaseModel):
    model_config = ConfigDict(extra="forbid")
    provider: str
    model_id: str | None = None
    outcome: str


class EvaluationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    assessment: ModelAssessment
    total_score: float
    attempts: list[Attempt]
    mode: str


class EvaluationUnavailable(Exception):
    def __init__(self, reason: str, attempts: list[Attempt] | None = None):
        self.reason = reason
        self.attempts = attempts or []
        super().__init__(reason)


class LocalChatProvider:
    """OpenAI-compatible local chat endpoint with strict loopback routing."""

    def __init__(
        self,
        model: str,
        endpoint: str = "http://127.0.0.1:11434/v1/chat/completions",
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        parsed = urlsplit(endpoint)
        if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("EVAL_ENDPOINT must use a loopback HTTP host")
        if (
            parsed.path != "/v1/chat/completions"
            or parsed.query or parsed.fragment or parsed.username or parsed.password
            or not parsed.port or not model.strip() or len(model) > 128
        ):
            raise ValueError("Invalid local endpoint or model")
        self.model = model
        self.endpoint = endpoint
        self.transport = transport

    async def complete(self, messages: list[dict[str, str]]) -> str:
        try:
            async with httpx.AsyncClient(timeout=10.0, trust_env=False, transport=self.transport) as client:
                response = await client.post(
                    self.endpoint,
                    json={"model": self.model, "messages": messages, "stream": False},
                )
        except httpx.RequestError as exc:
            raise TransientProviderError("local model unavailable") from exc
        if response.status_code in {408, 429} or 500 <= response.status_code < 600:
            raise TransientProviderError("local model temporary failure")
        if response.status_code == 404 and self._missing_model(response):
            raise ModelNotFoundError("requested local model not found")
        if response.is_error:
            raise TerminalProviderError("local model request rejected")
        try:
            content = response.json()["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise TransientProviderError("local model response malformed") from exc
        if not isinstance(content, str):
            raise TransientProviderError("local model response malformed")
        return content

    def _missing_model(self, response: httpx.Response) -> bool:
        try:
            payload = response.json()
        except ValueError:
            return False
        error = payload.get("error") if isinstance(payload, dict) else None
        if isinstance(error, dict):
            if error.get("code") == "model_not_found":
                return True
            error = error.get("message")
        return error == f"model '{self.model}' not found"


def _mock_assessment(request: EvaluationRequest) -> ModelAssessment:
    dimensions = []
    for dimension in request.dimensions:
        event = next(event for event in request.events if event.dimension_id == dimension.id)
        dimensions.append(
            {
                "dimension_id": dimension.id,
                "level": 2,
                "rationale": "Illustrative mock level; no model inference or educational judgement.",
                "anchors": [{
                    "event_id": event.id,
                    "quote": event.text.strip()[:500],
                    **({"source": event.source.model_dump()} if event.source else {}),
                }],
            }
        )
    return ModelAssessment.model_validate({"dimensions": dimensions})


async def evaluate(
    request: EvaluationRequest,
    *,
    primary: Provider | None = None,
    secondary: Provider | None = None,
    max_attempts: int = 6,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> EvaluationResult:
    """Score only grounded complete responses. All routes share one call budget."""
    if max_attempts < 1 or max_attempts > 8:
        raise ValueError("max_attempts must be between 1 and 8")
    if missing_dimension_ids(request):
        raise EvaluationUnavailable("missing_evidence")

    mode = os.getenv("EVAL_MODE", "mock").lower()
    if primary is None:
        if mode == "mock":
            assessment = _mock_assessment(request)
            score = validate_assessment(request, assessment)
            return EvaluationResult(
                assessment=assessment, total_score=score,
                attempts=[Attempt(provider="mock", outcome="success")], mode="mock",
            )
        if mode != "local":
            raise EvaluationUnavailable("configuration_error")
        endpoint = os.getenv("EVAL_ENDPOINT", "http://127.0.0.1:11434/v1/chat/completions")
        primary_model = os.getenv("EVAL_PRIMARY_MODEL", "")
        try:
            primary = LocalChatProvider(primary_model, endpoint)
        except ValueError as exc:
            raise EvaluationUnavailable("configuration_error") from exc
        secondary_model = os.getenv("EVAL_SECONDARY_MODEL", "")
        if secondary_model:
            try:
                secondary = LocalChatProvider(secondary_model, endpoint)
            except ValueError as exc:
                raise EvaluationUnavailable("configuration_error") from exc
    else:
        mode = "injected"

    attempts: list[Attempt] = []
    for provider_name, provider in (("primary", primary), ("secondary", secondary)):
        if provider is None:
            continue
        model_id = provider.model if isinstance(provider, LocalChatProvider) else None
        repair = None
        for provider_attempt in range(3):
            if len(attempts) >= max_attempts:
                raise EvaluationUnavailable("attempt_budget_exhausted", attempts)
            try:
                raw = await asyncio.wait_for(
                    provider.complete(build_messages(request, repair=repair)), timeout=10.0,
                )
            except ModelNotFoundError:
                attempts.append(Attempt(provider=provider_name, model_id=model_id, outcome="model_not_found"))
                break
            except TerminalProviderError as exc:
                attempts.append(Attempt(provider=provider_name, model_id=model_id, outcome="terminal_error"))
                raise EvaluationUnavailable("terminal_provider_error", attempts) from exc
            except (TransientProviderError, TimeoutError):
                attempts.append(Attempt(provider=provider_name, model_id=model_id, outcome="transient_error"))
                repair = None
            else:
                try:
                    assessment = ModelAssessment.model_validate(json.loads(raw))
                    score = validate_assessment(request, assessment)
                except (ValueError, ValidationError, TypeError) as exc:
                    attempts.append(Attempt(provider=provider_name, model_id=model_id, outcome="invalid_output"))
                    if isinstance(exc, ValidationError):
                        problem = exc.errors(include_input=False)[0]
                        # Unknown keys in a provider response can contain arbitrary text.
                        location = "response"
                        if problem["type"] != "extra_forbidden":
                            location = ".".join(str(part) for part in problem["loc"]) or location
                        repair = f"Repair JSON field {location} ({problem['type']}); use grounded event quotes."
                    elif isinstance(exc, json.JSONDecodeError):
                        repair = "Repair JSON syntax; return a single object matching the schema."
                    else:
                        repair = "Repair evidence anchors and rubric dimension coverage."
                else:
                    attempts.append(Attempt(provider=provider_name, model_id=model_id, outcome="success"))
                    return EvaluationResult(
                        assessment=assessment, total_score=score, attempts=attempts, mode=mode,
                    )
            if provider_attempt < 2 and repair is None and len(attempts) < max_attempts:
                await sleep(0.25 * (2**provider_attempt))
    raise EvaluationUnavailable("all_routes_failed", attempts)
