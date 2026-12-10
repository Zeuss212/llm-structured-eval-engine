import asyncio
import json

import pytest
import httpx

from app.llm_client import (
    EvaluationUnavailable,
    LocalChatProvider,
    TerminalProviderError,
    TransientProviderError,
    evaluate,
)
from app.schemas import EvaluationRequest


def request_with_events():
    return EvaluationRequest.model_validate(
        {
            "rubric_version": "demo-1",
            "dimensions": [
                {"id": "debugging", "weight": 60, "levels": ["None", "Low", "Some", "Good", "Excellent"]},
                {"id": "testing", "weight": 40, "levels": ["None", "Low", "Some", "Good", "Excellent"]},
            ],
            "events": [
                {"id": "evt-1", "dimension_id": "debugging", "text": "Inspected a failed assertion."},
                {"id": "evt-2", "dimension_id": "testing", "text": "Ran the boundary test."},
            ],
        }
    )


def response(quote="Inspected a failed assertion."):
    return json.dumps(
        {
            "dimensions": [
                {
                    "dimension_id": "debugging",
                    "level": 2,
                    "rationale": "The event shows one debugging step.",
                    "anchors": [{"event_id": "evt-1", "quote": quote}],
                },
                {
                    "dimension_id": "testing",
                    "level": 3,
                    "rationale": "The event shows a test run.",
                    "anchors": [{"event_id": "evt-2", "quote": "Ran the boundary test."}],
                },
            ]
        }
    )


class ScriptedProvider:
    def __init__(self, *steps):
        self.steps = iter(steps)
        self.messages = []

    async def complete(self, messages):
        self.messages.append(messages)
        step = next(self.steps)
        if isinstance(step, Exception):
            raise step
        return step


def run(coro):
    return asyncio.run(coro)


def test_default_mock_is_offline_and_labelled(monkeypatch):
    monkeypatch.delenv("EVAL_MODE", raising=False)
    result = run(evaluate(request_with_events()))
    assert result.total_score == 50.0
    assert result.mode == "mock"
    assert all("illustrative" in item.rationale.lower() for item in result.assessment.dimensions)


def test_transient_retry_uses_backoff_then_succeeds():
    provider = ScriptedProvider(TransientProviderError("timeout"), response())
    delays = []

    async def fake_sleep(seconds):
        delays.append(seconds)

    result = run(evaluate(request_with_events(), primary=provider, sleep=fake_sleep))
    assert result.total_score == 60.0
    assert delays == [0.25]
    assert [a.outcome for a in result.attempts] == ["transient_error", "success"]


def test_schema_failure_requests_one_repair():
    provider = ScriptedProvider("not json", response())
    result = run(evaluate(request_with_events(), primary=provider))
    assert [a.outcome for a in result.attempts] == ["invalid_output", "success"]
    assert "repair" in str(provider.messages[1]).lower()


def test_wrong_anchor_is_repaired_and_never_scored():
    provider = ScriptedProvider(response("fabricated evidence"), response())
    result = run(evaluate(request_with_events(), primary=provider))
    assert [a.outcome for a in result.attempts] == ["invalid_output", "success"]


def test_fallback_after_three_primary_transient_failures():
    primary = ScriptedProvider(
        TransientProviderError("timeout"),
        TransientProviderError("rate limit"),
        TransientProviderError("timeout"),
    )
    secondary = ScriptedProvider(response())
    result = run(evaluate(request_with_events(), primary=primary, secondary=secondary, sleep=lambda _: asyncio.sleep(0)))
    assert [a.provider for a in result.attempts] == ["primary", "primary", "primary", "secondary"]
    assert result.total_score == 60.0


def test_terminal_error_stops_without_retry_or_fallback():
    primary = ScriptedProvider(TerminalProviderError("auth"))
    secondary = ScriptedProvider(response())
    with pytest.raises(EvaluationUnavailable) as caught:
        run(evaluate(request_with_events(), primary=primary, secondary=secondary))
    assert len(primary.messages) == 1
    assert len(secondary.messages) == 0
    assert caught.value.attempts[0].outcome == "terminal_error"


def test_missing_dimension_evidence_never_calls_model():
    request = request_with_events().model_copy(update={"events": request_with_events().events[:1]})
    primary = ScriptedProvider(response())
    with pytest.raises(EvaluationUnavailable) as caught:
        run(evaluate(request, primary=primary))
    assert not primary.messages
    assert caught.value.reason == "missing_evidence"


def test_global_attempt_budget_caps_all_routes():
    primary = ScriptedProvider(*[TransientProviderError("timeout") for _ in range(5)])
    secondary = ScriptedProvider(*[TransientProviderError("timeout") for _ in range(5)])
    with pytest.raises(EvaluationUnavailable) as caught:
        run(evaluate(request_with_events(), primary=primary, secondary=secondary, max_attempts=3, sleep=lambda _: asyncio.sleep(0)))
    assert len(caught.value.attempts) == 3


def test_local_provider_rejects_external_url():
    with pytest.raises(ValueError, match="loopback"):
        LocalChatProvider("demo", "https://example.com/v1/chat/completions")


def test_provider_timeout_is_bounded_and_can_fall_back():
    primary = ScriptedProvider(TimeoutError(), TimeoutError(), TimeoutError())
    secondary = ScriptedProvider(response())
    result = run(evaluate(request_with_events(), primary=primary, secondary=secondary, sleep=lambda _: asyncio.sleep(0)))
    assert [a.outcome for a in result.attempts] == ["transient_error"] * 3 + ["success"]


def test_exponential_backoff_between_three_attempts():
    provider = ScriptedProvider(TransientProviderError("one"), TransientProviderError("two"), response())
    delays = []

    async def fake_sleep(seconds):
        delays.append(seconds)

    result = run(evaluate(request_with_events(), primary=provider, sleep=fake_sleep))
    assert result.total_score == 60.0
    assert delays == [0.25, 0.5]


def test_bad_local_configuration_is_explicit_failure(monkeypatch):
    monkeypatch.setenv("EVAL_MODE", "local")
    monkeypatch.setenv("EVAL_ENDPOINT", "http://person:secret@localhost:11434/v1/chat/completions")
    monkeypatch.setenv("EVAL_PRIMARY_MODEL", "demo")
    with pytest.raises(EvaluationUnavailable) as caught:
        run(evaluate(request_with_events()))
    assert caught.value.reason == "configuration_error"


def test_local_adapter_posts_chat_payload_and_reads_reply():
    captured = []

    def handler(request):
        captured.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": response()}}]})

    provider = LocalChatProvider("demo", transport=httpx.MockTransport(handler))
    result = run(evaluate(request_with_events(), primary=provider))
    assert result.total_score == 60.0
    assert captured[0]["model"] == "demo"
    assert result.attempts[0].model_id == captured[0]["model"]
    assert captured[0]["stream"] is False


def test_local_adapter_classifies_authentication_failure():
    provider = LocalChatProvider("demo", transport=httpx.MockTransport(lambda _: httpx.Response(401)))
    with pytest.raises(EvaluationUnavailable) as caught:
        run(evaluate(request_with_events(), primary=provider))
    assert caught.value.attempts[0].model_id == "demo"
    assert caught.value.attempts[0].outcome == "terminal_error"


def test_schema_repair_does_not_echo_an_untrusted_field_name():
    first = json.loads(response())
    first["untrusted_extra_field"] = "irrelevant"
    provider = ScriptedProvider(json.dumps(first), response())
    result = run(evaluate(request_with_events(), primary=provider))
    assert result.total_score == 60
    feedback = provider.messages[1][-1]["content"]
    assert "extra_forbidden" in feedback
    assert "untrusted_extra_field" not in feedback


@pytest.mark.parametrize("body", [
    {"error": {"code": "model_not_found"}},
    {"error": {"message": "model 'missing' not found"}},
])
def test_missing_local_model_switches_routes_without_retry(body):
    primary = LocalChatProvider("missing", transport=httpx.MockTransport(lambda _: httpx.Response(404, json=body)))
    secondary = LocalChatProvider("available", transport=httpx.MockTransport(
        lambda _: httpx.Response(200, json={"choices": [{"message": {"content": response()}}]}),
    ))
    result = run(evaluate(request_with_events(), primary=primary, secondary=secondary))
    assert [(a.model_id, a.outcome) for a in result.attempts] == [
        ("missing", "model_not_found"), ("available", "success"),
    ]


@pytest.mark.parametrize(("status", "body"), [
    (404, {"detail": "Not Found"}),
    (401, {"error": {"code": "model_not_found"}}),
    (400, {"error": {"message": "malformed request"}}),
])
def test_endpoint_and_auth_errors_stop_both_routes(status, body):
    primary = LocalChatProvider("missing", transport=httpx.MockTransport(lambda _: httpx.Response(status, json=body)))
    secondary = ScriptedProvider(response())
    with pytest.raises(EvaluationUnavailable) as caught:
        run(evaluate(request_with_events(), primary=primary, secondary=secondary))
    assert [(a.model_id, a.outcome) for a in caught.value.attempts] == [("missing", "terminal_error")]
    assert not secondary.messages
