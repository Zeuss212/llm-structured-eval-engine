import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app

SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "sample_behavior.json"


def sample():
    return json.loads(SAMPLE.read_text())


def decision(action="approve"):
    return {"action": action, "reviewer": "demo-reviewer", "reason": "Checked event excerpts."}


def test_review_is_atomic_and_survives_restart(tmp_path, monkeypatch):
    monkeypatch.setenv("EVAL_MODE", "mock")
    db = tmp_path / "records.db"
    with TestClient(create_app(db)) as client:
        response = client.post("/api/v1/evaluate", json=sample())
        assert response.status_code == 201, response.text
        record = response.json()
        assert record["mode"] == "mock"
        assert record["attempts"][0]["model_id"] is None
        assert record["status"] == "pending_review"
        assert record["total_score"] is not None
        url = response.headers["location"]
        with ThreadPoolExecutor(2) as pool:
            results = list(pool.map(
                lambda action: client.post(f"{url}/review", json=decision(action)),
                ["approve", "reject"],
            ))
        assert sorted(r.status_code for r in results) == [200, 409]
        final = next(r.json() for r in results if r.status_code == 200)
        assert final["review"]["reviewer"] == "demo-reviewer"
        assert final["status"] in {"approved", "rejected"}
    with TestClient(create_app(db)) as client:
        assert client.get(url).json() == final
        assert client.post(f"{url}/review", json=decision()).status_code == 409


def test_missing_evidence_has_no_score_and_cannot_be_approved(tmp_path):
    request = sample()
    request["events"] = []
    with TestClient(create_app(tmp_path / "records.db")) as client:
        response = client.post("/api/v1/evaluate", json=request)
        assert response.status_code == 201
        record = response.json()
        assert record["status"] == "insufficient_evidence"
        assert record["missing_dimensions"] == [d["id"] for d in request["dimensions"]]
        assert record["total_score"] is None
        assert record["attempts"] == []
        assert record["mode"] is None
        url = response.headers["location"]
        assert client.post(f"{url}/review", json=decision()).status_code == 409
        assert client.post(f"{url}/review", json=decision("reject")).status_code == 200


def test_unknown_id_and_invalid_request(tmp_path):
    with TestClient(create_app(tmp_path / "records.db")) as client:
        assert client.get("/api/v1/evaluations/missing").status_code == 404
        assert client.post("/api/v1/evaluations/missing/review", json=decision()).status_code == 404
        assert client.post("/api/v1/evaluate", json={}).status_code == 422


def test_busy_worker_returns_retryable_response(tmp_path, monkeypatch):
    import asyncio

    import httpx

    from app import llm_client

    async def run():
        api = create_app(tmp_path / "records.db", max_concurrent=1)
        entered, release = asyncio.Event(), asyncio.Event()
        original = llm_client.evaluate

        async def slow_evaluation(submission):
            entered.set()
            await release.wait()
            return await original(submission)

        monkeypatch.setenv("EVAL_MODE", "mock")
        monkeypatch.setattr(llm_client, "evaluate", slow_evaluation)
        async with api.router.lifespan_context(api), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api), base_url="http://test"
        ) as client:
            first = asyncio.create_task(client.post("/api/v1/evaluate", json=sample()))
            await asyncio.wait_for(entered.wait(), timeout=2)
            try:
                busy = await client.post("/api/v1/evaluate", json=sample())
                assert busy.status_code == 429
                assert busy.headers["retry-after"] == "1"
            finally:
                release.set()
            assert (await first).status_code == 201

    asyncio.run(run())


def test_provider_config_error_returns_diagnostic(tmp_path, monkeypatch):
    monkeypatch.setenv("EVAL_MODE", "invalid")
    with TestClient(create_app(tmp_path / "records.db")) as client:
        response = client.post("/api/v1/evaluate", json=sample())
        assert response.status_code == 503
        assert response.json()["detail"]["reason"] == "configuration_error"


def synthetic_assessment(fixture):
    return {"dimensions": [
        {
            "dimension_id": event["dimension_id"],
            "level": 2,
            "rationale": "Observed event.",
            "anchors": [{"event_id": event["id"], "quote": event["text"]}],
        }
        for event in fixture["events"]
    ]}


def test_local_fallback_model_ids_survive_restart(tmp_path, monkeypatch):
    import httpx

    db = tmp_path / "audit.db"
    fixture = sample()
    attempted_models = []
    response = synthetic_assessment(fixture)

    async def local_response(self, request):
        model = json.loads(request.content)["model"]
        attempted_models.append(model)
        content = "invalid" if model == "model-a" else json.dumps(response)
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", local_response)
    monkeypatch.setenv("EVAL_MODE", "local")
    monkeypatch.setenv("EVAL_PRIMARY_MODEL", "model-a")
    monkeypatch.setenv("EVAL_SECONDARY_MODEL", "model-b")
    with TestClient(create_app(db)) as api:
        created = api.post("/api/v1/evaluate", json=fixture)
        assert created.status_code == 201
        url = created.headers["location"]
        assert api.get(url).json() == created.json()
    monkeypatch.setenv("EVAL_MODE", "mock")
    with TestClient(create_app(db)) as api:
        saved = api.get(url).json()
    assert saved["mode"] == "local"
    assert attempted_models == ["model-a"] * 3 + ["model-b"]
    assert saved["attempts"] == [
        {"provider": "primary", "model_id": "model-a", "outcome": "invalid_output"}
    ] * 3 + [{"provider": "secondary", "model_id": "model-b", "outcome": "success"}]


def test_records_without_model_metadata_remain_reviewable(tmp_path):
    from app.store import Store

    db = tmp_path / "legacy.db"
    store = Store(db)
    store.initialize()
    fixture = sample()
    assessment = synthetic_assessment(fixture)
    record = {
        "id": "legacy", "created_at": "2026-01-01T00:00:00Z", "status": "pending_review",
        "submission": fixture, "missing_dimensions": [], "assessment": assessment,
        "total_score": 50.0, "attempts": [{"provider": "primary", "outcome": "success"}],
        "review": None,
    }
    store.save(record)
    with TestClient(create_app(db)) as api:
        url = "/api/v1/evaluations/legacy"
        saved = api.get(url).json()
        assert saved["mode"] is None
        assert saved["attempts"][0]["model_id"] is None
        assert api.post(f"{url}/review", json=decision()).json()["status"] == "approved"
