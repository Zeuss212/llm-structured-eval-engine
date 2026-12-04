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
