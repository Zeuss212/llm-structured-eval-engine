import asyncio
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Response
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, ConfigDict, Field

from . import llm_client
from .schemas import EvaluationRequest, ModelAssessment, missing_dimension_ids
from .store import ReviewConflict, Store


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    action: Literal["approve", "reject"]
    reviewer: str = Field(min_length=1, max_length=80)
    reason: str = Field(min_length=1, max_length=1000)


class RecordedDecision(Decision):
    reviewed_at: datetime


class EvaluationRecord(BaseModel):
    id: str
    created_at: datetime
    status: Literal["insufficient_evidence", "pending_review", "approved", "rejected"]
    submission: EvaluationRequest
    missing_dimensions: list[str]
    assessment: ModelAssessment | None
    total_score: float | None
    mode: Literal["mock", "local", "injected"] | None = None
    attempts: list[llm_client.Attempt]
    review: RecordedDecision | None


def create_app(db_path: Path | None = None, *, max_concurrent: int = 8) -> FastAPI:
    store = Store(db_path or Path(os.getenv("EVAL_DB", "data/evaluations.sqlite3")))

    @asynccontextmanager
    async def lifespan(_app):
        _app.state.slots = asyncio.Semaphore(max_concurrent)
        await run_in_threadpool(store.initialize)
        yield

    api = FastAPI(title="Structured Evaluation Engine", version="1.0.0", lifespan=lifespan)

    @api.post("/api/v1/evaluate", status_code=201, response_model=EvaluationRecord)
    async def evaluate(submission: EvaluationRequest, response: Response):
        missing = missing_dimension_ids(submission)
        result = None
        if not missing:
            slots = api.state.slots
            try:
                await asyncio.wait_for(slots.acquire(), timeout=0.25)
            except TimeoutError:
                raise HTTPException(429, "Model slots are busy", headers={"Retry-After": "1"}) from None
            try:
                result = await llm_client.evaluate(submission)
            except llm_client.EvaluationUnavailable as exc:
                raise HTTPException(503, detail={
                    "reason": exc.reason,
                    "attempts": [item.model_dump() for item in exc.attempts],
                }) from exc
            finally:
                slots.release()
        record = EvaluationRecord(
            id=uuid4().hex,
            created_at=datetime.now(timezone.utc),
            status="insufficient_evidence" if missing else "pending_review",
            submission=submission,
            missing_dimensions=missing,
            assessment=result.assessment if result else None,
            total_score=result.total_score if result else None,
            mode=result.mode if result else None,
            attempts=result.attempts if result else [],
            review=None,
        )
        await run_in_threadpool(store.save, record.model_dump(mode="json"))
        response.headers["Location"] = f"/api/v1/evaluations/{record.id}"
        return record

    @api.get("/api/v1/evaluations/{record_id}", response_model=EvaluationRecord)
    def get_evaluation(record_id: str):
        try:
            return store.get(record_id)
        except KeyError:
            raise HTTPException(404, "Unknown evaluation ID") from None

    @api.post("/api/v1/evaluations/{record_id}/review", response_model=EvaluationRecord)
    def review(record_id: str, decision: Decision):
        audit = RecordedDecision(**decision.model_dump(), reviewed_at=datetime.now(timezone.utc))
        try:
            return store.review(record_id, audit.model_dump(mode="json"))
        except KeyError:
            raise HTTPException(404, "Unknown evaluation ID") from None
        except ReviewConflict as exc:
            raise HTTPException(409, f"Review conflicts with state {exc.args[0]}") from exc

    return api


app = create_app()
