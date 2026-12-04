"""Contracts and deterministic validation for a synthetic evaluation request."""

from pathlib import PureWindowsPath
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator


Identifier = Annotated[str, StringConstraints(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")]
ShortText = Annotated[str, StringConstraints(min_length=1, max_length=500, pattern=r"\S")]
EventText = Annotated[str, StringConstraints(min_length=1, max_length=4000, pattern=r"\S")]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class SourceLocation(StrictModel):
    path: Annotated[str, StringConstraints(min_length=1, max_length=256)]
    start_line: int = Field(ge=1, le=1_000_000)
    end_line: int = Field(ge=1, le=1_000_000)

    @model_validator(mode="after")
    def valid_range(self):
        if self.end_line < self.start_line:
            raise ValueError("source end_line precedes start_line")
        path = PureWindowsPath(self.path)
        if path.anchor or ".." in path.parts:
            raise ValueError("source path must be relative and must not traverse directories")
        return self


class RubricDimension(StrictModel):
    id: Identifier
    weight: int = Field(ge=1, le=100)
    levels: list[ShortText] = Field(min_length=5, max_length=5)


class BehaviorEvent(StrictModel):
    id: Identifier
    dimension_id: Identifier
    text: EventText
    source: SourceLocation | None = None


class EvaluationRequest(StrictModel):
    rubric_version: Identifier
    dimensions: list[RubricDimension] = Field(min_length=1, max_length=12)
    events: list[BehaviorEvent] = Field(default_factory=list, max_length=200)

    @model_validator(mode="after")
    def valid_rubric_and_events(self):
        ids = [dimension.id for dimension in self.dimensions]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate rubric dimension ID")
        if sum(dimension.weight for dimension in self.dimensions) != 100:
            raise ValueError("rubric weights must sum to 100")
        event_ids = [event.id for event in self.events]
        if len(set(event_ids)) != len(event_ids):
            raise ValueError("duplicate event ID")
        if any(event.dimension_id not in ids for event in self.events):
            raise ValueError("event refers to an unknown rubric dimension")
        return self


class EvidenceAnchor(StrictModel):
    event_id: Identifier
    quote: ShortText
    source: SourceLocation | None = None


class DimensionAssessment(StrictModel):
    dimension_id: Identifier
    level: int = Field(ge=0, le=4)
    rationale: ShortText
    anchors: list[EvidenceAnchor] = Field(min_length=1, max_length=10)


class ModelAssessment(StrictModel):
    dimensions: list[DimensionAssessment] = Field(min_length=1, max_length=12)


def missing_dimension_ids(request: EvaluationRequest) -> list[str]:
    """Return rubric dimensions without observable events."""
    observed = {event.dimension_id for event in request.events}
    return [dimension.id for dimension in request.dimensions if dimension.id not in observed]


def validate_assessment(request: EvaluationRequest, assessment: ModelAssessment) -> float:
    """Check structural evidence references and compute the frozen rubric score."""
    missing = missing_dimension_ids(request)
    if missing:
        raise ValueError(f"missing evidence for dimensions: {', '.join(missing)}")

    rubric = {dimension.id: dimension for dimension in request.dimensions}
    assessed_ids = [dimension.dimension_id for dimension in assessment.dimensions]
    if len(assessed_ids) != len(set(assessed_ids)) or set(assessed_ids) != set(rubric):
        raise ValueError("assessment dimensions must match rubric dimensions exactly")

    events = {event.id: event for event in request.events}
    total = 0.0
    for dimension in assessment.dimensions:
        for anchor in dimension.anchors:
            event = events.get(anchor.event_id)
            if (
                event is None
                or event.dimension_id != dimension.dimension_id
                or anchor.quote not in event.text
                or (anchor.source is not None and anchor.source != event.source)
            ):
                raise ValueError(f"invalid anchor for dimension {dimension.dimension_id}")
        total += rubric[dimension.dimension_id].weight * dimension.level / 4
    return total
