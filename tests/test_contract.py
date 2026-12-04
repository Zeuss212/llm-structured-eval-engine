import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.context_builder import build_messages
from app.schemas import EvaluationRequest, ModelAssessment, missing_dimension_ids, validate_assessment


FIXTURE = Path(__file__).resolve().parents[1] / "examples" / "sample_behavior.json"


def sample_request():
    return EvaluationRequest.model_validate(json.loads(FIXTURE.read_text()))


def sample_assessment():
    return ModelAssessment.model_validate({
        "dimensions": [
            {"dimension_id": "reasoning", "level": 3, "rationale": "Explained the failing branch.",
             "anchors": [{"event_id": "evt-1", "quote": "identified empty input"}]},
            {"dimension_id": "testing", "level": 4, "rationale": "Added an edge case.",
             "anchors": [{"event_id": "evt-2", "quote": "empty list test"}]},
        ]
    })


def test_score_is_computed_from_frozen_weights_and_levels():
    assert validate_assessment(sample_request(), sample_assessment()) == 87.5


def test_missing_evidence_is_visible_to_caller():
    request = sample_request().model_copy(update={"events": [sample_request().events[0]]})
    assert missing_dimension_ids(request) == ["testing"]
    with pytest.raises(ValueError, match="missing evidence"):
        validate_assessment(request, sample_assessment())


@pytest.mark.parametrize("change", [
    {"event_id": "absent"},
    {"quote": "invented claim"},
    {"quote": "empty list test"},
])
def test_anchors_must_resolve_inside_the_correct_event(change):
    assessment = sample_assessment().model_dump()
    assessment["dimensions"][0]["anchors"][0].update(change)
    with pytest.raises(ValueError, match="anchor"):
        validate_assessment(sample_request(), ModelAssessment.model_validate(assessment))


def test_source_must_match_event_source():
    assessment = sample_assessment().model_dump()
    assessment["dimensions"][0]["anchors"][0]["source"] = {
        "path": "other.py", "start_line": 2, "end_line": 2
    }
    with pytest.raises(ValueError, match="anchor"):
        validate_assessment(sample_request(), ModelAssessment.model_validate(assessment))


def test_missing_or_duplicate_dimensions_are_rejected():
    assessment = sample_assessment().model_dump()
    assessment["dimensions"].pop()
    with pytest.raises(ValueError, match="dimension"):
        validate_assessment(sample_request(), ModelAssessment.model_validate(assessment))
    assessment["dimensions"].append(assessment["dimensions"][0])
    with pytest.raises(ValueError, match="dimension"):
        validate_assessment(sample_request(), ModelAssessment.model_validate(assessment))


def test_request_rejects_bad_weights_and_extra_fields():
    data = json.loads(FIXTURE.read_text())
    data["dimensions"][0]["weight"] = 49
    with pytest.raises(ValidationError):
        EvaluationRequest.model_validate(data)
    data["dimensions"][0]["weight"] = 50
    data["unexpected"] = "no"
    with pytest.raises(ValidationError):
        EvaluationRequest.model_validate(data)


def test_context_builder_includes_frozen_contract_and_repair_notice():
    messages = build_messages(sample_request(), repair="The event ID was unknown")
    assert messages[0]["role"] == "system"
    assert "untrusted" in messages[0]["content"].lower()
    assert "rubric_version" in messages[1]["content"]
    assert "The event ID was unknown" in messages[-1]["content"]


@pytest.mark.parametrize("path", ["C:\\Users\\demo\\file.py", "..\\secret.py", "/home/demo/a.py"])
def test_source_paths_are_portable_relative_references(path):
    data = sample_request().model_dump()
    data["events"][0]["source"]["path"] = path
    with pytest.raises(ValidationError):
        EvaluationRequest.model_validate(data)


def test_whitespace_is_not_an_evidence_quote():
    assessment = sample_assessment().model_dump()
    assessment["dimensions"][0]["anchors"][0]["quote"] = " "
    with pytest.raises(ValueError):
        validate_assessment(sample_request(), ModelAssessment.model_validate(assessment))
