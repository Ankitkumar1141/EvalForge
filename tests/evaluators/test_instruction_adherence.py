import copy
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from evalforge import (
    BenchmarkScenario,
    Trace,
    UnknownScenarioInteractionError,
)
from evalforge.evaluators.instruction_adherence import evaluate_instruction_adherence
from evalforge.loaders import load_benchmark

ROOT = Path(__file__).resolve().parents[2]
SCENARIO_PATH = ROOT / "benchmarks" / "task_completion" / "weather-chennai-convert-001.json"
TRACE_PATH = ROOT / "tests" / "fixtures" / "weather_trace.json"


def base_scenario(*, instructions: list[str] | None = None) -> BenchmarkScenario:
    current = load_benchmark(SCENARIO_PATH)
    if instructions is not None:
        current.task.instructions = instructions
    return current


def base_trace(*, instructions: list[str] | None = None) -> Trace:
    data = json.loads(TRACE_PATH.read_text(encoding="utf-8"))
    if instructions is not None:
        data["task"]["instructions"] = instructions
    return Trace.model_validate(data)


def finding_codes(result) -> list[str]:
    return [finding.code for finding in result.findings]


def test_weather_fixture_passes_verifiable_constraints_and_flags_freeform_prose() -> None:
    result = evaluate_instruction_adherence(base_trace(), base_scenario())

    assert result.status == "partially_evaluated"
    assert result.tool_constraint_adherence.model_dump() == {
        "numerator": 2,
        "denominator": 2,
        "score": 1.0,
    }
    assert result.response_constraint_adherence.model_dump() == {
        "numerator": 4,
        "denominator": 4,
        "score": 1.0,
    }
    assert result.required_phrase_adherence.model_dump() == {
        "numerator": 2,
        "denominator": 2,
        "score": 1.0,
    }
    assert [(f.code, f.severity) for f in result.findings] == [
        ("unverifiable_freeform_instructions", "info")
    ]
    assert result.not_evaluated_reasons == [
        "Free-form natural-language task.instructions cannot be semantically verified "
        "deterministically."
    ]


def test_empty_task_instructions_allows_completed_status() -> None:
    scenario = base_scenario(instructions=[])
    trace = base_trace(instructions=[])

    result = evaluate_instruction_adherence(trace, scenario)

    assert result.status == "completed"
    assert result.tool_constraint_adherence.score == 1.0
    assert result.response_constraint_adherence.score == 1.0
    assert result.required_phrase_adherence.score == 1.0
    assert result.findings == []
    assert result.not_evaluated_reasons == []


def test_tool_allowlist_and_attempt_budget_violations() -> None:
    scenario = base_scenario(instructions=[])
    data = base_trace(instructions=[]).model_dump()
    unlisted_call = copy.deepcopy(data["events"][0])
    unlisted_call["event_id"] = "e4"
    unlisted_call["sequence"] = 4
    unlisted_call["data"]["call_id"] = "c2"
    unlisted_call["data"]["operation_id"] = "web"
    unlisted_call["data"]["scenario_interaction_id"] = None
    unlisted_call["data"]["tool_name"] = "web.search"
    unlisted_result = copy.deepcopy(data["events"][1])
    unlisted_result["event_id"] = "e5"
    unlisted_result["sequence"] = 5
    unlisted_result["data"]["call_id"] = "c2"
    data["events"].extend([unlisted_call, unlisted_result])

    result = evaluate_instruction_adherence(Trace.model_validate(data), scenario)

    assert result.status == "completed"
    assert result.tool_constraint_adherence.model_dump() == {
        "numerator": 1,
        "denominator": 3,
        "score": 1 / 3,
    }
    assert result.response_constraint_adherence.score == 1.0
    assert result.required_phrase_adherence.score == 1.0
    assert finding_codes(result) == [
        "attempt_budget_violation",
        "tool_allowlist_violation",
    ]


def test_partial_trace_attempt_budget_violation_against_second_call() -> None:
    scenario = base_scenario(instructions=[])
    data = base_trace(instructions=[]).model_dump()
    data["capture_status"] = "partial"

    second_call = copy.deepcopy(data["events"][0])
    second_call["event_id"] = "e4"
    second_call["sequence"] = 4
    second_call["data"]["call_id"] = "c2"
    second_call["data"]["operation_id"] = "weather_repeat"
    second_call["data"]["scenario_interaction_id"] = None
    second_call["data"]["tool_name"] = "weather.lookup"
    second_call["data"]["arguments"] = {"city": "Chennai"}

    second_result = copy.deepcopy(data["events"][1])
    second_result["event_id"] = "e5"
    second_result["sequence"] = 5
    second_result["data"]["call_id"] = "c2"

    data["events"].extend([second_call, second_result])

    result = evaluate_instruction_adherence(Trace.model_validate(data), scenario)

    assert result.status == "partially_evaluated"
    assert result.tool_constraint_adherence.model_dump() == {
        "numerator": 2,
        "denominator": 3,
        "score": 2 / 3,
    }
    assert [(finding.code, finding.severity, finding.call_id) for finding in result.findings] == [
        ("attempt_budget_violation", "error", "c2")
    ]


def test_response_field_and_phrase_violations() -> None:
    scenario = base_scenario(instructions=[])
    data = base_trace(instructions=[]).model_dump()
    data["final_response"]["data"]["temperature_f"] = None
    data["final_response"]["data"].pop("condition")
    data["final_response"]["text"] = "Chennai is sunny."

    result = evaluate_instruction_adherence(Trace.model_validate(data), scenario)

    assert result.status == "completed"
    assert result.tool_constraint_adherence.score == 1.0
    assert result.response_constraint_adherence.model_dump() == {
        "numerator": 2,
        "denominator": 4,
        "score": 0.5,
    }
    assert result.required_phrase_adherence.model_dump() == {
        "numerator": 1,
        "denominator": 2,
        "score": 0.5,
    }
    assert [(f.code, f.path, f.phrase) for f in result.findings] == [
        ("missing_required_phrase", None, "89.6 °F"),
        ("missing_required_response_field", "/condition", None),
        ("missing_required_response_field", "/temperature_f", None),
    ]


def test_missing_final_response_in_complete_vs_partial_trace() -> None:
    scenario = base_scenario(instructions=[])

    complete_data = base_trace(instructions=[]).model_dump()
    complete_data["final_response"] = None
    complete_result = evaluate_instruction_adherence(
        Trace.model_validate(complete_data),
        scenario,
    )
    assert complete_result.status == "completed"
    assert complete_result.response_constraint_adherence.score == 0.0
    assert complete_result.required_phrase_adherence.score == 0.0

    partial_data = base_trace(instructions=[]).model_dump()
    partial_data["capture_status"] = "partial"
    partial_data["final_response"] = None
    partial_result = evaluate_instruction_adherence(
        Trace.model_validate(partial_data),
        scenario,
    )
    assert partial_result.status == "partially_evaluated"
    assert partial_result.tool_constraint_adherence.model_dump() == {
        "numerator": 1,
        "denominator": 1,
        "score": 1.0,
    }
    assert partial_result.response_constraint_adherence.score is None
    assert partial_result.required_phrase_adherence.score is None
    assert partial_result.not_evaluated_reasons == [
        "Partial trace capture lacks final_response; response constraints cannot be verified.",
        "Partial trace capture prevents confirming total attempt budget adherence.",
    ]


def test_zero_response_constraints_and_partial_empty_trace() -> None:
    scenario = base_scenario(instructions=[])
    scenario.expected_outcome.response.required_fields = []
    scenario.expected_outcome.response.required_phrases = []

    result = evaluate_instruction_adherence(base_trace(instructions=[]), scenario)
    assert result.status == "completed"
    assert result.tool_constraint_adherence.score == 1.0
    assert result.response_constraint_adherence.score is None
    assert result.required_phrase_adherence.score is None

    partial_empty = base_trace(instructions=[]).model_dump()
    partial_empty["capture_status"] = "partial"
    partial_empty["events"] = []
    partial_empty["final_response"] = None
    empty_result = evaluate_instruction_adherence(Trace.model_validate(partial_empty), scenario)
    assert empty_result.status == "not_evaluated"
    assert empty_result.tool_constraint_adherence.score is None


def test_validation_contracts_and_determinism() -> None:
    with pytest.raises(TypeError, match="Trace"):
        evaluate_instruction_adherence({}, base_scenario())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="BenchmarkScenario"):
        evaluate_instruction_adherence(base_trace(), {})  # type: ignore[arg-type]

    unknown = base_trace().model_copy(deep=True)
    unknown.events[0].data.scenario_interaction_id = "unknown"  # type: ignore[union-attr]
    with pytest.raises(UnknownScenarioInteractionError):
        evaluate_instruction_adherence(unknown, base_scenario())

    mutated = base_trace().model_copy(deep=True)
    mutated.events[1].sequence = 1
    with pytest.raises(ValidationError):
        evaluate_instruction_adherence(mutated, base_scenario())

    mismatch_scenario = base_scenario()
    mismatch_scenario.available_tools.append(copy.deepcopy(mismatch_scenario.available_tools[0]))
    mismatch_scenario.available_tools[1].name = "weather.forecast"
    mismatch_trace = base_trace().model_copy(deep=True)
    mismatch_trace.events[0].data.tool_name = "weather.forecast"  # type: ignore[union-attr]
    mismatch_result = evaluate_instruction_adherence(mismatch_trace, mismatch_scenario)
    assert mismatch_result.status == "not_evaluated"

    first = evaluate_instruction_adherence(base_trace(), base_scenario())
    second = evaluate_instruction_adherence(base_trace(), base_scenario())
    assert first.model_dump() == second.model_dump()
    assert type(first).model_validate_json(first.model_dump_json()) == first
