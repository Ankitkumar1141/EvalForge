import copy
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from evalforge import (
    BenchmarkScenario,
    InteractionToolMismatchError,
    Trace,
    UnknownScenarioInteractionError,
    validate_trace_against_scenario,
)
from evalforge.evaluators.tool_selection import evaluate_tool_selection
from evalforge.loaders import load_benchmark

ROOT = Path(__file__).resolve().parents[2]
SCENARIO_PATH = ROOT / "benchmarks" / "task_completion" / "weather-chennai-convert-001.json"
TRACE_PATH = ROOT / "tests" / "fixtures" / "weather_trace.json"


def scenario() -> BenchmarkScenario:
    return load_benchmark(SCENARIO_PATH)


def trace() -> Trace:
    return Trace.model_validate_json(TRACE_PATH.read_text(encoding="utf-8"))


def call_event(
    call_id: str,
    operation_id: str,
    attempt: int,
    tool_name: str,
    interaction_id: str | None,
) -> dict:
    data = {
        "call_id": call_id,
        "operation_id": operation_id,
        "attempt": attempt,
        "tool_name": tool_name,
        "arguments": {"city": "Chennai"},
    }
    if interaction_id is not None:
        data["scenario_interaction_id"] = interaction_id
    return {
        "event_id": f"event-{call_id}",
        "sequence": 0,
        "type": "tool_call",
        "data": data,
    }


def result_event(call_id: str) -> dict:
    return {
        "event_id": f"event-result-{call_id}",
        "sequence": 0,
        "type": "tool_result",
        "data": {
            "call_id": call_id,
            "status": "success",
            "result": {"city": "Chennai"},
        },
    }


def make_trace(
    calls: list[dict],
    *,
    capture_status: str = "complete",
) -> Trace:
    events: list[dict] = []
    for call in calls:
        events.append(call)
        if capture_status == "complete":
            events.append(result_event(call["data"]["call_id"]))
    for index, event in enumerate(events, start=1):
        event["sequence"] = index
    data = json.loads(TRACE_PATH.read_text(encoding="utf-8"))
    data["trace_id"] = "trace-tool-selection-test"
    data["capture_status"] = capture_status
    data["state_instrumentation"] = "captured"
    data["events"] = events
    data["final_response"] = None
    return Trace.model_validate(data)


def finding_codes(result) -> list[str]:
    return [finding.code for finding in result.findings]


def test_all_required_interactions_selected() -> None:
    current_trace = trace()
    result = evaluate_tool_selection(current_trace, scenario())

    assert result.status == "completed"
    assert result.required_interaction_coverage.model_dump() == {
        "numerator": 1,
        "denominator": 1,
        "score": 1.0,
    }
    assert result.selection_precision.model_dump() == {
        "numerator": 1,
        "denominator": 1,
        "score": 1.0,
    }
    assert result.policy_compliance.model_dump() == {
        "numerator": 1,
        "denominator": 1,
        "score": 1.0,
    }
    assert result.findings == []


def test_missing_required_in_complete_trace() -> None:
    current_trace = make_trace([], capture_status="complete")
    result = evaluate_tool_selection(current_trace, scenario())

    assert result.status == "completed"
    assert result.required_interaction_coverage.numerator == 0
    assert result.required_interaction_coverage.denominator == 1
    assert result.required_interaction_coverage.score == 0.0
    assert finding_codes(result) == ["missing_required_interaction"]
    assert result.findings[0].interaction_id == "weather_lookup"


def test_missing_required_in_partial_trace() -> None:
    current_trace = make_trace([], capture_status="partial")
    result = evaluate_tool_selection(current_trace, scenario())

    assert result.status == "partially_evaluated"
    assert result.required_interaction_coverage.score is None
    assert result.required_interaction_coverage.denominator == 0
    assert result.selection_precision.score is None
    assert finding_codes(result) == []
    assert "Required interaction 'weather_lookup' was absent from a partial trace." in (
        result.not_evaluated_reasons
    )


def test_optional_interaction_not_selected() -> None:
    current_scenario = scenario()
    current_scenario.expected_tool_interactions[0].required = False
    current_trace = make_trace([], capture_status="complete")
    result = evaluate_tool_selection(current_trace, current_scenario)

    assert result.status == "not_evaluated"
    assert result.required_interaction_coverage.score is None
    assert finding_codes(result) == []


def test_optional_interaction_selected_correctly() -> None:
    current_scenario = scenario()
    current_scenario.expected_tool_interactions[0].required = False
    current_trace = trace()
    result = evaluate_tool_selection(current_trace, current_scenario)

    assert result.status == "completed"
    assert result.required_interaction_coverage.score is None
    assert result.selection_precision.score == 1.0


def test_unexpected_available_tool() -> None:
    current_scenario = scenario()
    current_scenario.available_tools.append(copy.deepcopy(current_scenario.available_tools[0]))
    current_scenario.available_tools[1].name = "weather.forecast"
    current_scenario.available_tools[1].description = "Forecast tool."
    current_trace = make_trace(
        [
            call_event(
                "c2",
                "forecast",
                1,
                "weather.forecast",
                None,
            )
        ]
    )
    result = evaluate_tool_selection(current_trace, current_scenario)

    assert result.status == "completed"
    assert finding_codes(result) == [
        "missing_required_interaction",
        "unexpected_interaction",
    ]
    assert result.policy_compliance.score == 1.0
    assert result.selection_precision.score is None


def test_unavailable_tool_policy_violation() -> None:
    current_trace = make_trace(
        [
            call_event(
                "c1",
                "search",
                1,
                "web.search",
                None,
            )
        ]
    )
    result = evaluate_tool_selection(current_trace, scenario())

    assert finding_codes(result) == [
        "missing_required_interaction",
        "tool_policy_violation",
    ]
    assert result.policy_compliance.model_dump() == {
        "numerator": 0,
        "denominator": 1,
        "score": 0.0,
    }


def test_missing_interaction_id_is_ambiguous() -> None:
    current_trace = make_trace(
        [
            call_event(
                "c1",
                "weather",
                1,
                "weather.lookup",
                None,
            )
        ]
    )
    result = evaluate_tool_selection(current_trace, scenario())

    assert result.status == "partially_evaluated"
    assert result.selection_precision.score is None
    assert finding_codes(result) == [
        "missing_required_interaction",
        "ambiguous_interaction_match",
    ]


def test_wrong_tool_associated_with_expected_interaction() -> None:
    current_scenario = scenario()
    current_scenario.available_tools.append(copy.deepcopy(current_scenario.available_tools[0]))
    current_scenario.available_tools[1].name = "weather.forecast"
    current_scenario.available_tools[1].description = "Forecast tool."
    current_trace = make_trace(
        [
            call_event(
                "c1",
                "weather",
                1,
                "weather.lookup",
                "weather_lookup",
            )
        ]
    )
    data = current_trace.model_dump()
    data["events"][0]["data"]["tool_name"] = "weather.forecast"
    data["events"][1]["data"]["call_id"] = "c1"
    wrong_tool_trace = Trace.model_validate(data)

    result = evaluate_tool_selection(wrong_tool_trace, current_scenario)

    assert result.status == "not_evaluated"
    assert finding_codes(result) == [
        "ambiguous_interaction_match",
    ]


def test_ambiguous_interaction_match_not_guessed() -> None:
    current_trace = make_trace(
        [
            call_event(
                "c1",
                "weather",
                1,
                "weather.lookup",
                None,
            )
        ],
        capture_status="partial",
    )
    result = evaluate_tool_selection(current_trace, scenario())

    assert "ambiguous_interaction_match" in finding_codes(result)
    assert result.selection_precision.score is None


def test_repeated_calls_for_one_interaction_are_duplicates() -> None:
    current_trace = make_trace(
        [
            call_event("c1", "weather-1", 1, "weather.lookup", "weather_lookup"),
            call_event("c2", "weather-2", 1, "weather.lookup", "weather_lookup"),
        ]
    )
    result = evaluate_tool_selection(current_trace, scenario())

    assert result.status == "completed"
    assert finding_codes(result) == ["duplicate_interaction_selection"]
    assert result.required_interaction_coverage.model_dump() == {
        "numerator": 1,
        "denominator": 1,
        "score": 1.0,
    }
    assert result.selection_precision.model_dump() == {
        "numerator": 1,
        "denominator": 2,
        "score": 0.5,
    }
    assert result.policy_compliance.model_dump() == {
        "numerator": 2,
        "denominator": 2,
        "score": 1.0,
    }


def test_retry_is_not_duplicate_interaction_selection() -> None:
    data = trace().model_dump()
    call = data["events"][0]
    call["data"]["attempt"] = 1
    error = {
        "event_id": "retry-error",
        "sequence": 2,
        "type": "tool_result",
        "data": {
            "call_id": "c1",
            "status": "error",
            "error": {
                "code": "TEMPORARY",
                "message": "Retry",
                "retryable": True,
            },
        },
    }
    retry = copy.deepcopy(call)
    retry["event_id"] = "retry-call"
    retry["sequence"] = 3
    retry["data"]["call_id"] = "c2"
    retry["data"]["attempt"] = 2
    retry_result = {
        "event_id": "retry-result",
        "sequence": 4,
        "type": "tool_result",
        "data": {
            "call_id": "c2",
            "status": "success",
            "result": {"city": "Chennai"},
        },
    }
    data["events"] = [call, error, retry, retry_result]
    retry_trace = Trace.model_validate(data)

    result = evaluate_tool_selection(retry_trace, scenario())

    assert result.status == "completed"
    assert "duplicate_interaction_selection" not in finding_codes(result)
    assert finding_codes(result) == []
    assert result.required_interaction_coverage.model_dump() == {
        "numerator": 1,
        "denominator": 1,
        "score": 1.0,
    }
    assert result.selection_precision.model_dump() == {
        "numerator": 1,
        "denominator": 1,
        "score": 1.0,
    }
    assert result.policy_compliance.model_dump() == {
        "numerator": 2,
        "denominator": 2,
        "score": 1.0,
    }


def test_empty_complete_trace() -> None:
    result = evaluate_tool_selection(make_trace([], capture_status="complete"), scenario())

    assert result.status == "completed"
    assert finding_codes(result) == ["missing_required_interaction"]


def test_empty_partial_trace() -> None:
    result = evaluate_tool_selection(make_trace([], capture_status="partial"), scenario())

    assert result.status == "partially_evaluated"
    assert result.required_interaction_coverage.score is None


def test_zero_required_interactions_null_coverage() -> None:
    current_scenario = scenario()
    current_scenario.expected_tool_interactions = []
    current_trace = make_trace([], capture_status="complete")
    result = evaluate_tool_selection(current_trace, current_scenario)

    assert result.required_interaction_coverage.model_dump() == {
        "numerator": 0,
        "denominator": 0,
        "score": None,
    }


def test_zero_observed_calls_null_precision() -> None:
    current_scenario = scenario()
    current_scenario.expected_tool_interactions = []
    current_trace = make_trace([], capture_status="complete")
    result = evaluate_tool_selection(current_trace, current_scenario)

    assert result.selection_precision.model_dump() == {
        "numerator": 0,
        "denominator": 0,
        "score": None,
    }


def test_policy_compliance_zero_denominator() -> None:
    current_trace = make_trace([], capture_status="complete")
    current_scenario = scenario()
    current_scenario.expected_tool_interactions = []
    result = evaluate_tool_selection(current_trace, current_scenario)

    assert result.policy_compliance.model_dump() == {
        "numerator": 0,
        "denominator": 0,
        "score": None,
    }


def test_deterministic_repeated_execution() -> None:
    current_trace = trace()
    first = evaluate_tool_selection(current_trace, scenario())
    second = evaluate_tool_selection(current_trace, scenario())

    assert first.model_dump() == second.model_dump()


def test_result_json_serialization() -> None:
    result = evaluate_tool_selection(trace(), scenario())

    restored = json.loads(result.model_dump_json())

    assert restored["evaluator_name"] == "tool_selection_correctness"
    assert restored["evaluator_version"] == "1.0"
    assert set(restored["required_interaction_coverage"]) == {
        "numerator",
        "denominator",
        "score",
    }


def test_invalid_trace_and_scenario_inputs() -> None:
    with pytest.raises(TypeError, match="Trace"):
        evaluate_tool_selection({}, scenario())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="BenchmarkScenario"):
        evaluate_tool_selection(trace(), {})  # type: ignore[arg-type]


def test_invalid_scenario_task_match_is_rejected() -> None:
    wrong_trace = trace().model_copy(deep=True)
    wrong_trace.task.prompt = "Different task"

    with pytest.raises(ValueError, match="prompt"):
        evaluate_tool_selection(wrong_trace, scenario())


def test_unknown_interaction_id_is_rejected() -> None:
    data = trace().model_dump()
    data["events"][0]["data"]["scenario_interaction_id"] = "unknown"
    unknown_trace = Trace.model_validate(data)

    with pytest.raises(ValueError, match="unknown scenario interaction"):
        evaluate_tool_selection(unknown_trace, scenario())


def test_mutated_trace_with_invalid_event_order_is_rejected() -> None:
    mutated = trace()
    mutated.events[1].sequence = 1

    with pytest.raises(ValidationError):
        evaluate_tool_selection(mutated, scenario())


def test_mutated_trace_with_invalid_call_result_correlation_is_rejected() -> None:
    mutated = trace()
    mutated.events[1].data.call_id = "missing-call"

    with pytest.raises(ValidationError):
        evaluate_tool_selection(mutated, scenario())


def test_unknown_interaction_with_repeated_operations_is_rejected_cleanly() -> None:
    data = make_trace(
        [
            call_event("c1", "weather-1", 1, "weather.lookup", "weather_lookup"),
            call_event("c2", "weather-2", 1, "weather.lookup", "unknown_weather"),
        ]
    )

    with pytest.raises(UnknownScenarioInteractionError, match="unknown scenario interaction"):
        evaluate_tool_selection(data, scenario())


def test_repeated_interaction_before_unknown_interaction_is_rejected_by_unknown_error() -> None:
    data = make_trace(
        [
            call_event("c1", "weather-1", 1, "weather.lookup", "weather_lookup"),
            call_event("c2", "weather-2", 1, "weather.lookup", "weather_lookup"),
            call_event("c3", "unknown", 1, "weather.lookup", "unknown_weather"),
        ]
    )

    with pytest.raises(UnknownScenarioInteractionError, match="unknown scenario interaction"):
        evaluate_tool_selection(data, scenario())


def test_repeated_interaction_before_wrong_tool_is_rejected_by_mismatch_error() -> None:
    data = make_trace(
        [
            call_event("c1", "weather-1", 1, "weather.lookup", "weather_lookup"),
            call_event("c2", "weather-2", 1, "weather.lookup", "weather_lookup"),
            call_event("c3", "wrong", 1, "weather.forecast", "weather_lookup"),
        ]
    )

    with pytest.raises(
        InteractionToolMismatchError,
        match="does not match the called tool",
    ):
        validate_trace_against_scenario(data, scenario())


def test_repeated_interaction_alone_still_produces_duplicate_finding() -> None:
    data = make_trace(
        [
            call_event("c1", "weather-1", 1, "weather.lookup", "weather_lookup"),
            call_event("c2", "weather-2", 1, "weather.lookup", "weather_lookup"),
        ]
    )

    result = evaluate_tool_selection(data, scenario())

    assert result.status == "completed"
    assert finding_codes(result) == ["duplicate_interaction_selection"]
