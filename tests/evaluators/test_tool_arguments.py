import copy
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from evalforge import (
    BenchmarkScenario,
    NumericTolerance,
    Trace,
    UnknownScenarioInteractionError,
)
from evalforge.evaluators.tool_arguments import evaluate_tool_arguments
from evalforge.loaders import load_benchmark

ROOT = Path(__file__).resolve().parents[2]
SCENARIO_PATH = ROOT / "benchmarks" / "task_completion" / "weather-chennai-convert-001.json"
TRACE_PATH = ROOT / "tests" / "fixtures" / "weather_trace.json"


def scenario() -> BenchmarkScenario:
    return load_benchmark(SCENARIO_PATH)


def base_trace() -> Trace:
    return Trace.model_validate_json(TRACE_PATH.read_text(encoding="utf-8"))


def make_call(
    call_id: str,
    operation_id: str,
    attempt: int,
    arguments: dict,
    *,
    interaction_id: str | None = "weather_lookup",
) -> dict:
    data = {
        "call_id": call_id,
        "operation_id": operation_id,
        "attempt": attempt,
        "tool_name": "weather.lookup",
        "arguments": arguments,
    }
    if interaction_id is not None:
        data["scenario_interaction_id"] = interaction_id
    return {
        "event_id": f"call-{call_id}",
        "sequence": 0,
        "type": "tool_call",
        "data": data,
    }


def make_result(call_id: str) -> dict:
    return {
        "event_id": f"result-{call_id}",
        "sequence": 0,
        "type": "tool_result",
        "data": {
            "call_id": call_id,
            "status": "success",
            "result": {},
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
            events.append(make_result(call["data"]["call_id"]))
    for sequence, event in enumerate(events, start=1):
        event["sequence"] = sequence
    data = json.loads(TRACE_PATH.read_text(encoding="utf-8"))
    data["trace_id"] = "trace-tool-arguments-test"
    data["capture_status"] = capture_status
    data["state_instrumentation"] = "captured"
    data["events"] = events
    data["final_response"] = None
    return Trace.model_validate(data)


def finding_codes(result) -> list[str]:
    return [finding.code for finding in result.findings]


def assert_parent_type_mismatch_metrics(result, path: str) -> None:
    assert result.required_argument_coverage.model_dump() == {
        "numerator": 1,
        "denominator": 1,
        "score": 1.0,
    }
    assert result.argument_value_accuracy.model_dump() == {
        "numerator": 0,
        "denominator": 1,
        "score": 0.0,
    }
    assert result.argument_validity.model_dump() == {
        "numerator": 0,
        "denominator": 1,
        "score": 0.0,
    }
    assert finding_codes(result) == ["argument_type_mismatch"]
    assert result.findings[0].argument_path == path


def set_exact(expected: dict) -> BenchmarkScenario:
    current = scenario()
    interaction = current.expected_tool_interactions[0]
    interaction.arguments_schema = None
    interaction.arguments_exact = expected
    interaction.numeric_tolerances = []
    return current


def set_schema(argument_schema: dict) -> BenchmarkScenario:
    current = scenario()
    interaction = current.expected_tool_interactions[0]
    interaction.arguments_exact = None
    interaction.arguments_schema = argument_schema
    interaction.numeric_tolerances = []
    return current


def test_exact_argument_match() -> None:
    current_scenario = set_exact({"city": "Chennai", "unit": "celsius"})
    current_trace = make_trace(
        [make_call("c1", "weather", 1, {"city": "Chennai", "unit": "celsius"})]
    )

    result = evaluate_tool_arguments(current_trace, current_scenario)

    assert result.status == "completed"
    assert result.required_argument_coverage.model_dump() == {
        "numerator": 2,
        "denominator": 2,
        "score": 1.0,
    }
    assert result.argument_value_accuracy.model_dump() == {
        "numerator": 2,
        "denominator": 2,
        "score": 1.0,
    }
    assert result.argument_validity.model_dump() == {
        "numerator": 1,
        "denominator": 1,
        "score": 1.0,
    }
    assert result.findings == []


def test_exact_value_mismatch() -> None:
    current_scenario = set_exact({"city": "Chennai", "unit": "celsius"})
    current_trace = make_trace(
        [make_call("c1", "weather", 1, {"city": "Chennai", "unit": "fahrenheit"})]
    )

    result = evaluate_tool_arguments(current_trace, current_scenario)

    assert finding_codes(result) == ["argument_value_mismatch"]
    assert result.findings[0].argument_path == "/unit"
    assert result.argument_value_accuracy.model_dump() == {
        "numerator": 1,
        "denominator": 2,
        "score": 0.5,
    }
    assert result.argument_validity.score == 0.0


def test_missing_nested_parent_counts_once_for_coverage_and_descendants_for_value() -> None:
    current_scenario = set_exact({"location": {"latitude": 13.08, "longitude": 80.27}})
    current_trace = make_trace([make_call("c1", "weather", 1, {})])

    result = evaluate_tool_arguments(current_trace, current_scenario)

    assert result.required_argument_coverage.model_dump() == {
        "numerator": 0,
        "denominator": 1,
        "score": 0.0,
    }
    assert result.argument_value_accuracy.model_dump() == {
        "numerator": 0,
        "denominator": 2,
        "score": 0.0,
    }
    assert result.argument_validity.model_dump() == {
        "numerator": 0,
        "denominator": 1,
        "score": 0.0,
    }
    assert finding_codes(result) == ["missing_required_argument"]
    assert result.findings[0].argument_path == "/location"


def test_exact_required_parent_wrong_type_counts_as_supplied() -> None:
    current_scenario = set_exact({"location": {"latitude": 13.08, "longitude": 80.27}})
    trace = make_trace([make_call("c1", "weather", 1, {"location": "Chennai"})])

    result = evaluate_tool_arguments(trace, current_scenario)

    assert result.required_argument_coverage.model_dump() == {
        "numerator": 1,
        "denominator": 1,
        "score": 1.0,
    }
    assert result.argument_value_accuracy.model_dump() == {
        "numerator": 0,
        "denominator": 2,
        "score": 0.0,
    }
    assert finding_codes(result) == ["argument_type_mismatch"]
    assert result.findings[0].argument_path == "/location"


def test_missing_nested_leaf() -> None:
    current_scenario = set_exact({"location": {"latitude": 13.08, "longitude": 80.27}})
    current_trace = make_trace([make_call("c1", "weather", 1, {"location": {"latitude": 13.08}})])

    result = evaluate_tool_arguments(current_trace, current_scenario)

    assert result.required_argument_coverage.model_dump() == {
        "numerator": 1,
        "denominator": 2,
        "score": 0.5,
    }
    assert result.argument_value_accuracy.model_dump() == {
        "numerator": 1,
        "denominator": 2,
        "score": 0.5,
    }
    assert finding_codes(result) == ["missing_required_argument"]
    assert result.findings[0].argument_path == "/location/longitude"


def test_unexpected_property() -> None:
    current_scenario = set_exact({"city": "Chennai"})
    current_trace = make_trace([make_call("c1", "weather", 1, {"city": "Chennai", "debug": True})])

    result = evaluate_tool_arguments(current_trace, current_scenario)

    assert finding_codes(result) == ["unexpected_argument"]
    assert result.argument_validity.score == 0.0


def test_schema_optional_present_and_absent() -> None:
    current_scenario = set_schema(
        {
            "type": "object",
            "properties": {
                "city": {"type": "string", "const": "Chennai"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city"],
            "additionalProperties": False,
        }
    )

    absent = make_trace([make_call("c1", "weather", 1, {"city": "Chennai"})])
    absent_result = evaluate_tool_arguments(absent, current_scenario)
    assert absent_result.argument_value_accuracy.model_dump() == {
        "numerator": 1,
        "denominator": 1,
        "score": 1.0,
    }

    present = make_trace([make_call("c1", "weather", 1, {"city": "Chennai", "unit": "kelvin"})])
    present_result = evaluate_tool_arguments(present, current_scenario)
    assert finding_codes(present_result) == ["argument_value_mismatch"]
    assert present_result.argument_validity.score == 0.0


def test_array_is_one_composite_value_check() -> None:
    current_scenario = set_exact({"locations": [{"city": "Chennai"}, {"city": "Delhi"}]})
    wrong_second = make_trace(
        [
            make_call(
                "c1",
                "weather",
                1,
                {"locations": [{"city": "Chennai"}, {"city": "Mumbai"}]},
            )
        ]
    )

    result = evaluate_tool_arguments(wrong_second, current_scenario)

    assert result.argument_value_accuracy.model_dump() == {
        "numerator": 0,
        "denominator": 1,
        "score": 0.0,
    }
    assert result.findings[0].argument_path == "/locations/1/city"
    assert finding_codes(result) == ["argument_value_mismatch"]


def test_array_first_differing_index_is_reported() -> None:
    current_scenario = set_exact({"locations": [{"city": "Chennai"}, {"city": "Delhi"}]})
    wrong = make_trace(
        [
            make_call(
                "c1",
                "weather",
                1,
                {"locations": [{"city": "Mumbai"}, {"city": "Kolkata"}]},
            )
        ]
    )

    result = evaluate_tool_arguments(wrong, current_scenario)

    assert result.findings[0].argument_path == "/locations/0/city"
    assert finding_codes(result) == ["argument_value_mismatch"]


def test_exact_array_length_failure_is_local_and_emits_one_parent_finding() -> None:
    current_scenario = set_exact({"values": [1, 2], "other": "expected"})
    trace = make_trace([make_call("c1", "weather", 1, {"values": [1], "other": "wrong"})])

    result = evaluate_tool_arguments(trace, current_scenario)

    assert {(finding.argument_path, finding.code) for finding in result.findings} == {
        ("/values", "argument_structure_mismatch"),
        ("/other", "argument_value_mismatch"),
    }
    assert result.argument_value_accuracy.model_dump() == {
        "numerator": 0,
        "denominator": 2,
        "score": 0.0,
    }


def test_array_length_finding_is_primary() -> None:
    current_scenario = set_schema(
        {
            "type": "object",
            "properties": {
                "locations": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"city": {"type": "string", "const": "Chennai"}},
                        "required": ["city"],
                        "additionalProperties": False,
                    },
                    "minItems": 1,
                    "maxItems": 2,
                }
            },
            "required": ["locations"],
            "additionalProperties": False,
        }
    )
    wrong = make_trace([make_call("c1", "weather", 1, {"locations": []})])

    result = evaluate_tool_arguments(wrong, current_scenario)

    assert finding_codes(result) == ["argument_structure_mismatch"]
    assert result.findings[0].argument_path == "/locations"
    assert result.argument_value_accuracy.score == 0.0


def test_boolean_never_matches_number() -> None:
    current_scenario = set_schema(
        {
            "type": "object",
            "properties": {
                "count": {"type": "number", "const": 1},
            },
            "required": ["count"],
            "additionalProperties": False,
        }
    )
    wrong = make_trace([make_call("c1", "weather", 1, {"count": True})])

    result = evaluate_tool_arguments(wrong, current_scenario)

    assert finding_codes(result) == ["argument_type_mismatch"]


def test_numeric_exact_and_tolerance() -> None:
    exact_scenario = set_exact({"latitude": 13.08})
    exact = make_trace([make_call("c1", "weather", 1, {"latitude": 13.0801})])
    exact_result = evaluate_tool_arguments(exact, exact_scenario)
    assert exact_result.argument_value_accuracy.score == 0.0

    tolerance_scenario = set_exact({"latitude": 13.08})
    from evalforge import NumericTolerance

    tolerance_scenario.expected_tool_interactions[0].numeric_tolerances = [
        NumericTolerance(path="/latitude", tolerance=0.0002)
    ]
    within = make_trace([make_call("c1", "weather", 1, {"latitude": 13.0801})])
    within_result = evaluate_tool_arguments(within, tolerance_scenario)
    assert within_result.argument_value_accuracy.score == 1.0
    assert finding_codes(within_result) == []

    outside = make_trace([make_call("c1", "weather", 1, {"latitude": 13.081})])
    outside_result = evaluate_tool_arguments(outside, tolerance_scenario)
    assert finding_codes(outside_result) == ["numeric_tolerance_exceeded"]


def test_invalid_tolerance_declarations_are_rejected() -> None:
    current = set_exact({"latitude": 13.08})
    interaction = current.expected_tool_interactions[0]

    from evalforge import NumericTolerance

    with pytest.raises(ValidationError, match="finite|non-negative"):
        interaction.numeric_tolerances = [NumericTolerance(path="/latitude", tolerance=-0.1)]
        BenchmarkScenario.model_validate(current.model_dump())


def test_both_modes_and_unsupported_schema_keywords_are_rejected() -> None:
    current = scenario()
    interaction = current.expected_tool_interactions[0]
    interaction.arguments_exact = {"city": "Chennai"}
    interaction.arguments_schema = {
        "type": "object",
        "properties": {},
        "required": [],
        "additionalProperties": False,
    }
    with pytest.raises(ValidationError, match="exactly one"):
        BenchmarkScenario.model_validate(current.model_dump())

    unsupported = set_schema(
        {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
            "pattern": ".*",
        }
    )
    with pytest.raises(ValidationError, match="unsupported"):
        BenchmarkScenario.model_validate(unsupported.model_dump())


def test_schema_type_arrays_and_names_are_rejected() -> None:
    current = set_schema(
        {
            "type": ["string", "null"],
            "properties": {},
            "required": [],
            "additionalProperties": False,
        }
    )
    with pytest.raises(ValidationError, match="supported type"):
        BenchmarkScenario.model_validate(current.model_dump())


def test_additional_properties_false_and_true() -> None:
    closed = set_schema(
        {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": [],
            "additionalProperties": False,
        }
    )
    closed_trace = make_trace([make_call("c1", "weather", 1, {"city": "Chennai", "debug": True})])
    closed_result = evaluate_tool_arguments(closed_trace, closed)
    assert finding_codes(closed_result) == ["unexpected_argument"]

    opened = set_schema(
        {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": [],
            "additionalProperties": True,
        }
    )
    opened_result = evaluate_tool_arguments(closed_trace, opened)
    assert finding_codes(opened_result) == []
    assert opened_result.argument_validity.score == 1.0


def test_retry_attempts_are_independent() -> None:
    current_scenario = set_exact({"city": "Chennai"})
    wrong = make_call("c1", "weather", 1, {"city": "Mumbai"})
    correct = make_call("c2", "weather", 2, {"city": "Chennai"})
    error = {
        "event_id": "retry-error",
        "sequence": 2,
        "type": "tool_result",
        "data": {
            "call_id": "c1",
            "status": "error",
            "error": {"code": "TEMPORARY", "message": "Retry", "retryable": True},
        },
    }
    data = base_trace().model_dump()
    data["events"] = [
        wrong,
        error,
        correct,
        make_result("c2"),
    ]
    for sequence, event in enumerate(data["events"], start=1):
        event["sequence"] = sequence
    retry_trace = Trace.model_validate(data)

    result = evaluate_tool_arguments(retry_trace, current_scenario)

    assert result.argument_validity.model_dump() == {
        "numerator": 1,
        "denominator": 2,
        "score": 0.5,
    }


def test_unknown_and_wrong_tool_associations() -> None:
    unknown = base_trace().model_copy(deep=True)
    unknown.events[0].data.scenario_interaction_id = "unknown"
    with pytest.raises(UnknownScenarioInteractionError):
        evaluate_tool_arguments(unknown, scenario())

    wrong_scenario = scenario()
    wrong_scenario.available_tools.append(copy.deepcopy(wrong_scenario.available_tools[0]))
    wrong_scenario.available_tools[1].name = "weather.forecast"
    wrong = base_trace().model_copy(deep=True)
    wrong.events[0].data.tool_name = "weather.forecast"
    wrong_result = evaluate_tool_arguments(wrong, wrong_scenario)
    assert wrong_result.status == "not_evaluated"
    assert finding_codes(wrong_result) == ["ambiguous_interaction_match"]
    assert wrong_result.required_argument_coverage.score is None


def test_missing_trusted_id_and_statuses() -> None:
    untagged = make_trace([make_call("c1", "weather", 1, {"city": "Chennai"}, interaction_id=None)])
    untagged_result = evaluate_tool_arguments(untagged, set_exact({"city": "Chennai"}))
    assert untagged_result.status == "not_evaluated"
    assert untagged_result.argument_validity.score is None

    matched = make_call("c1", "weather", 1, {"city": "Chennai"})
    untagged_call = make_call(
        "c2",
        "weather-2",
        1,
        {"city": "Chennai"},
        interaction_id=None,
    )
    mixed = make_trace([matched, untagged_call])
    mixed_result = evaluate_tool_arguments(mixed, set_exact({"city": "Chennai"}))
    assert mixed_result.status == "partially_evaluated"


def test_partial_and_zero_denominator() -> None:
    partial = make_trace(
        [make_call("c1", "weather", 1, {"city": "Chennai"})],
        capture_status="partial",
    )
    partial_result = evaluate_tool_arguments(partial, set_exact({"city": "Chennai"}))
    assert partial_result.status == "partially_evaluated"

    empty = make_trace([], capture_status="complete")
    empty_result = evaluate_tool_arguments(empty, set_exact({"city": "Chennai"}))
    assert empty_result.status == "not_evaluated"
    assert empty_result.required_argument_coverage.score is None
    assert empty_result.argument_value_accuracy.score is None
    assert empty_result.argument_validity.score is None


def test_mutated_trace_revalidation_and_serialization() -> None:
    mutated = make_trace([make_call("c1", "weather", 1, {"city": "Chennai"})])
    mutated.events[1].sequence = 1
    with pytest.raises(ValidationError):
        evaluate_tool_arguments(mutated, set_exact({"city": "Chennai"}))

    result = evaluate_tool_arguments(
        make_trace([make_call("c1", "weather", 1, {"city": "Chennai"})]),
        set_exact({"city": "Chennai"}),
    )
    restored = json.loads(result.model_dump_json())
    assert restored["evaluator_name"] == "tool_argument_correctness"
    assert type(result).model_validate_json(result.model_dump_json()) == result


def test_schema_required_wrong_type_parent_counts_as_supplied() -> None:
    current_scenario = set_schema(
        {
            "type": "object",
            "properties": {
                "location": {
                    "type": "object",
                    "properties": {
                        "latitude": {"type": "number", "const": 13.08},
                        "longitude": {"type": "number", "const": 80.27},
                    },
                    "required": ["latitude", "longitude"],
                }
            },
            "required": ["location"],
        }
    )
    wrong_type = make_trace([make_call("c1", "weather", 1, {"location": "Chennai"})])

    result = evaluate_tool_arguments(wrong_type, current_scenario)

    assert result.required_argument_coverage.model_dump() == {
        "numerator": 1,
        "denominator": 1,
        "score": 1.0,
    }
    assert result.argument_value_accuracy.model_dump() == {
        "numerator": 0,
        "denominator": 2,
        "score": 0.0,
    }
    assert finding_codes(result) == ["argument_type_mismatch"]
    assert result.findings[0].argument_path == "/location"
    assert result.argument_validity.score == 0.0


def test_missing_schema_parent_counts_only_required_expected_descendants() -> None:
    current_scenario = set_schema(
        {
            "type": "object",
            "properties": {
                "location": {
                    "type": "object",
                    "properties": {
                        "latitude": {"type": "number", "const": 13.08},
                        "unit": {"type": "string", "const": "degrees"},
                        "depth": {"type": "integer"},
                        "nested": {
                            "type": "object",
                            "properties": {
                                "longitude": {"type": "number", "enum": [80.27]},
                                "label": {"type": "string", "enum": ["east", "west"]},
                            },
                            "required": ["longitude"],
                        },
                    },
                    "required": ["latitude", "nested"],
                }
            },
            "required": ["location"],
        }
    )
    missing = make_trace([make_call("c1", "weather", 1, {})])

    result = evaluate_tool_arguments(missing, current_scenario)

    assert result.required_argument_coverage.model_dump() == {
        "numerator": 0,
        "denominator": 1,
        "score": 0.0,
    }
    assert result.argument_value_accuracy.model_dump() == {
        "numerator": 0,
        "denominator": 2,
        "score": 0.0,
    }
    assert finding_codes(result) == ["missing_required_argument"]
    assert result.findings[0].argument_path == "/location"


def test_schema_required_coverage_ignores_declared_optional_properties_at_each_level() -> None:
    current_scenario = set_schema(
        {
            "type": "object",
            "properties": {
                "location": {
                    "type": "object",
                    "properties": {
                        "latitude": {"type": "number"},
                        "longitude": {"type": "number"},
                    },
                    "required": ["latitude"],
                },
                "unit": {"type": "string"},
            },
            "required": ["location"],
        }
    )
    trace = make_trace([make_call("c1", "weather", 1, {"location": {"latitude": 13.08}})])

    result = evaluate_tool_arguments(trace, current_scenario)

    assert result.required_argument_coverage.model_dump() == {
        "numerator": 1,
        "denominator": 1,
        "score": 1.0,
    }


@pytest.mark.parametrize("observed", ["Chennai", ["Chennai"]])
def test_implicit_object_schema_rejects_non_object_observation(observed) -> None:
    current_scenario = set_schema(
        {
            "type": "object",
            "properties": {
                "location": {
                    "properties": {"latitude": {"const": 13.08}},
                    "required": ["latitude"],
                }
            },
            "required": ["location"],
        }
    )
    trace = make_trace([make_call("c1", "weather", 1, {"location": observed})])

    result = evaluate_tool_arguments(trace, current_scenario)

    assert_parent_type_mismatch_metrics(result, "/location")


def test_correct_implicit_object_schema_passes_all_metrics() -> None:
    current_scenario = set_schema(
        {
            "type": "object",
            "properties": {
                "location": {
                    "properties": {"latitude": {"const": 13.08}},
                    "required": ["latitude"],
                }
            },
            "required": ["location"],
        }
    )
    trace = make_trace([make_call("c1", "weather", 1, {"location": {"latitude": 13.08}})])

    result = evaluate_tool_arguments(trace, current_scenario)

    assert result.required_argument_coverage.model_dump() == {
        "numerator": 1,
        "denominator": 1,
        "score": 1.0,
    }
    assert result.argument_value_accuracy.model_dump() == {
        "numerator": 1,
        "denominator": 1,
        "score": 1.0,
    }
    assert result.argument_validity.model_dump() == {
        "numerator": 1,
        "denominator": 1,
        "score": 1.0,
    }
    assert result.findings == []


def test_implicit_and_explicit_nested_objects_have_identical_findings() -> None:
    properties = {
        "a": {"const": "expected-a"},
        "b": {"const": "expected-b"},
    }
    implicit_scenario = set_schema(
        {
            "type": "object",
            "properties": {
                "location": {
                    "properties": properties,
                    "required": ["a", "b"],
                }
            },
            "required": ["location"],
        }
    )
    explicit_scenario = set_schema(
        {
            "type": "object",
            "properties": {
                "location": {
                    "type": "object",
                    "properties": properties,
                    "required": ["a", "b"],
                }
            },
            "required": ["location"],
        }
    )
    trace = make_trace(
        [
            make_call(
                "c1",
                "weather",
                1,
                {"location": {"a": "wrong-a", "b": "wrong-b"}},
            )
        ]
    )

    implicit_result = evaluate_tool_arguments(trace, implicit_scenario)
    explicit_result = evaluate_tool_arguments(trace, explicit_scenario)

    assert implicit_result.required_argument_coverage.model_dump() == {
        "numerator": 2,
        "denominator": 2,
        "score": 1.0,
    }
    assert implicit_result.argument_value_accuracy.model_dump() == {
        "numerator": 0,
        "denominator": 2,
        "score": 0.0,
    }
    assert implicit_result.argument_validity.model_dump() == {
        "numerator": 0,
        "denominator": 1,
        "score": 0.0,
    }
    assert implicit_result.required_argument_coverage == (
        explicit_result.required_argument_coverage
    )
    assert implicit_result.argument_value_accuracy == explicit_result.argument_value_accuracy
    assert implicit_result.argument_validity == explicit_result.argument_validity
    assert [finding.argument_path for finding in implicit_result.findings] == [
        "/location/a",
        "/location/b",
    ]
    assert [finding.argument_path for finding in explicit_result.findings] == [
        "/location/a",
        "/location/b",
    ]
    assert [finding.model_dump(mode="json") for finding in implicit_result.findings] == [
        finding.model_dump(mode="json") for finding in explicit_result.findings
    ]
    assert len(implicit_result.findings) == len(
        set(
            (finding.code, finding.call_id, finding.argument_path)
            for finding in implicit_result.findings
        )
    )


@pytest.mark.parametrize("observed", ["not-an-array", {"value": "x"}])
def test_implicit_array_schema_rejects_non_array_observation(observed) -> None:
    current_scenario = set_schema(
        {
            "type": "object",
            "properties": {"locations": {"items": {"const": "x"}}},
            "required": ["locations"],
        }
    )
    trace = make_trace([make_call("c1", "weather", 1, {"locations": observed})])

    result = evaluate_tool_arguments(trace, current_scenario)

    assert_parent_type_mismatch_metrics(result, "/locations")


def test_correct_implicit_array_schema_passes_all_metrics() -> None:
    current_scenario = set_schema(
        {
            "type": "object",
            "properties": {"locations": {"items": {"const": "x"}}},
            "required": ["locations"],
        }
    )
    trace = make_trace([make_call("c1", "weather", 1, {"locations": ["x", "x"]})])

    result = evaluate_tool_arguments(trace, current_scenario)

    assert result.required_argument_coverage.model_dump() == {
        "numerator": 1,
        "denominator": 1,
        "score": 1.0,
    }
    assert result.argument_value_accuracy.model_dump() == {
        "numerator": 1,
        "denominator": 1,
        "score": 1.0,
    }
    assert result.argument_validity.model_dump() == {
        "numerator": 1,
        "denominator": 1,
        "score": 1.0,
    }
    assert result.findings == []


@pytest.mark.parametrize("observed", ["Chennai", ["Chennai"]])
def test_explicit_object_type_mismatch_is_reported_at_parent(observed) -> None:
    current_scenario = set_schema(
        {
            "type": "object",
            "properties": {
                "location": {
                    "type": "object",
                    "properties": {"latitude": {"const": 13.08}},
                    "required": ["latitude"],
                }
            },
            "required": ["location"],
        }
    )
    trace = make_trace([make_call("c1", "weather", 1, {"location": observed})])

    result = evaluate_tool_arguments(trace, current_scenario)

    assert_parent_type_mismatch_metrics(result, "/location")


@pytest.mark.parametrize("observed", ["not-an-array", {"value": "x"}])
def test_explicit_array_type_mismatch_is_reported_at_parent(observed) -> None:
    current_scenario = set_schema(
        {
            "type": "object",
            "properties": {
                "locations": {
                    "type": "array",
                    "items": {"const": "x"},
                }
            },
            "required": ["locations"],
        }
    )
    trace = make_trace([make_call("c1", "weather", 1, {"locations": observed})])

    result = evaluate_tool_arguments(trace, current_scenario)

    assert_parent_type_mismatch_metrics(result, "/locations")


def test_exact_nested_array_tolerance_matches_validity_and_value_accuracy() -> None:
    current_scenario = set_exact({"locations": [{"coordinates": [13.08, 80.27]}]})
    current_scenario.expected_tool_interactions[0].numeric_tolerances = [
        NumericTolerance(path="/locations/0/coordinates/1", tolerance=0.01)
    ]
    current_scenario = BenchmarkScenario.model_validate(current_scenario.model_dump())
    trace = make_trace(
        [make_call("c1", "weather", 1, {"locations": [{"coordinates": [13.08, 80.28]}]})]
    )

    result = evaluate_tool_arguments(trace, current_scenario)

    assert result.argument_value_accuracy.model_dump() == {
        "numerator": 1,
        "denominator": 1,
        "score": 1.0,
    }
    assert result.argument_validity.score == 1.0
    assert result.findings == []


def test_schema_array_tolerance_and_schema_pointer_item_resolution() -> None:
    current_scenario = set_schema(
        {
            "type": "object",
            "properties": {
                "locations": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "coordinates": {
                                "type": "array",
                                "items": {"type": "number", "const": 80.27},
                            }
                        },
                        "required": ["coordinates"],
                    },
                }
            },
            "required": ["locations"],
        }
    )
    current_scenario.expected_tool_interactions[0].numeric_tolerances = [
        NumericTolerance(path="/locations/99/coordinates/1", tolerance=0.01)
    ]
    current_scenario = BenchmarkScenario.model_validate(current_scenario.model_dump())
    trace = make_trace(
        [
            make_call(
                "c1",
                "weather",
                1,
                {"locations": [{"coordinates": [80.28]}]},
            )
        ]
    )

    result = evaluate_tool_arguments(trace, current_scenario)

    assert result.argument_value_accuracy.model_dump() == {
        "numerator": 1,
        "denominator": 1,
        "score": 1.0,
    }
    assert result.argument_validity.score == 1.0
    assert result.findings == []


def test_array_failure_does_not_suppress_siblings_or_later_attempts() -> None:
    current_scenario = set_exact({"first": [1, 2], "second": ["ok"]})
    first = make_call("c1", "operation-a", 1, {"first": [9, 8], "second": ["wrong"]})
    second = make_call("c2", "operation-b", 1, {"first": [1, 2], "second": ["wrong"]})
    trace = make_trace([first, second])

    result = evaluate_tool_arguments(trace, current_scenario)

    assert {
        (finding.call_id, finding.argument_path, finding.code) for finding in result.findings
    } == {
        ("c1", "/first/0", "argument_value_mismatch"),
        ("c1", "/second/0", "argument_value_mismatch"),
        ("c2", "/second/0", "argument_value_mismatch"),
    }
    assert result.argument_validity.model_dump() == {
        "numerator": 0,
        "denominator": 2,
        "score": 0.0,
    }


def test_schema_array_failure_does_not_suppress_sibling_argument() -> None:
    current_scenario = set_schema(
        {
            "type": "object",
            "properties": {
                "values": {
                    "type": "array",
                    "items": {"type": "integer", "const": 1},
                },
                "other": {"type": "string", "const": "expected"},
            },
            "required": ["values", "other"],
        }
    )
    trace = make_trace([make_call("c1", "weather", 1, {"values": [0, 0], "other": "wrong"})])

    result = evaluate_tool_arguments(trace, current_scenario)

    assert {(finding.argument_path, finding.code) for finding in result.findings} == {
        ("/values/0", "argument_value_mismatch"),
        ("/other", "argument_value_mismatch"),
    }


def test_schema_enum_and_const_in_arrays_use_strict_json_types() -> None:
    current_scenario = set_schema(
        {
            "type": "object",
            "properties": {
                "values": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "kind": {"enum": ["text", 1, True]},
                            "count": {"const": 1},
                        },
                        "required": ["kind", "count"],
                    },
                }
            },
            "required": ["values"],
        }
    )
    trace = make_trace(
        [
            make_call(
                "c1",
                "weather",
                1,
                {"values": [{"kind": "text", "count": "1"}]},
            )
        ]
    )

    result = evaluate_tool_arguments(trace, current_scenario)

    assert finding_codes(result) == ["argument_type_mismatch"]
    assert result.findings[0].argument_path == "/values/0/count"


def test_singleton_numeric_enum_tolerance_is_shared_by_validity_and_accuracy() -> None:
    current_scenario = set_schema(
        {
            "type": "object",
            "properties": {"value": {"enum": [1]}},
            "required": ["value"],
        }
    )
    current_scenario.expected_tool_interactions[0].numeric_tolerances = [
        NumericTolerance(path="/value", tolerance=0.1)
    ]
    current_scenario = BenchmarkScenario.model_validate(current_scenario.model_dump())
    trace = make_trace([make_call("c1", "weather", 1, {"value": 1.1})])

    result = evaluate_tool_arguments(trace, current_scenario)

    assert result.argument_value_accuracy.score == 1.0
    assert result.argument_validity.score == 1.0
    assert result.findings == []


def test_integer_schema_rejects_float_but_number_constraint_accepts_numeric_equality() -> None:
    integer_scenario = set_schema(
        {
            "type": "object",
            "properties": {"value": {"type": "integer", "const": 1}},
            "required": ["value"],
        }
    )
    float_trace = make_trace([make_call("c1", "weather", 1, {"value": 1.0})])

    integer_result = evaluate_tool_arguments(float_trace, integer_scenario)

    assert finding_codes(integer_result) == ["argument_type_mismatch"]

    number_scenario = set_schema(
        {
            "type": "object",
            "properties": {"value": {"type": "number", "const": 1}},
            "required": ["value"],
        }
    )
    number_result = evaluate_tool_arguments(float_trace, number_scenario)
    assert number_result.argument_validity.score == 1.0
    assert number_result.argument_value_accuracy.score == 1.0


def test_numeric_tolerance_pointer_array_validation_and_escaping() -> None:
    exact_scenario = set_exact({"items": [{"a/b": {"value~key": 3.0}}]})
    exact_scenario.expected_tool_interactions[0].numeric_tolerances = [
        NumericTolerance(path="/items/0/a~1b/value~0key", tolerance=0.1)
    ]
    exact_scenario = BenchmarkScenario.model_validate(exact_scenario.model_dump())
    valid_trace = make_trace(
        [
            make_call(
                "c1",
                "weather",
                1,
                {"items": [{"a/b": {"value~key": 3.1}}]},
            )
        ]
    )
    assert evaluate_tool_arguments(valid_trace, exact_scenario).argument_validity.score == 1.0

    for bad_path in ("/items/00/a~1b/value~0key", "/items/4/a~1b/value~0key"):
        invalid = set_exact({"items": [{"a/b": {"value~key": 3.0}}]})
        invalid.expected_tool_interactions[0].numeric_tolerances = [
            NumericTolerance(path=bad_path, tolerance=0.1)
        ]
        with pytest.raises(ValidationError, match="does not resolve"):
            BenchmarkScenario.model_validate(invalid.model_dump())

    with pytest.raises(ValidationError, match="invalid '~' escape"):
        NumericTolerance(path="/items/0/value~2key", tolerance=0.1)


def test_schema_pointer_array_indices_are_canonical_but_not_length_bounded() -> None:
    current_scenario = set_schema(
        {
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"value": {"type": "number", "const": 3}},
                    },
                }
            },
            "required": ["items"],
        }
    )
    current_scenario.expected_tool_interactions[0].numeric_tolerances = [
        NumericTolerance(path="/items/12/value", tolerance=0.1)
    ]
    validated = BenchmarkScenario.model_validate(current_scenario.model_dump())
    assert validated.expected_tool_interactions[0].numeric_tolerances[0].path == ("/items/12/value")

    invalid = set_schema(
        {
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "items": {"type": "object", "properties": {"value": {"const": 3}}},
                }
            },
            "required": ["items"],
        }
    )
    invalid.expected_tool_interactions[0].numeric_tolerances = [
        NumericTolerance(path="/items/01/value", tolerance=0.1)
    ]
    with pytest.raises(ValidationError, match="does not resolve"):
        BenchmarkScenario.model_validate(invalid.model_dump())


def test_duplicate_decoded_tolerance_paths_and_schema_additional_properties_rejected() -> None:
    duplicate = set_exact({"items": [{"value": 3.0}]})
    duplicate.expected_tool_interactions[0].numeric_tolerances = [
        NumericTolerance(path="/items/0/value", tolerance=0.1),
        NumericTolerance(path="/items/0/value", tolerance=0.2),
    ]
    with pytest.raises(ValidationError, match="duplicate numeric tolerance path"):
        BenchmarkScenario.model_validate(duplicate.model_dump())

    schema_value = set_schema(
        {
            "type": "object",
            "properties": {},
            "additionalProperties": {"type": "string"},
        }
    )
    with pytest.raises(ValidationError, match="additionalProperties"):
        BenchmarkScenario.model_validate(schema_value.model_dump())


def test_independent_operations_and_mutated_call_result_correlation() -> None:
    current_scenario = set_exact({"city": "Chennai"})
    calls = [
        make_call("c1", "operation-a", 1, {"city": "Chennai"}),
        make_call("c2", "operation-b", 1, {"city": "Mumbai"}),
    ]
    trace = make_trace(calls)

    result = evaluate_tool_arguments(trace, current_scenario)

    assert result.argument_validity.model_dump() == {
        "numerator": 1,
        "denominator": 2,
        "score": 0.5,
    }

    mutated = trace.model_copy(deep=True)
    result_event = next(event for event in mutated.events if event.type == "tool_result")
    result_event.data.call_id = "missing-call"
    with pytest.raises(ValidationError, match="unknown call_id"):
        evaluate_tool_arguments(mutated, current_scenario)


def test_wrong_tool_result_preserves_phase_four_mismatch_contract() -> None:
    wrong_scenario = scenario()
    wrong_scenario.available_tools.append(copy.deepcopy(wrong_scenario.available_tools[0]))
    wrong_scenario.available_tools[1].name = "weather.forecast"
    trace = base_trace().model_copy(deep=True)
    trace.events[0].data.tool_name = "weather.forecast"

    result = evaluate_tool_arguments(trace, wrong_scenario)

    assert result.status == "not_evaluated"
    assert result.required_argument_coverage.model_dump() == {
        "numerator": 0,
        "denominator": 0,
        "score": None,
    }
    assert result.argument_value_accuracy.model_dump() == {
        "numerator": 0,
        "denominator": 0,
        "score": None,
    }
    assert result.argument_validity.model_dump() == {
        "numerator": 0,
        "denominator": 0,
        "score": None,
    }
    assert result.not_evaluated_reasons == [
        "A tool call's trusted interaction metadata conflicts with the scenario."
    ]
    assert result.findings[0].code == "ambiguous_interaction_match"
    assert result.findings[0].interaction_id == "weather_lookup"


@pytest.mark.parametrize(
    ("constraint", "matching_values", "mismatching_values"),
    [
        ({"const": ["x"]}, ["x"], ["x", "x"]),
        ({"enum": [["x"]]}, ["x"], ["x", "x"]),
    ],
)
def test_implicit_and_explicit_array_schemas_have_identical_metrics_and_findings(
    constraint: dict,
    matching_values: list[str],
    mismatching_values: list[str],
) -> None:
    shared = {"items": {"const": "x"}, **constraint}
    implicit_scenario = set_schema(
        {
            "type": "object",
            "properties": {"values": shared},
            "required": ["values"],
        }
    )
    explicit_scenario = set_schema(
        {
            "type": "object",
            "properties": {"values": {"type": "array", **shared}},
            "required": ["values"],
        }
    )

    matching_trace = make_trace([make_call("c1", "weather", 1, {"values": matching_values})])
    implicit_ok = evaluate_tool_arguments(matching_trace, implicit_scenario)
    explicit_ok = evaluate_tool_arguments(matching_trace, explicit_scenario)

    assert implicit_ok.model_dump(mode="json") == explicit_ok.model_dump(mode="json")
    assert explicit_ok.required_argument_coverage.model_dump() == {
        "numerator": 1,
        "denominator": 1,
        "score": 1.0,
    }
    assert explicit_ok.argument_value_accuracy.model_dump() == {
        "numerator": 1,
        "denominator": 1,
        "score": 1.0,
    }
    assert explicit_ok.argument_validity.model_dump() == {
        "numerator": 1,
        "denominator": 1,
        "score": 1.0,
    }
    assert explicit_ok.findings == []

    mismatch_trace = make_trace([make_call("c1", "weather", 1, {"values": mismatching_values})])
    implicit_bad = evaluate_tool_arguments(mismatch_trace, implicit_scenario)
    explicit_bad = evaluate_tool_arguments(mismatch_trace, explicit_scenario)

    assert implicit_bad.model_dump(mode="json") == explicit_bad.model_dump(mode="json")
    assert explicit_bad.required_argument_coverage.model_dump() == {
        "numerator": 1,
        "denominator": 1,
        "score": 1.0,
    }
    assert explicit_bad.argument_value_accuracy.model_dump() == {
        "numerator": 0,
        "denominator": 1,
        "score": 0.0,
    }
    assert explicit_bad.argument_validity.model_dump() == {
        "numerator": 0,
        "denominator": 1,
        "score": 0.0,
    }
    assert finding_codes(explicit_bad) == ["argument_value_mismatch"]
    assert explicit_bad.findings[0].argument_path == "/values"


def test_array_level_and_nested_item_constraints_preserve_parity_and_local_early_exit() -> None:
    shared_nested = {
        "items": {
            "type": "array",
            "items": {"type": "string", "const": "x"},
            "minItems": 1,
        },
        "enum": [[["x", "x"]], [["x", "y"], ["x", "z"]]],
    }
    shared_sibling = {
        "items": {"type": "integer", "const": 1},
        "enum": [[1, 1], [2, 3]],
    }
    implicit_scenario = set_schema(
        {
            "type": "object",
            "properties": {
                "nested": shared_nested,
                "sibling": shared_sibling,
            },
            "required": ["nested", "sibling"],
        }
    )
    explicit_scenario = set_schema(
        {
            "type": "object",
            "properties": {
                "nested": {"type": "array", **shared_nested},
                "sibling": {"type": "array", **shared_sibling},
            },
            "required": ["nested", "sibling"],
        }
    )
    trace = make_trace(
        [
            make_call(
                "c1",
                "weather",
                1,
                {"nested": [["x", "y"], ["x", "z"]], "sibling": [2, 3]},
            )
        ]
    )

    implicit_result = evaluate_tool_arguments(trace, implicit_scenario)
    explicit_result = evaluate_tool_arguments(trace, explicit_scenario)

    assert implicit_result.model_dump(mode="json") == explicit_result.model_dump(mode="json")
    assert explicit_result.required_argument_coverage.model_dump() == {
        "numerator": 2,
        "denominator": 2,
        "score": 1.0,
    }
    assert explicit_result.argument_value_accuracy.model_dump() == {
        "numerator": 0,
        "denominator": 2,
        "score": 0.0,
    }
    assert explicit_result.argument_validity.model_dump() == {
        "numerator": 0,
        "denominator": 1,
        "score": 0.0,
    }
    assert [(f.argument_path, f.code) for f in explicit_result.findings] == [
        ("/nested/0/1", "argument_value_mismatch"),
        ("/sibling/0", "argument_value_mismatch"),
    ]


def test_explicit_object_with_array_markers_and_numeric_key_resolves_tolerances() -> None:
    current_scenario = set_schema(
        {
            "type": "object",
            "properties": {
                "location": {
                    "type": "object",
                    "properties": {
                        "amount": {"type": "number", "const": 1},
                        "0": {"type": "number", "const": 10},
                    },
                    "required": ["amount", "0"],
                    "additionalProperties": False,
                    "items": {"type": "number", "const": 99},
                    "minItems": 1,
                    "maxItems": 2,
                }
            },
            "required": ["location"],
        }
    )
    current_scenario.expected_tool_interactions[0].numeric_tolerances = [
        NumericTolerance(path="/location/amount", tolerance=0.1),
        NumericTolerance(path="/location/0", tolerance=0.5),
    ]
    current_scenario = BenchmarkScenario.model_validate(current_scenario.model_dump())

    within = make_trace([make_call("c1", "weather", 1, {"location": {"amount": 1.1, "0": 10.5}})])
    within_result = evaluate_tool_arguments(within, current_scenario)
    assert within_result.argument_value_accuracy.model_dump() == {
        "numerator": 2,
        "denominator": 2,
        "score": 1.0,
    }
    assert within_result.argument_validity.score == 1.0
    assert within_result.findings == []

    outside = make_trace([make_call("c1", "weather", 1, {"location": {"amount": 1.2, "0": 10.6}})])
    outside_result = evaluate_tool_arguments(outside, current_scenario)
    assert outside_result.argument_value_accuracy.model_dump() == {
        "numerator": 0,
        "denominator": 2,
        "score": 0.0,
    }
    assert outside_result.argument_validity.score == 0.0
    assert [(f.argument_path, f.code) for f in outside_result.findings] == [
        ("/location/0", "numeric_tolerance_exceeded"),
        ("/location/amount", "numeric_tolerance_exceeded"),
    ]


def test_explicit_array_with_object_markers_resolves_tolerance_via_items() -> None:
    current_scenario = set_schema(
        {
            "type": "object",
            "properties": {
                "values": {
                    "type": "array",
                    "properties": {"0": {"type": "number", "const": 99}},
                    "items": {"type": "number", "const": 1},
                }
            },
            "required": ["values"],
        }
    )
    current_scenario.expected_tool_interactions[0].numeric_tolerances = [
        NumericTolerance(path="/values/0", tolerance=0.1)
    ]
    current_scenario = BenchmarkScenario.model_validate(current_scenario.model_dump())

    within = make_trace([make_call("c1", "weather", 1, {"values": [1.05]})])
    within_result = evaluate_tool_arguments(within, current_scenario)
    assert within_result.argument_value_accuracy.score == 1.0
    assert within_result.argument_validity.score == 1.0
    assert within_result.findings == []

    outside = make_trace([make_call("c1", "weather", 1, {"values": [1.2]})])
    outside_result = evaluate_tool_arguments(outside, current_scenario)
    assert outside_result.argument_value_accuracy.score == 0.0
    assert outside_result.argument_validity.score == 0.0
    assert [(f.argument_path, f.code) for f in outside_result.findings] == [
        ("/values/0", "numeric_tolerance_exceeded")
    ]
