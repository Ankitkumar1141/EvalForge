import copy
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from evalforge import (
    BenchmarkScenario,
    Trace,
    collect_trace_warnings,
    load_benchmark,
    validate_trace_against_scenario,
)
from evalforge.schemas import (
    MAX_EVENT_COUNT,
    MAX_TRACE_BYTES,
    NumericCheck,
    TaskInput,
)

ROOT = Path(__file__).resolve().parents[1]
SCENARIO_PATH = ROOT / "benchmarks" / "task_completion" / "weather-chennai-convert-001.json"
TRACE_PATH = ROOT / "tests" / "fixtures" / "weather_trace.json"


def scenario_data() -> dict:
    return json.loads(SCENARIO_PATH.read_text(encoding="utf-8"))


def trace_data() -> dict:
    return json.loads(TRACE_PATH.read_text(encoding="utf-8"))


def test_loads_weather_scenario_and_trace() -> None:
    scenario = load_benchmark(SCENARIO_PATH)
    trace = Trace.model_validate(trace_data())

    validate_trace_against_scenario(trace, scenario)

    assert scenario.scenario_id == trace.scenario_id


def test_missing_required_scenario_field_is_rejected() -> None:
    data = scenario_data()
    del data["execution_policy"]

    with pytest.raises(ValidationError, match="execution_policy"):
        BenchmarkScenario.model_validate(data)


def test_unknown_event_type_is_rejected() -> None:
    data = trace_data()
    data["events"][0]["type"] = "agent_thought"

    with pytest.raises(ValidationError, match="union_tag_invalid"):
        Trace.model_validate(data)


def test_unsupported_schema_version_is_rejected() -> None:
    data = trace_data()
    data["schema_version"] = "2.0"

    with pytest.raises(ValidationError, match="schema_version"):
        Trace.model_validate(data)


def test_unknown_fields_are_rejected_on_trace_scenario_and_nested_model() -> None:
    trace = trace_data()
    trace["unexpected"] = True
    with pytest.raises(ValidationError, match="unexpected"):
        Trace.model_validate(trace)

    scenario = scenario_data()
    scenario["unexpected"] = True
    with pytest.raises(ValidationError, match="unexpected"):
        BenchmarkScenario.model_validate(scenario)

    with pytest.raises(ValidationError, match="unexpected"):
        TaskInput.model_validate(
            {
                "prompt": "Task",
                "instructions": [],
                "unexpected": True,
            }
        )


def test_duplicate_event_ids_are_rejected() -> None:
    data = trace_data()
    data["events"][1]["event_id"] = data["events"][0]["event_id"]

    with pytest.raises(ValidationError, match="duplicate event_id"):
        Trace.model_validate(data)


def test_duplicate_call_ids_are_rejected() -> None:
    data = trace_data()
    second_call = copy.deepcopy(data["events"][0])
    second_call["event_id"] = "e4"
    second_call["sequence"] = 4
    data["events"].append(second_call)
    data["capture_status"] = "partial"

    with pytest.raises(ValidationError, match="duplicate call_id"):
        Trace.model_validate(data)


def test_result_before_call_is_rejected() -> None:
    data = trace_data()
    data["events"][0], data["events"][1] = data["events"][1], data["events"][0]
    data["events"][0]["sequence"] = 1
    data["events"][1]["sequence"] = 2
    data["events"][2]["sequence"] = 3

    with pytest.raises(ValidationError, match="unknown call_id"):
        Trace.model_validate(data)


def test_retry_attempt_numbers_must_be_contiguous() -> None:
    data = trace_data()
    data["events"] = data["events"][:2]
    data["events"][1]["data"]["status"] = "error"
    data["events"][1]["data"].pop("result")
    data["events"][1]["data"]["error"] = {
        "code": "TEMPORARY",
        "message": "Try again",
        "retryable": True,
    }
    retry = copy.deepcopy(data["events"][0])
    retry["event_id"] = "e3"
    retry["sequence"] = 3
    retry["data"]["call_id"] = "c2"
    retry["data"]["attempt"] = 3
    data["events"].append(retry)
    data["capture_status"] = "partial"

    with pytest.raises(ValidationError, match="increase by exactly 1"):
        Trace.model_validate(data)


def test_retry_cannot_change_tool_name() -> None:
    data = trace_data()
    data["events"] = data["events"][:2]
    data["events"][1]["data"]["status"] = "error"
    data["events"][1]["data"].pop("result")
    data["events"][1]["data"]["error"] = {
        "code": "TEMPORARY",
        "message": "Try again",
        "retryable": True,
    }
    retry = copy.deepcopy(data["events"][0])
    retry["event_id"] = "e3"
    retry["sequence"] = 3
    retry["data"]["call_id"] = "c2"
    retry["data"]["attempt"] = 2
    retry["data"]["tool_name"] = "other_tool"
    data["events"].append(retry)
    data["capture_status"] = "partial"

    with pytest.raises(ValidationError, match="same tool"):
        Trace.model_validate(data)


def test_initial_operation_attempt_must_be_one() -> None:
    data = trace_data()
    data["events"][0]["data"]["attempt"] = 2
    data["capture_status"] = "partial"

    with pytest.raises(ValidationError, match="first attempt.*must be 1"):
        Trace.model_validate(data)


def test_retry_after_error_with_attempt_two_is_valid() -> None:
    data = trace_data()
    call = data["events"][0]
    error = {
        "event_id": "e2",
        "sequence": 2,
        "type": "tool_result",
        "data": {
            "call_id": "c1",
            "status": "error",
            "error": {
                "code": "TEMPORARY",
                "message": "Try again",
                "retryable": True,
            },
        },
    }
    retry = copy.deepcopy(call)
    retry["event_id"] = "e3"
    retry["sequence"] = 3
    retry["data"]["call_id"] = "c2"
    retry["data"]["attempt"] = 2
    retry_result = copy.deepcopy(data["events"][1])
    retry_result["event_id"] = "e4"
    retry_result["sequence"] = 4
    retry_result["data"]["call_id"] = "c2"
    data["events"] = [call, error, retry, retry_result]

    trace = Trace.model_validate(data)

    assert trace.events[2].data.attempt == 2


def test_missing_result_rejected_for_complete_trace() -> None:
    data = trace_data()
    data["events"] = data["events"][:1]

    with pytest.raises(ValidationError, match="without results"):
        Trace.model_validate(data)


def test_duplicate_tool_results_are_rejected() -> None:
    data = trace_data()
    duplicate = copy.deepcopy(data["events"][1])
    duplicate["event_id"] = "e4"
    duplicate["sequence"] = 4
    data["events"].append(duplicate)

    with pytest.raises(ValidationError, match="duplicate tool result"):
        Trace.model_validate(data)


def test_missing_result_in_partial_trace_is_warning_not_success() -> None:
    data = trace_data()
    data["events"] = data["events"][:1]
    data["capture_status"] = "partial"

    trace = Trace.model_validate(data)
    warnings = collect_trace_warnings(trace)

    assert {warning.code for warning in warnings} == {
        "partial_capture",
        "missing_tool_result",
    }


def test_incorrect_argument_type_is_preserved_for_evaluation() -> None:
    data = trace_data()
    data["events"][0]["data"]["arguments"]["city"] = 42

    trace = Trace.model_validate(data)
    scenario = load_benchmark(SCENARIO_PATH)
    validate_trace_against_scenario(trace, scenario)

    assert trace.events[0].data.arguments["city"] == 42
    assert isinstance(trace.events[0].data.arguments["city"], int)


def test_unlisted_tool_is_structurally_valid() -> None:
    data = trace_data()
    data["events"][0]["data"]["tool_name"] = "web.search"
    data["events"][0]["data"].pop("scenario_interaction_id")
    trace = Trace.model_validate(data)
    scenario = load_benchmark(SCENARIO_PATH)

    validate_trace_against_scenario(trace, scenario)


def test_trace_task_must_match_scenario_exactly() -> None:
    data = trace_data()
    data["task"]["prompt"] = "A different task."
    trace = Trace.model_validate(data)
    scenario = load_benchmark(SCENARIO_PATH)

    with pytest.raises(ValueError, match="prompt does not match"):
        validate_trace_against_scenario(trace, scenario)


def test_instructions_must_match_scenario_exactly() -> None:
    data = trace_data()
    data["task"]["instructions"].append("An extra instruction.")
    trace = Trace.model_validate(data)
    scenario = load_benchmark(SCENARIO_PATH)

    with pytest.raises(ValueError, match="instructions do not match"):
        validate_trace_against_scenario(trace, scenario)


def test_state_update_must_reference_prior_successful_result() -> None:
    data = trace_data()
    data["events"][2]["data"]["changes"][0]["source_call_id"] = "missing"

    with pytest.raises(ValidationError, match="prior result"):
        Trace.model_validate(data)


def test_state_update_cannot_reference_failed_result() -> None:
    data = trace_data()
    data["events"][1]["data"]["status"] = "error"
    data["events"][1]["data"].pop("result")
    data["events"][1]["data"]["error"] = {
        "code": "FAILED",
        "message": "No result",
        "retryable": False,
    }

    with pytest.raises(ValidationError, match="cannot cite a failed"):
        Trace.model_validate(data)


def test_state_updates_rejected_when_instrumentation_is_unavailable() -> None:
    data = trace_data()
    data["state_instrumentation"] = "unavailable"

    with pytest.raises(ValidationError, match="cannot be present"):
        Trace.model_validate(data)


def test_state_check_warning_when_instrumentation_is_unavailable() -> None:
    data = trace_data()
    data["state_instrumentation"] = "unavailable"
    data["events"] = data["events"][:2]
    trace = Trace.model_validate(data)
    scenario = load_benchmark(SCENARIO_PATH)

    warnings = collect_trace_warnings(trace, scenario)

    assert any(warning.code == "state_instrumentation_unavailable" for warning in warnings)


def test_json_round_trip() -> None:
    trace = Trace.model_validate(trace_data())

    restored = Trace.model_validate_json(trace.model_dump_json())

    assert restored == trace


def test_event_payload_size_limit() -> None:
    data = trace_data()
    data["events"][0]["data"]["arguments"]["large"] = "x" * (256 * 1024)

    with pytest.raises(ValidationError, match="event 1 data exceeds"):
        Trace.model_validate(data)


def test_event_count_boundary() -> None:
    data = trace_data()
    data["capture_status"] = "complete"
    data["state_instrumentation"] = "captured"
    data["events"] = [
        {
            "event_id": f"state-{index}",
            "sequence": index,
            "type": "state_update",
            "data": {
                "changes": [
                    {
                        "path": f"/state/value-{index}",
                        "operation": "set",
                        "value": index,
                    }
                ]
            },
        }
        for index in range(1, MAX_EVENT_COUNT + 1)
    ]
    data["final_response"] = None

    accepted = Trace.model_validate(data)
    assert len(accepted.events) == MAX_EVENT_COUNT

    data["events"].append(
        {
            "event_id": f"state-{MAX_EVENT_COUNT + 1}",
            "sequence": MAX_EVENT_COUNT + 1,
            "type": "state_update",
            "data": {
                "changes": [
                    {
                        "path": f"/state/value-{MAX_EVENT_COUNT + 1}",
                        "operation": "delete",
                    }
                ]
            },
        }
    )

    with pytest.raises(ValidationError, match="10000"):
        Trace.model_validate(data)


def test_trace_nesting_limit() -> None:
    data = trace_data()
    nested: dict = {}
    cursor = nested
    for _level in range(40):
        cursor["nested"] = {}
        cursor = cursor["nested"]
    data["events"][0]["data"]["arguments"]["deep"] = nested

    with pytest.raises(ValidationError, match="nesting exceeds"):
        Trace.model_validate(data)


def test_total_trace_size_limit() -> None:
    data = trace_data()
    data["task"]["prompt"] = "x" * MAX_TRACE_BYTES

    with pytest.raises(ValidationError, match="trace exceeds"):
        Trace.model_validate(data)


def test_invalid_json_pointer_is_rejected() -> None:
    data = scenario_data()
    data["expected_outcome"]["response"]["required_fields"] = ["/temperature~2f"]

    with pytest.raises(ValidationError, match="invalid '~' escape"):
        BenchmarkScenario.model_validate(data)


def test_negative_numeric_tolerance_is_rejected() -> None:
    data = scenario_data()
    data["expected_outcome"]["response"]["numeric_checks"][0]["tolerance"] = -0.1

    with pytest.raises(ValidationError, match="non-negative"):
        BenchmarkScenario.model_validate(data)


def test_scenario_rejects_argument_schema_with_missing_required_property() -> None:
    data = scenario_data()
    data["available_tools"][0]["arguments_schema"]["required"] = ["unknown"]

    with pytest.raises(ValidationError, match="required entries must exist"):
        BenchmarkScenario.model_validate(data)


def test_scenario_rejects_ambiguous_untyped_object_and_array_schema() -> None:
    data = scenario_data()
    interaction = data["expected_tool_interactions"][0]
    interaction.pop("arguments_exact")
    interaction["arguments_schema"] = {
        "type": "object",
        "properties": {
            "location": {
                "properties": {},
                "items": {"const": "x"},
            }
        },
        "required": ["location"],
    }

    with pytest.raises(ValidationError, match="combine implicit object and array"):
        BenchmarkScenario.model_validate(data)


@pytest.mark.parametrize(
    "nested_schema",
    [
        {
            "type": "object",
            "properties": {},
            "items": {"const": "x"},
        },
        {
            "type": "array",
            "properties": {},
            "items": {"const": "x"},
        },
    ],
)
def test_explicit_type_remains_authoritative_for_mixed_schema_markers(
    nested_schema: dict,
) -> None:
    data = scenario_data()
    interaction = data["expected_tool_interactions"][0]
    interaction.pop("arguments_exact")
    interaction["arguments_schema"] = {
        "type": "object",
        "properties": {"value": nested_schema},
        "required": ["value"],
    }

    validated = BenchmarkScenario.model_validate(data)

    assert validated.expected_tool_interactions[0].arguments_schema is not None


def test_numeric_tolerance_respects_explicit_type_over_mixed_markers() -> None:
    data = scenario_data()
    interaction = data["expected_tool_interactions"][0]
    interaction.pop("arguments_exact")
    interaction["arguments_schema"] = {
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
    interaction["numeric_tolerances"] = [
        {"path": "/location/amount", "tolerance": 0.1},
        {"path": "/location/0", "tolerance": 0.5},
    ]

    validated = BenchmarkScenario.model_validate(data)
    assert len(validated.expected_tool_interactions[0].numeric_tolerances) == 2

    array_data = scenario_data()
    array_interaction = array_data["expected_tool_interactions"][0]
    array_interaction.pop("arguments_exact")
    array_interaction["arguments_schema"] = {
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
    array_interaction["numeric_tolerances"] = [{"path": "/values/0", "tolerance": 0.1}]
    validated_array = BenchmarkScenario.model_validate(array_data)
    assert len(validated_array.expected_tool_interactions[0].numeric_tolerances) == 1


@pytest.mark.parametrize(
    ("schema", "pointer"),
    [
        (
            {
                "type": "object",
                "properties": {
                    "value": {
                        "type": "string",
                        "properties": {"amount": {"type": "number", "const": 1}},
                    }
                },
            },
            "/value/amount",
        ),
        (
            {
                "type": "object",
                "properties": {
                    "value": {
                        "type": "number",
                        "items": {"type": "number", "const": 1},
                    }
                },
            },
            "/value/0",
        ),
    ],
)
def test_numeric_tolerance_rejects_explicit_scalar_with_structural_markers(
    schema: dict,
    pointer: str,
) -> None:
    data = scenario_data()
    interaction = data["expected_tool_interactions"][0]
    interaction.pop("arguments_exact")
    interaction["arguments_schema"] = schema
    interaction["numeric_tolerances"] = [{"path": pointer, "tolerance": 0.1}]

    with pytest.raises(ValidationError, match="does not resolve"):
        BenchmarkScenario.model_validate(data)


def test_scenario_rejects_required_fact_path_missing_from_fixture() -> None:
    data = scenario_data()
    data["expected_outcome"]["response"]["required_facts"][0]["source_path"] = "/missing"

    with pytest.raises(ValidationError, match="does not exist in expected result"):
        BenchmarkScenario.model_validate(data)


def test_numeric_boolean_is_rejected() -> None:
    data = scenario_data()
    data["expected_outcome"]["response"]["numeric_checks"][0]["expected"] = True

    with pytest.raises(ValidationError):
        BenchmarkScenario.model_validate(data)


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf")],
)
def test_numeric_check_rejects_non_finite_values_directly(value: float) -> None:
    with pytest.raises(ValidationError, match="finite"):
        NumericCheck.model_validate(
            {
                "path": "/temperature_f",
                "expected": value,
                "tolerance": 0.1,
            }
        )


def test_numeric_check_accepts_finite_values_directly() -> None:
    check = NumericCheck.model_validate(
        {
            "path": "/temperature_f",
            "expected": 89.6,
            "tolerance": 0.1,
        }
    )

    assert check.expected == 89.6
    assert check.tolerance == 0.1


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf")],
)
def test_numeric_check_rejects_non_finite_values_in_json(
    tmp_path: Path,
    value: float,
) -> None:
    data = scenario_data()
    numeric = data["expected_outcome"]["response"]["numeric_checks"][0]
    numeric["expected"] = value
    numeric_path = tmp_path / "scenario.json"
    numeric_path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises((ValidationError, ValueError)):
        load_benchmark(numeric_path)


def test_concurrent_independent_calls_can_interleave_results() -> None:
    data = trace_data()
    first_call = data["events"][0]
    first_result = data["events"][1]
    second_call = copy.deepcopy(first_call)
    second_call["event_id"] = "e2"
    second_call["sequence"] = 2
    second_call["data"]["call_id"] = "c2"
    second_call["data"]["operation_id"] = "other_operation"
    second_call["data"]["scenario_interaction_id"] = None
    second_call["data"]["tool_name"] = "weather.lookup"
    result_two = copy.deepcopy(first_result)
    result_two["event_id"] = "e3"
    result_two["sequence"] = 3
    result_two["data"]["call_id"] = "c2"
    result_one = copy.deepcopy(first_result)
    result_one["event_id"] = "e4"
    result_one["sequence"] = 4
    result_one["data"]["call_id"] = "c1"
    state_update = data["events"][2]
    state_update["event_id"] = "e5"
    state_update["sequence"] = 5
    data["events"] = [first_call, second_call, result_two, result_one, state_update]

    trace = Trace.model_validate(data)

    assert len(trace.events) == 5


def test_sensitive_values_are_warned_without_echoing_them() -> None:
    data = trace_data()
    data["events"][0]["data"]["arguments"]["api_key"] = "secret-value"
    trace = Trace.model_validate(data)

    warning = next(
        warning
        for warning in collect_trace_warnings(trace)
        if warning.code == "possible_sensitive_value"
    )

    assert "secret-value" not in warning.message
