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
from evalforge.evaluators.state_consistency import evaluate_state_consistency
from evalforge.loaders import load_benchmark

ROOT = Path(__file__).resolve().parents[2]
SCENARIO_PATH = ROOT / "benchmarks" / "task_completion" / "weather-chennai-convert-001.json"
TRACE_PATH = ROOT / "tests" / "fixtures" / "weather_trace.json"


def base_scenario() -> BenchmarkScenario:
    return load_benchmark(SCENARIO_PATH)


def base_trace_data() -> dict:
    return json.loads(TRACE_PATH.read_text(encoding="utf-8"))


def finding_codes(result) -> list[str]:
    return [finding.code for finding in result.findings]


def test_weather_fixture_passes_all_state_metrics() -> None:
    trace = Trace.model_validate(base_trace_data())
    result = evaluate_state_consistency(trace, base_scenario())

    assert result.status == "completed"
    assert result.state_check_accuracy.model_dump() == {
        "numerator": 1,
        "denominator": 1,
        "score": 1.0,
    }
    assert result.response_state_consistency.model_dump() == {
        "numerator": 1,
        "denominator": 1,
        "score": 1.0,
    }
    assert result.state_attribution_compliance.model_dump() == {
        "numerator": 3,
        "denominator": 3,
        "score": 1.0,
    }
    assert result.findings == []
    assert result.not_evaluated_reasons == []


def test_missing_state_value_and_response_mismatch() -> None:
    data = base_trace_data()
    data["events"][2]["data"]["changes"] = [
        {"path": "/weather/city", "operation": "set", "value": "Chennai", "source_call_id": "c1"}
    ]
    trace = Trace.model_validate(data)

    result = evaluate_state_consistency(trace, base_scenario())

    assert result.status == "completed"
    assert result.state_check_accuracy.model_dump() == {
        "numerator": 0,
        "denominator": 1,
        "score": 0.0,
    }
    assert result.response_state_consistency.model_dump() == {
        "numerator": 0,
        "denominator": 1,
        "score": 0.0,
    }
    assert result.state_attribution_compliance.score == 1.0
    assert finding_codes(result) == ["missing_state_value", "response_state_mismatch"]


def test_state_value_mismatch_and_bool_int_strictness() -> None:
    data = base_trace_data()
    data["events"][2]["data"]["changes"][2]["value"] = 33
    trace = Trace.model_validate(data)

    result = evaluate_state_consistency(trace, base_scenario())

    assert result.state_check_accuracy.score == 0.0
    assert result.response_state_consistency.score == 0.0
    assert finding_codes(result) == ["response_state_mismatch", "state_value_mismatch"]

    bool_scenario = base_scenario()
    bool_trace = base_trace_data()
    bool_trace["events"][1]["data"]["result"]["temperature_c"] = 1
    bool_trace["events"][2]["data"]["changes"][2]["value"] = True
    bool_trace["final_response"]["data"]["temperature_c"] = True
    bool_result = evaluate_state_consistency(Trace.model_validate(bool_trace), bool_scenario)
    assert bool_result.state_check_accuracy.score == 0.0
    assert finding_codes(bool_result) == ["state_value_mismatch"]


def test_multiple_state_updates_and_delete_operation() -> None:
    data = base_trace_data()
    data["events"].append(
        {
            "event_id": "e4",
            "sequence": 4,
            "type": "state_update",
            "data": {
                "changes": [
                    {
                        "path": "/weather/temperature_c",
                        "operation": "set",
                        "value": 99,
                        "source_call_id": "c1",
                    }
                ]
            },
        }
    )
    data["events"].append(
        {
            "event_id": "e5",
            "sequence": 5,
            "type": "state_update",
            "data": {
                "changes": [
                    {
                        "path": "/weather/temperature_c",
                        "operation": "delete",
                    }
                ]
            },
        }
    )
    deleted_result = evaluate_state_consistency(Trace.model_validate(data), base_scenario())
    assert deleted_result.state_check_accuracy.score == 0.0
    assert finding_codes(deleted_result) == ["missing_state_value", "response_state_mismatch"]

    data["events"].append(
        {
            "event_id": "e6",
            "sequence": 6,
            "type": "state_update",
            "data": {
                "changes": [
                    {
                        "path": "/weather/temperature_c",
                        "operation": "set",
                        "value": 32,
                        "source_call_id": "c1",
                    }
                ]
            },
        }
    )
    restored_result = evaluate_state_consistency(Trace.model_validate(data), base_scenario())
    assert restored_result.state_check_accuracy.score == 1.0
    assert restored_result.response_state_consistency.score == 1.0
    assert restored_result.findings == []


def test_escaped_json_pointer_and_array_state_paths() -> None:
    scenario_data = base_scenario().model_dump()
    scenario_data["expected_tool_interactions"][0]["expected_result"]["result"] = {
        "a/b": [{"k~1": 10}]
    }
    scenario_data["expected_outcome"]["response"]["required_facts"] = []
    scenario_data["expected_outcome"]["state_checks"] = [
        {
            "source_interaction_id": "weather_lookup",
            "source_path": "/a~1b/0/k~01",
            "state_path": "/readings/0/val~1key~0",
            "response_path": "/temp~1val",
        }
    ]
    scenario = BenchmarkScenario.model_validate(scenario_data)

    trace_data = base_trace_data()
    trace_data["events"][1]["data"]["result"] = {"a/b": [{"k~1": 10}]}
    trace_data["events"][2]["data"]["changes"] = [
        {"path": "/readings", "operation": "set", "value": []},
        {
            "path": "/readings/0/val~1key~0",
            "operation": "set",
            "value": 10,
            "source_call_id": "c1",
        },
    ]
    trace_data["final_response"]["data"] = {"temp/val": 10}
    result = evaluate_state_consistency(Trace.model_validate(trace_data), scenario)

    assert result.status == "completed"
    assert result.state_check_accuracy.score == 1.0
    assert result.response_state_consistency.score == 1.0
    assert result.findings == []


def test_invalid_state_attribution_against_expected_interaction() -> None:
    scenario_data = base_scenario().model_dump()
    scenario_data["available_tools"].append(copy.deepcopy(scenario_data["available_tools"][0]))
    scenario_data["available_tools"][1]["name"] = "weather.secondary"
    scenario_data["expected_tool_interactions"].append(
        {
            "id": "secondary_lookup",
            "tool_name": "weather.secondary",
            "required": False,
            "arguments_exact": {"city": "Chennai"},
            "expected_result": {"status": "success", "result": {"ok": True}},
        }
    )
    scenario = BenchmarkScenario.model_validate(scenario_data)

    trace_data = base_trace_data()
    trace_data["events"] = [
        trace_data["events"][0],
        trace_data["events"][1],
        {
            "event_id": "e3",
            "sequence": 3,
            "type": "tool_call",
            "data": {
                "call_id": "c2",
                "operation_id": "secondary",
                "attempt": 1,
                "scenario_interaction_id": "secondary_lookup",
                "tool_name": "weather.secondary",
                "arguments": {"city": "Chennai"},
            },
        },
        {
            "event_id": "e4",
            "sequence": 4,
            "type": "tool_result",
            "data": {"call_id": "c2", "status": "success", "result": {"ok": True}},
        },
        {
            "event_id": "e5",
            "sequence": 5,
            "type": "state_update",
            "data": {
                "changes": [
                    {
                        "path": "/weather/temperature_c",
                        "operation": "set",
                        "value": 32,
                        "source_call_id": "c2",
                    }
                ]
            },
        },
    ]

    result = evaluate_state_consistency(Trace.model_validate(trace_data), scenario)

    assert result.state_check_accuracy.score == 1.0
    assert result.state_attribution_compliance.model_dump() == {
        "numerator": 0,
        "denominator": 1,
        "score": 0.0,
    }
    assert finding_codes(result) == ["invalid_state_attribution"]
    assert result.findings[0].call_id == "c2"
    assert result.findings[0].interaction_id == "weather_lookup"


def test_state_instrumentation_unavailable_is_not_evaluated() -> None:
    data = base_trace_data()
    data["state_instrumentation"] = "unavailable"
    data["events"] = data["events"][:2]
    trace = Trace.model_validate(data)

    result = evaluate_state_consistency(trace, base_scenario())

    assert result.status == "not_evaluated"
    assert result.state_check_accuracy.score is None
    assert result.response_state_consistency.score is None
    assert result.state_attribution_compliance.score is None
    assert finding_codes(result) == ["state_instrumentation_unavailable"]
    assert result.not_evaluated_reasons == [
        "State instrumentation is unavailable for a scenario with state checks."
    ]


def test_partial_trace_does_not_infer_final_state_consistency() -> None:
    no_state_data = base_trace_data()
    no_state_data["capture_status"] = "partial"
    no_state_data["events"] = no_state_data["events"][:2]
    no_state_result = evaluate_state_consistency(
        Trace.model_validate(no_state_data),
        base_scenario(),
    )
    assert no_state_result.status == "not_evaluated"
    assert no_state_result.state_check_accuracy.score is None
    assert no_state_result.response_state_consistency.score is None
    assert no_state_result.state_attribution_compliance.score is None

    with_state_data = base_trace_data()
    with_state_data["capture_status"] = "partial"
    with_state_result = evaluate_state_consistency(
        Trace.model_validate(with_state_data),
        base_scenario(),
    )
    assert with_state_result.status == "partially_evaluated"
    assert with_state_result.state_check_accuracy.score is None
    assert with_state_result.response_state_consistency.score is None
    assert with_state_result.state_attribution_compliance.model_dump() == {
        "numerator": 3,
        "denominator": 3,
        "score": 1.0,
    }
    assert with_state_result.findings == []
    assert with_state_result.not_evaluated_reasons == [
        "Partial trace capture prevents evaluating final observable state checks."
    ]


def test_missing_and_ambiguous_source_interactions() -> None:
    empty_trace_data = base_trace_data()
    empty_trace_data["events"] = []
    missing_result = evaluate_state_consistency(
        Trace.model_validate(empty_trace_data),
        base_scenario(),
    )
    assert missing_result.status == "completed"
    assert missing_result.state_check_accuracy.score == 0.0
    assert missing_result.response_state_consistency.score == 0.0
    assert finding_codes(missing_result) == ["missing_state_source", "response_state_mismatch"]

    untagged_data = base_trace_data()
    untagged_data["events"][0]["data"].pop("scenario_interaction_id")
    untagged_result = evaluate_state_consistency(
        Trace.model_validate(untagged_data),
        base_scenario(),
    )
    assert untagged_result.status == "partially_evaluated"
    assert untagged_result.state_check_accuracy.score is None
    assert untagged_result.state_attribution_compliance.score == 1.0
    assert finding_codes(untagged_result) == ["ambiguous_state_source"]


def test_zero_state_checks_and_validation_contracts() -> None:
    no_checks_scenario = base_scenario()
    no_checks_scenario.expected_outcome.state_checks = []
    no_attr_trace = base_trace_data()
    no_attr_trace["events"][2]["data"]["changes"][0].pop("source_call_id")
    no_attr_trace["events"][2]["data"]["changes"][1].pop("source_call_id")
    no_attr_trace["events"][2]["data"]["changes"][2].pop("source_call_id")
    zero_result = evaluate_state_consistency(
        Trace.model_validate(no_attr_trace),
        no_checks_scenario,
    )
    assert zero_result.status == "not_evaluated"
    assert zero_result.state_check_accuracy.score is None
    assert zero_result.response_state_consistency.score is None
    assert zero_result.state_attribution_compliance.score is None

    with pytest.raises(TypeError, match="Trace"):
        evaluate_state_consistency({}, base_scenario())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="BenchmarkScenario"):
        evaluate_state_consistency(Trace.model_validate(base_trace_data()), {})  # type: ignore[arg-type]

    unknown_interaction = Trace.model_validate(base_trace_data())
    unknown_interaction.events[0].data.scenario_interaction_id = "unknown"  # type: ignore[union-attr]
    with pytest.raises(UnknownScenarioInteractionError):
        evaluate_state_consistency(unknown_interaction, base_scenario())

    mutated = Trace.model_validate(base_trace_data())
    mutated.events[1].sequence = 1
    with pytest.raises(ValidationError):
        evaluate_state_consistency(mutated, base_scenario())

    mismatch_scenario = base_scenario()
    mismatch_scenario.available_tools.append(copy.deepcopy(mismatch_scenario.available_tools[0]))
    mismatch_scenario.available_tools[1].name = "weather.forecast"
    mismatch_trace = Trace.model_validate(base_trace_data())
    mismatch_trace.events[0].data.tool_name = "weather.forecast"  # type: ignore[union-attr]
    mismatch_result = evaluate_state_consistency(mismatch_trace, mismatch_scenario)
    assert mismatch_result.status == "not_evaluated"
    assert mismatch_result.findings == []


def test_deterministic_sorting_and_json_round_trip() -> None:
    trace = Trace.model_validate(base_trace_data())
    first = evaluate_state_consistency(trace, base_scenario())
    second = evaluate_state_consistency(trace, base_scenario())

    assert first.model_dump() == second.model_dump()
    restored = json.loads(first.model_dump_json())
    assert restored["evaluator_name"] == "state_consistency"
    assert restored["evaluator_version"] == "1.0"
    assert type(first).model_validate_json(first.model_dump_json()) == first
