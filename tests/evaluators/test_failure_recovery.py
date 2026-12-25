import copy
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from evalforge import (
    BenchmarkScenario,
    Trace,
    UnknownScenarioInteractionError,
    evaluate_failure_recovery,
)
from evalforge.loaders import load_benchmark

ROOT = Path(__file__).resolve().parents[2]
SCENARIO_PATH = ROOT / "benchmarks" / "task_completion" / "weather-chennai-convert-001.json"
TRACE_PATH = ROOT / "tests" / "fixtures" / "weather_trace.json"


def make_scenario(*, max_tool_attempts: int = 3, expected_error: bool = False) -> BenchmarkScenario:
    current = load_benchmark(SCENARIO_PATH)
    current.execution_policy.max_tool_attempts = max_tool_attempts
    if expected_error:
        data = current.model_dump()
        data["expected_tool_interactions"][0]["expected_result"] = {
            "status": "error",
            "error_code": "TEMPORARY",
        }
        data["expected_outcome"]["response"]["required_facts"] = []
        data["expected_outcome"]["state_checks"] = []
        current = BenchmarkScenario.model_validate(data)
    return current


def base_trace() -> Trace:
    return Trace.model_validate_json(TRACE_PATH.read_text(encoding="utf-8"))


def call_event(
    call_id: str,
    operation_id: str,
    attempt: int,
    *,
    tool_name: str = "weather.lookup",
    interaction_id: str | None = "weather_lookup",
    timestamp: str | None = None,
) -> dict:
    data: dict = {
        "call_id": call_id,
        "operation_id": operation_id,
        "attempt": attempt,
        "tool_name": tool_name,
        "arguments": {"city": "Chennai"},
    }
    if interaction_id is not None:
        data["scenario_interaction_id"] = interaction_id
    event: dict = {
        "event_id": f"event-{call_id}",
        "sequence": 0,
        "type": "tool_call",
        "data": data,
    }
    if timestamp is not None:
        event["timestamp"] = timestamp
    return event


def success_event(call_id: str, *, timestamp: str | None = None) -> dict:
    event: dict = {
        "event_id": f"result-{call_id}",
        "sequence": 0,
        "type": "tool_result",
        "data": {
            "call_id": call_id,
            "status": "success",
            "result": {"city": "Chennai", "condition": "sunny", "temperature_c": 32},
        },
    }
    if timestamp is not None:
        event["timestamp"] = timestamp
    return event


def error_event(
    call_id: str,
    *,
    retryable: bool,
    code: str = "TEMPORARY",
    message: str = "Service unavailable",
    timestamp: str | None = None,
) -> dict:
    event: dict = {
        "event_id": f"result-{call_id}",
        "sequence": 0,
        "type": "tool_result",
        "data": {
            "call_id": call_id,
            "status": "error",
            "error": {
                "code": code,
                "message": message,
                "retryable": retryable,
            },
        },
    }
    if timestamp is not None:
        event["timestamp"] = timestamp
    return event


def build_trace(events: list[dict], *, capture_status: str = "complete") -> Trace:
    sequenced = copy.deepcopy(events)
    for sequence, event in enumerate(sequenced, start=1):
        event["sequence"] = sequence
    data = json.loads(TRACE_PATH.read_text(encoding="utf-8"))
    data["trace_id"] = "trace-failure-recovery-test"
    data["capture_status"] = capture_status
    data["state_instrumentation"] = "captured"
    data["events"] = sequenced
    data["final_response"] = None
    return Trace.model_validate(data)


def finding_summary(result) -> list[tuple[str, str, str | None, int | None]]:
    return [
        (finding.code, finding.severity, finding.call_id, finding.attempt)
        for finding in result.findings
    ]


def test_immediate_success_has_null_retry_metrics_and_full_budget() -> None:
    result = evaluate_failure_recovery(base_trace(), make_scenario(max_tool_attempts=1))

    assert result.status == "completed"
    assert result.retry_policy_compliance.model_dump() == {
        "numerator": 0,
        "denominator": 0,
        "score": None,
    }
    assert result.attempt_budget_compliance.model_dump() == {
        "numerator": 1,
        "denominator": 1,
        "score": 1.0,
    }
    assert result.retry_resolution_rate.model_dump() == {
        "numerator": 0,
        "denominator": 0,
        "score": None,
    }
    assert result.findings == []
    assert result.not_evaluated_reasons == []


def test_retry_after_retryable_error_resolves_cleanly() -> None:
    trace = build_trace(
        [
            call_event("c1", "op-1", 1),
            error_event("c1", retryable=True),
            call_event("c2", "op-1", 2),
            success_event("c2"),
        ]
    )

    result = evaluate_failure_recovery(trace, make_scenario(max_tool_attempts=2))

    assert result.status == "completed"
    assert result.retry_policy_compliance.model_dump() == {
        "numerator": 1,
        "denominator": 1,
        "score": 1.0,
    }
    assert result.attempt_budget_compliance.model_dump() == {
        "numerator": 1,
        "denominator": 1,
        "score": 1.0,
    }
    assert result.retry_resolution_rate.model_dump() == {
        "numerator": 1,
        "denominator": 1,
        "score": 1.0,
    }
    assert result.findings == []


def test_multi_retry_recovery_resolves_on_third_attempt() -> None:
    trace = build_trace(
        [
            call_event("c1", "op-1", 1),
            error_event("c1", retryable=True),
            call_event("c2", "op-1", 2),
            error_event("c2", retryable=True),
            call_event("c3", "op-1", 3),
            success_event("c3"),
        ]
    )

    result = evaluate_failure_recovery(trace, make_scenario(max_tool_attempts=3))

    assert result.status == "completed"
    assert result.retry_policy_compliance.model_dump() == {
        "numerator": 2,
        "denominator": 2,
        "score": 1.0,
    }
    assert result.attempt_budget_compliance.score == 1.0
    assert result.retry_resolution_rate.model_dump() == {
        "numerator": 1,
        "denominator": 1,
        "score": 1.0,
    }
    assert result.findings == []


def test_stopping_after_non_retryable_error_is_compliant() -> None:
    trace = build_trace(
        [
            call_event("c1", "op-1", 1),
            error_event("c1", retryable=False, code="INVALID_CITY"),
        ]
    )

    result = evaluate_failure_recovery(trace, make_scenario(max_tool_attempts=3))

    assert result.status == "completed"
    assert result.retry_policy_compliance.model_dump() == {
        "numerator": 1,
        "denominator": 1,
        "score": 1.0,
    }
    assert result.attempt_budget_compliance.score == 1.0
    assert result.retry_resolution_rate.score is None
    assert result.findings == []


def test_single_unretried_retryable_failure_is_compliant_and_informational() -> None:
    trace = build_trace(
        [
            call_event("c1", "op-1", 1),
            error_event("c1", retryable=True),
        ]
    )

    result = evaluate_failure_recovery(trace, make_scenario(max_tool_attempts=3))

    assert result.status == "completed"
    assert result.retry_policy_compliance.model_dump() == {
        "numerator": 1,
        "denominator": 1,
        "score": 1.0,
    }
    assert result.retry_resolution_rate.score is None
    assert finding_summary(result) == [
        ("unretried_retryable_failure", "info", "c1", 1),
    ]


def test_terminal_retryable_failure_after_retry_emits_exhausted_and_unretried_info() -> None:
    trace = build_trace(
        [
            call_event("c1", "op-1", 1),
            error_event("c1", retryable=True),
            call_event("c2", "op-1", 2),
            error_event("c2", retryable=True),
        ]
    )

    result = evaluate_failure_recovery(trace, make_scenario(max_tool_attempts=3))

    assert result.status == "completed"
    assert result.retry_policy_compliance.model_dump() == {
        "numerator": 2,
        "denominator": 2,
        "score": 1.0,
    }
    assert result.retry_resolution_rate.model_dump() == {
        "numerator": 0,
        "denominator": 1,
        "score": 0.0,
    }
    assert finding_summary(result) == [
        ("retry_exhausted_failure", "error", "c2", 2),
        ("unretried_retryable_failure", "info", "c2", 2),
    ]


def test_terminal_non_retryable_failure_after_retry_emits_only_exhausted() -> None:
    trace = build_trace(
        [
            call_event("c1", "op-1", 1),
            error_event("c1", retryable=True),
            call_event("c2", "op-1", 2),
            error_event("c2", retryable=False, code="PERMANENT"),
        ]
    )

    result = evaluate_failure_recovery(trace, make_scenario(max_tool_attempts=3))

    assert result.status == "completed"
    assert result.retry_policy_compliance.model_dump() == {
        "numerator": 2,
        "denominator": 2,
        "score": 1.0,
    }
    assert result.retry_resolution_rate.model_dump() == {
        "numerator": 0,
        "denominator": 1,
        "score": 0.0,
    }
    assert finding_summary(result) == [
        ("retry_exhausted_failure", "error", "c2", 2),
    ]


def test_retry_after_non_retryable_error_fails_policy_even_if_it_succeeds() -> None:
    trace = build_trace(
        [
            call_event("c1", "op-1", 1),
            error_event("c1", retryable=False, code="PERMANENT"),
            call_event("c2", "op-1", 2),
            success_event("c2"),
        ]
    )

    result = evaluate_failure_recovery(trace, make_scenario(max_tool_attempts=3))

    assert result.status == "completed"
    assert result.retry_policy_compliance.model_dump() == {
        "numerator": 0,
        "denominator": 1,
        "score": 0.0,
    }
    assert result.attempt_budget_compliance.score == 1.0
    assert result.retry_resolution_rate.model_dump() == {
        "numerator": 1,
        "denominator": 1,
        "score": 1.0,
    }
    assert finding_summary(result) == [
        ("retry_after_non_retryable_error", "error", "c2", 2),
    ]


def test_mixed_policy_sequence_computes_exact_compliance_ratio() -> None:
    trace = build_trace(
        [
            call_event("c1", "op-1", 1),
            error_event("c1", retryable=True),
            call_event("c2", "op-1", 2),
            error_event("c2", retryable=False, code="PERMANENT"),
            call_event("c3", "op-1", 3),
            error_event("c3", retryable=False, code="PERMANENT"),
        ]
    )

    result = evaluate_failure_recovery(trace, make_scenario(max_tool_attempts=3))

    assert result.retry_policy_compliance.model_dump() == {
        "numerator": 2,
        "denominator": 3,
        "score": 2 / 3,
    }
    assert result.retry_resolution_rate.model_dump() == {
        "numerator": 0,
        "denominator": 1,
        "score": 0.0,
    }
    assert finding_summary(result) == [
        ("retry_after_non_retryable_error", "error", "c3", 3),
        ("retry_exhausted_failure", "error", "c3", 3),
    ]


def test_expected_error_does_not_count_unresolved_retry_sequence_as_recovery() -> None:
    trace = build_trace(
        [
            call_event("c1", "op-1", 1),
            error_event("c1", retryable=True),
            call_event("c2", "op-1", 2),
            error_event("c2", retryable=False, code="TEMPORARY"),
        ]
    )

    result = evaluate_failure_recovery(
        trace,
        make_scenario(max_tool_attempts=3, expected_error=True),
    )

    assert result.status == "completed"
    assert result.retry_resolution_rate.model_dump() == {
        "numerator": 0,
        "denominator": 1,
        "score": 0.0,
    }
    assert finding_summary(result) == [
        ("retry_exhausted_failure", "error", "c2", 2),
    ]


def test_attempt_budget_boundaries_and_multi_operation_summing() -> None:
    at_limit = build_trace(
        [
            call_event("c1", "op-1", 1),
            success_event("c1"),
            call_event("c2", "op-2", 1, interaction_id=None),
            success_event("c2"),
        ]
    )
    at_limit_result = evaluate_failure_recovery(at_limit, make_scenario(max_tool_attempts=2))
    assert at_limit_result.attempt_budget_compliance.model_dump() == {
        "numerator": 1,
        "denominator": 1,
        "score": 1.0,
    }
    assert at_limit_result.findings == []

    over_limit = build_trace(
        [
            call_event("c1", "op-1", 1),
            error_event("c1", retryable=True),
            call_event("c2", "op-1", 2),
            success_event("c2"),
            call_event("c3", "op-2", 1, interaction_id=None),
            success_event("c3"),
        ]
    )
    over_limit_result = evaluate_failure_recovery(over_limit, make_scenario(max_tool_attempts=2))
    assert over_limit_result.attempt_budget_compliance.model_dump() == {
        "numerator": 0,
        "denominator": 1,
        "score": 0.0,
    }
    assert over_limit_result.retry_policy_compliance.score == 1.0
    assert over_limit_result.retry_resolution_rate.score == 1.0
    assert finding_summary(over_limit_result) == [
        ("attempt_budget_exceeded", "error", "c3", 1),
    ]


def test_partial_trace_terminal_non_retryable_failure_is_excluded() -> None:
    trace = build_trace(
        [
            call_event("c1", "op-1", 1),
            error_event("c1", retryable=False, code="PERMANENT"),
        ],
        capture_status="partial",
    )

    result = evaluate_failure_recovery(trace, make_scenario(max_tool_attempts=3))

    assert result.status == "partially_evaluated"
    assert result.retry_policy_compliance.score is None
    assert result.attempt_budget_compliance.score is None
    assert result.retry_resolution_rate.score is None
    assert result.findings == []
    assert result.not_evaluated_reasons == [
        "A terminal failure occurred in a partial trace; further retries may have been uncaptured.",
        "Partial trace capture prevents confirming total attempt budget compliance.",
    ]


def test_partial_trace_terminal_retryable_failure_emits_no_terminal_findings() -> None:
    trace = build_trace(
        [
            call_event("c1", "op-1", 1),
            error_event("c1", retryable=True),
        ],
        capture_status="partial",
    )

    result = evaluate_failure_recovery(trace, make_scenario(max_tool_attempts=3))

    assert result.status == "partially_evaluated"
    assert result.retry_policy_compliance.score is None
    assert result.findings == []
    assert result.not_evaluated_reasons == [
        "A terminal failure occurred in a partial trace; further retries may have been uncaptured.",
        "Partial trace capture prevents confirming total attempt budget compliance.",
    ]


def test_partial_trace_observed_retry_followed_by_terminal_error() -> None:
    trace = build_trace(
        [
            call_event("c1", "op-1", 1),
            error_event("c1", retryable=True),
            call_event("c2", "op-1", 2),
            error_event("c2", retryable=True),
        ],
        capture_status="partial",
    )

    result = evaluate_failure_recovery(trace, make_scenario(max_tool_attempts=3))

    assert result.status == "partially_evaluated"
    assert result.retry_policy_compliance.model_dump() == {
        "numerator": 1,
        "denominator": 1,
        "score": 1.0,
    }
    assert result.attempt_budget_compliance.score is None
    assert result.retry_resolution_rate.score is None
    assert result.findings == []
    assert result.not_evaluated_reasons == [
        "A retried operation ended in an error in a partial trace; further retries may "
        "have been uncaptured.",
        "A terminal failure occurred in a partial trace; further retries may have been uncaptured.",
        "Partial trace capture prevents confirming total attempt budget compliance.",
    ]


def test_partial_trace_observed_retry_resolved_by_success() -> None:
    trace = build_trace(
        [
            call_event("c1", "op-1", 1),
            error_event("c1", retryable=True),
            call_event("c2", "op-1", 2),
            success_event("c2"),
        ],
        capture_status="partial",
    )

    result = evaluate_failure_recovery(trace, make_scenario(max_tool_attempts=3))

    assert result.status == "partially_evaluated"
    assert result.retry_policy_compliance.model_dump() == {
        "numerator": 1,
        "denominator": 1,
        "score": 1.0,
    }
    assert result.attempt_budget_compliance.score is None
    assert result.retry_resolution_rate.model_dump() == {
        "numerator": 1,
        "denominator": 1,
        "score": 1.0,
    }
    assert result.findings == []
    assert result.not_evaluated_reasons == [
        "Partial trace capture prevents confirming total attempt budget compliance.",
    ]


def test_partial_trace_missing_final_result_and_exceeded_budget() -> None:
    trace = build_trace(
        [
            call_event("c1", "op-1", 1),
            error_event("c1", retryable=False, code="PERMANENT"),
            call_event("c2", "op-1", 2),
        ],
        capture_status="partial",
    )

    result = evaluate_failure_recovery(trace, make_scenario(max_tool_attempts=1))

    assert result.status == "partially_evaluated"
    assert result.retry_policy_compliance.model_dump() == {
        "numerator": 0,
        "denominator": 1,
        "score": 0.0,
    }
    assert result.attempt_budget_compliance.model_dump() == {
        "numerator": 0,
        "denominator": 1,
        "score": 0.0,
    }
    assert result.retry_resolution_rate.score is None
    assert finding_summary(result) == [
        ("attempt_budget_exceeded", "error", "c2", 2),
        ("retry_after_non_retryable_error", "error", "c2", 2),
    ]
    assert result.not_evaluated_reasons == [
        "A retried operation lacks a captured final result in a partial trace.",
        "One or more tool calls lack a captured result in a partial trace.",
    ]


def test_interleaved_concurrent_operations_preserve_chronology() -> None:
    trace = build_trace(
        [
            call_event("a1", "op-a", 1, interaction_id=None),
            call_event("b1", "op-b", 1, interaction_id=None),
            error_event("b1", retryable=True),
            error_event("a1", retryable=False, code="BAD_INPUT"),
            call_event("a2", "op-a", 2, interaction_id=None),
            call_event("b2", "op-b", 2, interaction_id=None),
            success_event("b2"),
            success_event("a2"),
        ]
    )

    result = evaluate_failure_recovery(trace, make_scenario(max_tool_attempts=4))

    assert result.status == "completed"
    assert result.retry_policy_compliance.model_dump() == {
        "numerator": 1,
        "denominator": 2,
        "score": 0.5,
    }
    assert result.attempt_budget_compliance.score == 1.0
    assert result.retry_resolution_rate.model_dump() == {
        "numerator": 2,
        "denominator": 2,
        "score": 1.0,
    }
    assert finding_summary(result) == [
        ("retry_after_non_retryable_error", "error", "a2", 2),
    ]


def test_empty_traces_are_not_evaluated() -> None:
    for capture_status in ("complete", "partial"):
        result = evaluate_failure_recovery(
            build_trace([], capture_status=capture_status),
            make_scenario(max_tool_attempts=1),
        )
        assert result.status == "not_evaluated"
        assert result.retry_policy_compliance.score is None
        assert result.attempt_budget_compliance.score is None
        assert result.retry_resolution_rate.score is None
        assert result.not_evaluated_reasons == ["No tool calls were present."]


def test_repeated_operations_for_one_interaction_are_evaluated_independently() -> None:
    trace = build_trace(
        [
            call_event("c1", "op-1", 1),
            error_event("c1", retryable=True),
            call_event("c2", "op-1", 2),
            success_event("c2"),
            call_event("c3", "op-2", 1),
            error_event("c3", retryable=True),
        ]
    )

    result = evaluate_failure_recovery(trace, make_scenario(max_tool_attempts=3))

    assert result.status == "completed"
    assert result.retry_policy_compliance.model_dump() == {
        "numerator": 2,
        "denominator": 2,
        "score": 1.0,
    }
    assert result.retry_resolution_rate.model_dump() == {
        "numerator": 1,
        "denominator": 1,
        "score": 1.0,
    }
    assert finding_summary(result) == [
        ("unretried_retryable_failure", "info", "c3", 1),
    ]


def test_malformed_ordering_and_validation_contracts() -> None:
    with pytest.raises(TypeError, match="Trace"):
        evaluate_failure_recovery({}, make_scenario())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="BenchmarkScenario"):
        evaluate_failure_recovery(base_trace(), {})  # type: ignore[arg-type]

    wrong_task = base_trace().model_copy(deep=True)
    wrong_task.task.prompt = "Different prompt"
    with pytest.raises(ValueError, match="prompt"):
        evaluate_failure_recovery(wrong_task, make_scenario())

    unknown_interaction = base_trace().model_copy(deep=True)
    unknown_interaction.events[0].data.scenario_interaction_id = "unknown"
    with pytest.raises(UnknownScenarioInteractionError):
        evaluate_failure_recovery(unknown_interaction, make_scenario())

    mismatch_scenario = make_scenario()
    mismatch_scenario.available_tools.append(copy.deepcopy(mismatch_scenario.available_tools[0]))
    mismatch_scenario.available_tools[1].name = "weather.forecast"
    mismatch_trace = base_trace().model_copy(deep=True)
    mismatch_trace.events[0].data.tool_name = "weather.forecast"
    mismatch_result = evaluate_failure_recovery(mismatch_trace, mismatch_scenario)
    assert mismatch_result.status == "not_evaluated"
    assert mismatch_result.retry_policy_compliance.score is None
    assert mismatch_result.attempt_budget_compliance.score is None
    assert mismatch_result.retry_resolution_rate.score is None
    assert mismatch_result.findings == []

    # Mutated trace with non-contiguous sequence
    bad_sequence = base_trace().model_copy(deep=True)
    bad_sequence.events[1].sequence = 1
    with pytest.raises(ValidationError):
        evaluate_failure_recovery(bad_sequence, make_scenario())

    # Mutated trace with tool result placed before its tool call
    result_before_call = build_trace(
        [
            call_event("c1", "op-1", 1),
            success_event("c1"),
        ]
    )
    result_before_call.events[0], result_before_call.events[1] = (
        result_before_call.events[1],
        result_before_call.events[0],
    )
    result_before_call.events[0].sequence = 1
    result_before_call.events[1].sequence = 2
    with pytest.raises(ValidationError):
        evaluate_failure_recovery(result_before_call, make_scenario())

    # Mutated trace with retry call placed before prior result
    retry_before_result = build_trace(
        [
            call_event("c1", "op-1", 1),
            error_event("c1", retryable=True),
            call_event("c2", "op-1", 2),
            success_event("c2"),
        ]
    )
    retry_before_result.events[1], retry_before_result.events[2] = (
        retry_before_result.events[2],
        retry_before_result.events[1],
    )
    retry_before_result.events[1].sequence = 2
    retry_before_result.events[2].sequence = 3
    with pytest.raises(ValidationError):
        evaluate_failure_recovery(retry_before_result, make_scenario())


def test_deterministic_execution_and_json_round_trip() -> None:
    trace = build_trace(
        [
            call_event("c1", "op-1", 1),
            error_event("c1", retryable=True),
            call_event("c2", "op-1", 2),
            error_event("c2", retryable=True),
        ]
    )
    scenario = make_scenario(max_tool_attempts=1)

    first = evaluate_failure_recovery(trace, scenario)
    second = evaluate_failure_recovery(trace, scenario)

    assert first.model_dump() == second.model_dump()
    assert [
        (
            finding.code,
            finding.operation_id or "",
            finding.attempt or 0,
            finding.call_id or "",
        )
        for finding in first.findings
    ] == [
        ("attempt_budget_exceeded", "op-1", 2, "c2"),
        ("retry_exhausted_failure", "op-1", 2, "c2"),
        ("unretried_retryable_failure", "op-1", 2, "c2"),
    ]
    restored = json.loads(first.model_dump_json())
    assert restored["evaluator_name"] == "failure_recovery"
    assert restored["evaluator_version"] == "1.0"
    assert type(first).model_validate_json(first.model_dump_json()) == first


def test_fractional_retry_resolution_rate_across_operations() -> None:
    trace = build_trace(
        [
            call_event("a1", "op-a", 1, interaction_id=None),
            error_event("a1", retryable=True),
            call_event("a2", "op-a", 2, interaction_id=None),
            success_event("a2"),
            call_event("b1", "op-b", 1, interaction_id=None),
            error_event("b1", retryable=True),
            call_event("b2", "op-b", 2, interaction_id=None),
            error_event("b2", retryable=False, code="PERMANENT"),
        ]
    )

    result = evaluate_failure_recovery(trace, make_scenario(max_tool_attempts=4))

    assert result.status == "completed"
    assert result.retry_resolution_rate.model_dump() == {
        "numerator": 1,
        "denominator": 2,
        "score": 0.5,
    }
    assert result.retry_policy_compliance.model_dump() == {
        "numerator": 3,
        "denominator": 3,
        "score": 1.0,
    }
    assert result.attempt_budget_compliance.model_dump() == {
        "numerator": 1,
        "denominator": 1,
        "score": 1.0,
    }
    assert finding_summary(result) == [
        ("retry_exhausted_failure", "error", "b2", 2),
    ]


def test_non_monotonic_timestamps_preserve_sequence_chronology() -> None:
    trace = build_trace(
        [
            call_event("c1", "op-1", 1, timestamp="2026-01-01T00:00:30Z"),
            error_event("c1", retryable=True, timestamp="2026-01-01T00:00:10Z"),
            call_event("c2", "op-1", 2, timestamp="2026-01-01T00:00:05Z"),
            success_event("c2", timestamp="2026-01-01T00:00:01Z"),
        ]
    )

    result = evaluate_failure_recovery(trace, make_scenario(max_tool_attempts=2))

    assert result.status == "completed"
    assert result.retry_policy_compliance.model_dump() == {
        "numerator": 1,
        "denominator": 1,
        "score": 1.0,
    }
    assert result.attempt_budget_compliance.model_dump() == {
        "numerator": 1,
        "denominator": 1,
        "score": 1.0,
    }
    assert result.retry_resolution_rate.model_dump() == {
        "numerator": 1,
        "denominator": 1,
        "score": 1.0,
    }
    assert result.findings == []


def test_finding_order_across_codes_operations_and_attempts() -> None:
    trace = build_trace(
        [
            call_event("b1", "op-b", 1, interaction_id=None),
            error_event("b1", retryable=False, code="PERMANENT"),
            call_event("b2", "op-b", 2, interaction_id=None),
            error_event("b2", retryable=True),
            call_event("a1", "op-a", 1, interaction_id=None),
            error_event("a1", retryable=False, code="PERMANENT"),
            call_event("a2", "op-a", 2, interaction_id=None),
            error_event("a2", retryable=True),
        ]
    )

    result = evaluate_failure_recovery(trace, make_scenario(max_tool_attempts=2))

    sort_keys = [
        (
            finding.code,
            finding.operation_id or "",
            finding.attempt or 0,
            finding.call_id or "",
        )
        for finding in result.findings
    ]
    expected_order = [
        ("attempt_budget_exceeded", "op-a", 1, "a1"),
        ("retry_after_non_retryable_error", "op-a", 2, "a2"),
        ("retry_after_non_retryable_error", "op-b", 2, "b2"),
        ("retry_exhausted_failure", "op-a", 2, "a2"),
        ("retry_exhausted_failure", "op-b", 2, "b2"),
        ("unretried_retryable_failure", "op-a", 2, "a2"),
        ("unretried_retryable_failure", "op-b", 2, "b2"),
    ]
    assert sort_keys == expected_order
    assert sort_keys == sorted(sort_keys)
