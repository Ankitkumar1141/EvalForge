"""Deterministic state-consistency evaluator."""

from __future__ import annotations

import copy
from math import isfinite
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError

from evalforge.schemas import (
    BenchmarkScenario,
    DeleteStateChange,
    FailedToolResult,
    SetStateChange,
    StateUpdateEvent,
    SuccessfulToolResult,
    ToolCallEvent,
    ToolResultEvent,
    Trace,
    _is_canonical_array_index,
    _parse_json_pointer,
    _resolve_json_pointer,
)
from evalforge.validation import (
    InteractionToolMismatchError,
    RepeatedInteractionOperationError,
    validate_trace_against_scenario,
)

EVALUATOR_NAME = "state_consistency"
EVALUATOR_VERSION = "1.0"


class StrictResultModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class StateConsistencyMetric(StrictResultModel):
    numerator: int | None
    denominator: int | None
    score: float | None


class StateConsistencyFinding(StrictResultModel):
    code: Literal[
        "missing_state_value",
        "state_value_mismatch",
        "response_state_mismatch",
        "invalid_state_attribution",
        "missing_state_source",
        "ambiguous_state_source",
        "state_instrumentation_unavailable",
    ]
    severity: Literal["info", "warning", "error"]
    interaction_id: str | None = None
    call_id: str | None = None
    state_path: str | None = None
    response_path: str | None = None
    explanation: str


class StateConsistencyResult(StrictResultModel):
    evaluator_name: str
    evaluator_version: str
    status: Literal["completed", "partially_evaluated", "not_evaluated"]
    state_check_accuracy: StateConsistencyMetric
    response_state_consistency: StateConsistencyMetric
    state_attribution_compliance: StateConsistencyMetric
    findings: list[StateConsistencyFinding]
    not_evaluated_reasons: list[str]


def _metric(numerator: int, denominator: int) -> StateConsistencyMetric:
    if denominator == 0:
        return StateConsistencyMetric(numerator=0, denominator=0, score=None)
    return StateConsistencyMetric(
        numerator=numerator,
        denominator=denominator,
        score=numerator / denominator,
    )


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)


def _json_values_equal(observed: Any, expected: Any) -> bool:
    if isinstance(observed, bool) or isinstance(expected, bool):
        return isinstance(observed, bool) and isinstance(expected, bool) and observed == expected
    if _is_number(observed) or _is_number(expected):
        return _is_number(observed) and _is_number(expected) and bool(observed == expected)
    if observed is None or expected is None:
        return observed is None and expected is None
    if isinstance(observed, str) or isinstance(expected, str):
        return isinstance(observed, str) and isinstance(expected, str) and observed == expected
    if isinstance(observed, list) or isinstance(expected, list):
        return (
            isinstance(observed, list)
            and isinstance(expected, list)
            and len(observed) == len(expected)
            and all(
                _json_values_equal(left, right)
                for left, right in zip(observed, expected, strict=True)
            )
        )
    if isinstance(observed, dict) or isinstance(expected, dict):
        return (
            isinstance(observed, dict)
            and isinstance(expected, dict)
            and set(observed) == set(expected)
            and all(_json_values_equal(observed[key], expected[key]) for key in expected)
        )
    return bool(type(observed) is type(expected) and observed == expected)


def _apply_set(state: dict[str, Any], pointer: str, value: JsonValue) -> bool:
    tokens = _parse_json_pointer(pointer)
    current: Any = state
    for token in tokens[:-1]:
        if isinstance(current, dict):
            child = current.get(token)
            if not isinstance(child, (dict, list)):
                child = {}
                current[token] = child
            current = child
        elif isinstance(current, list) and _is_canonical_array_index(token):
            index = int(token)
            if index < len(current):
                if not isinstance(current[index], (dict, list)):
                    current[index] = {}
                current = current[index]
            elif index == len(current):
                child = {}
                current.append(child)
                current = child
            else:
                return False
        else:
            return False

    leaf = tokens[-1]
    copied = copy.deepcopy(value)
    if isinstance(current, dict):
        current[leaf] = copied
        return True
    if isinstance(current, list) and _is_canonical_array_index(leaf):
        index = int(leaf)
        if index < len(current):
            current[index] = copied
            return True
        if index == len(current):
            current.append(copied)
            return True
    return False


def _apply_delete(state: dict[str, Any], pointer: str) -> None:
    tokens = _parse_json_pointer(pointer)
    current: Any = state
    for token in tokens[:-1]:
        if isinstance(current, dict) and token in current:
            current = current[token]
        elif (
            isinstance(current, list)
            and _is_canonical_array_index(token)
            and int(token) < len(current)
        ):
            current = current[int(token)]
        else:
            return

    leaf = tokens[-1]
    if isinstance(current, dict):
        current.pop(leaf, None)
    elif isinstance(current, list) and _is_canonical_array_index(leaf):
        index = int(leaf)
        if index < len(current):
            current.pop(index)


def _resolve_optional(container: JsonValue, pointer: str) -> tuple[bool, JsonValue]:
    try:
        return True, _resolve_json_pointer(container, pointer)
    except ValueError:
        return False, None


def evaluate_state_consistency(
    trace: Trace,
    scenario: BenchmarkScenario,
) -> StateConsistencyResult:
    """Evaluate observable state reconstruction, state checks, and source attribution."""
    if not isinstance(trace, Trace):
        raise TypeError("trace must be an EvalForge Trace")
    if not isinstance(scenario, BenchmarkScenario):
        raise TypeError("scenario must be an EvalForge BenchmarkScenario")

    try:
        trace = Trace.model_validate(trace.model_dump(mode="json"))
    except ValidationError:
        raise

    try:
        validate_trace_against_scenario(trace, scenario)
    except RepeatedInteractionOperationError:
        pass
    except InteractionToolMismatchError:
        return StateConsistencyResult(
            evaluator_name=EVALUATOR_NAME,
            evaluator_version=EVALUATOR_VERSION,
            status="not_evaluated",
            state_check_accuracy=_metric(0, 0),
            response_state_consistency=_metric(0, 0),
            state_attribution_compliance=_metric(0, 0),
            findings=[],
            not_evaluated_reasons=[
                "A tool call's trusted interaction metadata conflicts with the scenario."
            ],
        )

    state_checks = scenario.expected_outcome.state_checks
    if state_checks and trace.state_instrumentation == "unavailable":
        return StateConsistencyResult(
            evaluator_name=EVALUATOR_NAME,
            evaluator_version=EVALUATOR_VERSION,
            status="not_evaluated",
            state_check_accuracy=_metric(0, 0),
            response_state_consistency=_metric(0, 0),
            state_attribution_compliance=_metric(0, 0),
            findings=[
                StateConsistencyFinding(
                    code="state_instrumentation_unavailable",
                    severity="warning",
                    explanation=(
                        "Scenario defines state checks, but trace state instrumentation "
                        "is unavailable."
                    ),
                )
            ],
            not_evaluated_reasons=[
                "State instrumentation is unavailable for a scenario with state checks."
            ],
        )

    calls_by_id: dict[str, ToolCallEvent] = {}
    results_by_call_id: dict[str, ToolResultEvent] = {}
    calls_by_interaction: dict[str, list[ToolCallEvent]] = {}
    untagged_calls_by_tool: dict[str, list[ToolCallEvent]] = {}
    state_events: list[StateUpdateEvent] = []

    for event in trace.events:
        if isinstance(event, ToolCallEvent):
            calls_by_id[event.data.call_id] = event
            interaction_id = event.data.scenario_interaction_id
            if interaction_id is not None:
                calls_by_interaction.setdefault(interaction_id, []).append(event)
            else:
                untagged_calls_by_tool.setdefault(event.data.tool_name, []).append(event)
        elif isinstance(event, ToolResultEvent):
            results_by_call_id[event.data.call_id] = event
        else:
            state_events.append(event)

    checks_by_state_path = {_parse_json_pointer(check.state_path): check for check in state_checks}
    findings: list[StateConsistencyFinding] = []
    not_evaluated_reasons: list[str] = []

    state: dict[str, Any] = {}
    attribution_num = 0
    attribution_den = 0

    for update_event in state_events:
        for change in update_event.data.changes:
            if isinstance(change, SetStateChange):
                applied = _apply_set(state, change.path, change.value)
                if not applied:
                    not_evaluated_reasons.append(
                        f"State path {change.path!r} could not be applied to observable state."
                    )
            elif isinstance(change, DeleteStateChange):
                _apply_delete(state, change.path)

            if change.source_call_id is not None:
                attribution_den += 1
                source_call = calls_by_id.get(change.source_call_id)
                source_result = results_by_call_id.get(change.source_call_id)
                valid_result = (
                    source_call is not None
                    and source_result is not None
                    and source_result.sequence < update_event.sequence
                    and isinstance(source_result.data, SuccessfulToolResult)
                )
                matched_check = checks_by_state_path.get(_parse_json_pointer(change.path))
                interaction_conflict = (
                    matched_check is not None
                    and source_call is not None
                    and source_call.data.scenario_interaction_id is not None
                    and source_call.data.scenario_interaction_id
                    != matched_check.source_interaction_id
                )
                if not valid_result:
                    findings.append(
                        StateConsistencyFinding(
                            code="invalid_state_attribution",
                            severity="error",
                            call_id=change.source_call_id,
                            state_path=change.path,
                            explanation=(
                                f"State change at {change.path} cites source_call_id "
                                f"{change.source_call_id!r}, which has no prior successful result."
                            ),
                        )
                    )
                elif interaction_conflict and matched_check is not None:
                    findings.append(
                        StateConsistencyFinding(
                            code="invalid_state_attribution",
                            severity="error",
                            interaction_id=matched_check.source_interaction_id,
                            call_id=change.source_call_id,
                            state_path=change.path,
                            explanation=(
                                f"State change at {change.path} cites call "
                                f"{change.source_call_id!r}, which does not belong to expected "
                                f"interaction {matched_check.source_interaction_id!r}."
                            ),
                        )
                    )
                else:
                    attribution_num += 1

    if not state_checks and attribution_den == 0:
        return StateConsistencyResult(
            evaluator_name=EVALUATOR_NAME,
            evaluator_version=EVALUATOR_VERSION,
            status="not_evaluated",
            state_check_accuracy=_metric(0, 0),
            response_state_consistency=_metric(0, 0),
            state_attribution_compliance=_metric(0, 0),
            findings=[],
            not_evaluated_reasons=["No state checks or attributed state changes were present."],
        )

    state_num = 0
    state_den = 0
    response_num = 0
    response_den = 0
    interaction_tools = {
        interaction.id: interaction.tool_name for interaction in scenario.expected_tool_interactions
    }

    if state_checks and trace.capture_status == "partial":
        not_evaluated_reasons.append(
            "Partial trace capture prevents evaluating final observable state checks."
        )
    else:
        for check in state_checks:
            interaction_calls = calls_by_interaction.get(check.source_interaction_id, [])
            distinct_ops = {call.data.operation_id for call in interaction_calls}

            if len(distinct_ops) > 1:
                findings.append(
                    StateConsistencyFinding(
                        code="ambiguous_state_source",
                        severity="warning",
                        interaction_id=check.source_interaction_id,
                        state_path=check.state_path,
                        response_path=check.response_path,
                        explanation=(
                            f"Multiple operations matched {check.source_interaction_id!r}; "
                            "cannot uniquely identify the authoritative source result."
                        ),
                    )
                )
                not_evaluated_reasons.append(
                    f"Source interaction {check.source_interaction_id!r} matched multiple "
                    "operations."
                )
                continue

            if not interaction_calls:
                expected_tool = interaction_tools.get(check.source_interaction_id)
                if expected_tool and untagged_calls_by_tool.get(expected_tool):
                    findings.append(
                        StateConsistencyFinding(
                            code="ambiguous_state_source",
                            severity="warning",
                            interaction_id=check.source_interaction_id,
                            state_path=check.state_path,
                            response_path=check.response_path,
                            explanation=(
                                f"Calls to {expected_tool!r} lack trusted "
                                "scenario_interaction_id metadata."
                            ),
                        )
                    )
                    not_evaluated_reasons.append(
                        f"Source interaction {check.source_interaction_id!r} lacks trusted "
                        "matching metadata."
                    )
                    continue

                state_den += 1
                findings.append(
                    StateConsistencyFinding(
                        code="missing_state_source",
                        severity="error",
                        interaction_id=check.source_interaction_id,
                        state_path=check.state_path,
                        response_path=check.response_path,
                        explanation=(
                            f"Expected source interaction {check.source_interaction_id!r} "
                            "was not called in the trace."
                        ),
                    )
                )
                if check.response_path is not None:
                    response_den += 1
                    findings.append(
                        StateConsistencyFinding(
                            code="response_state_mismatch",
                            severity="error",
                            interaction_id=check.source_interaction_id,
                            state_path=check.state_path,
                            response_path=check.response_path,
                            explanation=(
                                f"Cannot confirm response consistency at {check.response_path} "
                                f"because source interaction {check.source_interaction_id!r} "
                                "was not called."
                            ),
                        )
                    )
                continue

            final_call = interaction_calls[-1]
            final_result = results_by_call_id.get(final_call.data.call_id)
            if final_result is None or isinstance(final_result.data, FailedToolResult):
                state_den += 1
                findings.append(
                    StateConsistencyFinding(
                        code="missing_state_source",
                        severity="error",
                        interaction_id=check.source_interaction_id,
                        call_id=final_call.data.call_id,
                        state_path=check.state_path,
                        response_path=check.response_path,
                        explanation=(
                            f"Source interaction {check.source_interaction_id!r} did not "
                            "produce a successful tool result."
                        ),
                    )
                )
                if check.response_path is not None:
                    response_den += 1
                    findings.append(
                        StateConsistencyFinding(
                            code="response_state_mismatch",
                            severity="error",
                            interaction_id=check.source_interaction_id,
                            call_id=final_call.data.call_id,
                            state_path=check.state_path,
                            response_path=check.response_path,
                            explanation=(
                                f"Cannot confirm response consistency at {check.response_path} "
                                f"because source interaction {check.source_interaction_id!r} "
                                "failed."
                            ),
                        )
                    )
                continue

            assert isinstance(final_result.data, SuccessfulToolResult)
            has_source, source_value = _resolve_optional(
                final_result.data.result,
                check.source_path,
            )
            if not has_source:
                state_den += 1
                findings.append(
                    StateConsistencyFinding(
                        code="missing_state_source",
                        severity="error",
                        interaction_id=check.source_interaction_id,
                        call_id=final_call.data.call_id,
                        state_path=check.state_path,
                        response_path=check.response_path,
                        explanation=(
                            f"Source path {check.source_path} was missing from tool result "
                            f"of {check.source_interaction_id!r}."
                        ),
                    )
                )
                continue

            state_den += 1
            has_state, state_value = _resolve_optional(state, check.state_path)
            if not has_state:
                findings.append(
                    StateConsistencyFinding(
                        code="missing_state_value",
                        severity="error",
                        interaction_id=check.source_interaction_id,
                        call_id=final_call.data.call_id,
                        state_path=check.state_path,
                        explanation=(
                            f"Observable state is missing expected path {check.state_path}."
                        ),
                    )
                )
            elif not _json_values_equal(state_value, source_value):
                findings.append(
                    StateConsistencyFinding(
                        code="state_value_mismatch",
                        severity="error",
                        interaction_id=check.source_interaction_id,
                        call_id=final_call.data.call_id,
                        state_path=check.state_path,
                        explanation=(
                            f"State at {check.state_path} ({state_value!r}) does not match "
                            f"tool result {check.source_path} ({source_value!r})."
                        ),
                    )
                )
            else:
                state_num += 1

            if check.response_path is not None:
                response_den += 1
                response_data = (
                    trace.final_response.data if trace.final_response is not None else None
                )
                has_response, response_value = (
                    _resolve_optional(response_data, check.response_path)
                    if response_data is not None
                    else (False, None)
                )
                if not has_state:
                    findings.append(
                        StateConsistencyFinding(
                            code="response_state_mismatch",
                            severity="error",
                            interaction_id=check.source_interaction_id,
                            call_id=final_call.data.call_id,
                            state_path=check.state_path,
                            response_path=check.response_path,
                            explanation=(
                                f"Response path {check.response_path} cannot be consistent "
                                f"because observable state at {check.state_path} is missing."
                            ),
                        )
                    )
                elif not has_response or not _json_values_equal(response_value, state_value):
                    findings.append(
                        StateConsistencyFinding(
                            code="response_state_mismatch",
                            severity="error",
                            interaction_id=check.source_interaction_id,
                            call_id=final_call.data.call_id,
                            state_path=check.state_path,
                            response_path=check.response_path,
                            explanation=(
                                f"Response at {check.response_path} does not match observable "
                                f"state at {check.state_path} ({state_value!r})."
                            ),
                        )
                    )
                else:
                    response_num += 1

    status: Literal["completed", "partially_evaluated", "not_evaluated"]
    has_evaluable = (state_den > 0) or (response_den > 0) or (attribution_den > 0)
    if not has_evaluable and not_evaluated_reasons:
        status = "not_evaluated"
    elif trace.capture_status == "partial" or not_evaluated_reasons:
        status = "partially_evaluated"
    else:
        status = "completed"

    findings = sorted(
        findings,
        key=lambda finding: (
            finding.code,
            finding.interaction_id or "",
            finding.state_path or "",
            finding.response_path or "",
            finding.call_id or "",
        ),
    )

    return StateConsistencyResult(
        evaluator_name=EVALUATOR_NAME,
        evaluator_version=EVALUATOR_VERSION,
        status=status,
        state_check_accuracy=_metric(state_num, state_den),
        response_state_consistency=_metric(response_num, response_den),
        state_attribution_compliance=_metric(attribution_num, attribution_den),
        findings=findings,
        not_evaluated_reasons=sorted(set(not_evaluated_reasons)),
    )
