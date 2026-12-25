"""Deterministic failure-recovery evaluator."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from evalforge.schemas import (
    BenchmarkScenario,
    FailedToolResult,
    SuccessfulToolResult,
    ToolCallEvent,
    ToolResultEvent,
    Trace,
)
from evalforge.validation import (
    InteractionToolMismatchError,
    RepeatedInteractionOperationError,
    validate_trace_against_scenario,
)

EVALUATOR_NAME = "failure_recovery"
EVALUATOR_VERSION = "1.0"


class StrictResultModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class FailureRecoveryMetric(StrictResultModel):
    numerator: int | None
    denominator: int | None
    score: float | None


class FailureRecoveryFinding(StrictResultModel):
    code: Literal[
        "retry_after_non_retryable_error",
        "attempt_budget_exceeded",
        "retry_exhausted_failure",
        "unretried_retryable_failure",
    ]
    severity: Literal["info", "warning", "error"]
    operation_id: str | None = None
    call_id: str | None = None
    attempt: int | None = None
    interaction_id: str | None = None
    explanation: str


class FailureRecoveryResult(StrictResultModel):
    evaluator_name: str
    evaluator_version: str
    status: Literal["completed", "partially_evaluated", "not_evaluated"]
    retry_policy_compliance: FailureRecoveryMetric
    attempt_budget_compliance: FailureRecoveryMetric
    retry_resolution_rate: FailureRecoveryMetric
    findings: list[FailureRecoveryFinding]
    not_evaluated_reasons: list[str]


def _metric(numerator: int, denominator: int) -> FailureRecoveryMetric:
    if denominator == 0:
        return FailureRecoveryMetric(numerator=0, denominator=0, score=None)
    return FailureRecoveryMetric(
        numerator=numerator,
        denominator=denominator,
        score=numerator / denominator,
    )


def evaluate_failure_recovery(
    trace: Trace,
    scenario: BenchmarkScenario,
) -> FailureRecoveryResult:
    """Evaluate deterministic retry policy, attempt budget, and retry resolution behavior."""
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
        return FailureRecoveryResult(
            evaluator_name=EVALUATOR_NAME,
            evaluator_version=EVALUATOR_VERSION,
            status="not_evaluated",
            retry_policy_compliance=_metric(0, 0),
            attempt_budget_compliance=_metric(0, 0),
            retry_resolution_rate=_metric(0, 0),
            findings=[],
            not_evaluated_reasons=[
                "A tool call's trusted interaction metadata conflicts with the scenario."
            ],
        )

    tool_calls: list[ToolCallEvent] = []
    results_by_call_id: dict[str, ToolResultEvent] = {}
    operations: dict[str, list[ToolCallEvent]] = {}

    for event in trace.events:
        if isinstance(event, ToolCallEvent):
            tool_calls.append(event)
            operations.setdefault(event.data.operation_id, []).append(event)
        elif isinstance(event, ToolResultEvent):
            results_by_call_id[event.data.call_id] = event

    if not tool_calls:
        return FailureRecoveryResult(
            evaluator_name=EVALUATOR_NAME,
            evaluator_version=EVALUATOR_VERSION,
            status="not_evaluated",
            retry_policy_compliance=_metric(0, 0),
            attempt_budget_compliance=_metric(0, 0),
            retry_resolution_rate=_metric(0, 0),
            findings=[],
            not_evaluated_reasons=["No tool calls were present."],
        )

    findings: list[FailureRecoveryFinding] = []
    not_evaluated_reasons: list[str] = []

    max_attempts = scenario.execution_policy.max_tool_attempts
    total_calls = len(tool_calls)
    if total_calls > max_attempts:
        budget_num = 0
        budget_den = 1
        exceeding_call = tool_calls[max_attempts]
        findings.append(
            FailureRecoveryFinding(
                code="attempt_budget_exceeded",
                severity="error",
                operation_id=exceeding_call.data.operation_id,
                call_id=exceeding_call.data.call_id,
                attempt=exceeding_call.data.attempt,
                interaction_id=exceeding_call.data.scenario_interaction_id,
                explanation=(
                    f"Trace recorded {total_calls} tool call attempts, exceeding "
                    f"max_tool_attempts ({max_attempts})."
                ),
            )
        )
    elif trace.capture_status == "complete":
        budget_num = 1
        budget_den = 1
    else:
        budget_num = 0
        budget_den = 0
        not_evaluated_reasons.append(
            "Partial trace capture prevents confirming total attempt budget compliance."
        )

    policy_num = 0
    policy_den = 0
    resolution_num = 0
    resolution_den = 0

    for operation_id, calls in operations.items():
        call_count = len(calls)
        for index, call in enumerate(calls):
            result_event = results_by_call_id.get(call.data.call_id)
            if result_event is None:
                not_evaluated_reasons.append(
                    "One or more tool calls lack a captured result in a partial trace."
                )
                continue

            if not isinstance(result_event.data, FailedToolResult):
                continue

            error = result_event.data.error
            next_call = calls[index + 1] if index + 1 < call_count else None
            has_chronological_retry = (
                next_call is not None
                and call.sequence < result_event.sequence < next_call.sequence
                and next_call.data.attempt == call.data.attempt + 1
            )

            if next_call is not None and not has_chronological_retry:
                not_evaluated_reasons.append(
                    f"Operation {operation_id!r} has non-chronological retry ordering."
                )
                continue

            if has_chronological_retry and next_call is not None:
                policy_den += 1
                if error.retryable:
                    policy_num += 1
                else:
                    findings.append(
                        FailureRecoveryFinding(
                            code="retry_after_non_retryable_error",
                            severity="error",
                            operation_id=operation_id,
                            call_id=next_call.data.call_id,
                            attempt=next_call.data.attempt,
                            interaction_id=next_call.data.scenario_interaction_id,
                            explanation=(
                                f"Attempt {next_call.data.attempt} retried operation "
                                f"{operation_id!r} after non-retryable error {error.code!r}."
                            ),
                        )
                    )
            elif trace.capture_status == "complete":
                policy_den += 1
                policy_num += 1
                if error.retryable:
                    findings.append(
                        FailureRecoveryFinding(
                            code="unretried_retryable_failure",
                            severity="info",
                            operation_id=operation_id,
                            call_id=call.data.call_id,
                            attempt=call.data.attempt,
                            interaction_id=call.data.scenario_interaction_id,
                            explanation=(
                                f"Operation {operation_id!r} ended on attempt "
                                f"{call.data.attempt} with retryable error {error.code!r} "
                                "and was not retried."
                            ),
                        )
                    )
            else:
                not_evaluated_reasons.append(
                    "A terminal failure occurred in a partial trace; further retries may "
                    "have been uncaptured."
                )

        if call_count >= 2:
            last_call = calls[-1]
            last_result_event = results_by_call_id.get(last_call.data.call_id)
            if last_result_event is None:
                not_evaluated_reasons.append(
                    "A retried operation lacks a captured final result in a partial trace."
                )
            elif isinstance(last_result_event.data, SuccessfulToolResult):
                resolution_den += 1
                resolution_num += 1
            elif trace.capture_status == "complete":
                resolution_den += 1
                findings.append(
                    FailureRecoveryFinding(
                        code="retry_exhausted_failure",
                        severity="error",
                        operation_id=operation_id,
                        call_id=last_call.data.call_id,
                        attempt=last_call.data.attempt,
                        interaction_id=last_call.data.scenario_interaction_id,
                        explanation=(
                            f"Retried operation {operation_id!r} failed to resolve after "
                            f"{call_count} attempts (final error "
                            f"{last_result_event.data.error.code!r})."
                        ),
                    )
                )
            else:
                not_evaluated_reasons.append(
                    "A retried operation ended in an error in a partial trace; further "
                    "retries may have been uncaptured."
                )

    status: Literal["completed", "partially_evaluated", "not_evaluated"]
    if trace.capture_status == "partial" or not_evaluated_reasons:
        status = "partially_evaluated"
    else:
        status = "completed"

    findings = sorted(
        findings,
        key=lambda finding: (
            finding.code,
            finding.operation_id or "",
            finding.attempt or 0,
            finding.call_id or "",
        ),
    )

    return FailureRecoveryResult(
        evaluator_name=EVALUATOR_NAME,
        evaluator_version=EVALUATOR_VERSION,
        status=status,
        retry_policy_compliance=_metric(policy_num, policy_den),
        attempt_budget_compliance=_metric(budget_num, budget_den),
        retry_resolution_rate=_metric(resolution_num, resolution_den),
        findings=findings,
        not_evaluated_reasons=sorted(set(not_evaluated_reasons)),
    )
