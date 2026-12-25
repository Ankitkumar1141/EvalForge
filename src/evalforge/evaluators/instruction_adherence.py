"""Deterministic instruction-adherence evaluator."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError

from evalforge.schemas import (
    BenchmarkScenario,
    ToolCallEvent,
    Trace,
    _resolve_json_pointer,
)
from evalforge.validation import (
    InteractionToolMismatchError,
    RepeatedInteractionOperationError,
    validate_trace_against_scenario,
)

EVALUATOR_NAME = "instruction_adherence"
EVALUATOR_VERSION = "1.0"


class StrictResultModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class InstructionAdherenceMetric(StrictResultModel):
    numerator: int | None
    denominator: int | None
    score: float | None


class InstructionAdherenceFinding(StrictResultModel):
    code: Literal[
        "tool_allowlist_violation",
        "attempt_budget_violation",
        "missing_required_response_field",
        "missing_required_phrase",
        "unverifiable_freeform_instructions",
    ]
    severity: Literal["info", "warning", "error"]
    call_id: str | None = None
    path: str | None = None
    phrase: str | None = None
    explanation: str


class InstructionAdherenceResult(StrictResultModel):
    evaluator_name: str
    evaluator_version: str
    status: Literal["completed", "partially_evaluated", "not_evaluated"]
    tool_constraint_adherence: InstructionAdherenceMetric
    response_constraint_adherence: InstructionAdherenceMetric
    required_phrase_adherence: InstructionAdherenceMetric
    findings: list[InstructionAdherenceFinding]
    not_evaluated_reasons: list[str]


def _metric(numerator: int, denominator: int) -> InstructionAdherenceMetric:
    if denominator == 0:
        return InstructionAdherenceMetric(numerator=0, denominator=0, score=None)
    return InstructionAdherenceMetric(
        numerator=numerator,
        denominator=denominator,
        score=numerator / denominator,
    )


def _has_non_null_field(data: dict[str, JsonValue], pointer: str) -> bool:
    try:
        resolved = _resolve_json_pointer(data, pointer)
    except ValueError:
        return False
    return resolved is not None


def evaluate_instruction_adherence(
    trace: Trace,
    scenario: BenchmarkScenario,
) -> InstructionAdherenceResult:
    """Evaluate objectively verifiable tool, budget, field, and phrase constraints."""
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
        return InstructionAdherenceResult(
            evaluator_name=EVALUATOR_NAME,
            evaluator_version=EVALUATOR_VERSION,
            status="not_evaluated",
            tool_constraint_adherence=_metric(0, 0),
            response_constraint_adherence=_metric(0, 0),
            required_phrase_adherence=_metric(0, 0),
            findings=[],
            not_evaluated_reasons=[
                "A tool call's trusted interaction metadata conflicts with the scenario."
            ],
        )

    findings: list[InstructionAdherenceFinding] = []
    not_evaluated_reasons: list[str] = []

    tool_calls = [event for event in trace.events if isinstance(event, ToolCallEvent)]
    available_tools = {tool.name for tool in scenario.available_tools}
    max_attempts = scenario.execution_policy.max_tool_attempts

    tool_num = 0
    tool_den = 0

    for call in tool_calls:
        tool_den += 1
        if call.data.tool_name in available_tools:
            tool_num += 1
        else:
            findings.append(
                InstructionAdherenceFinding(
                    code="tool_allowlist_violation",
                    severity="error",
                    call_id=call.data.call_id,
                    explanation=(
                        f"Tool call {call.data.call_id!r} used {call.data.tool_name!r}, "
                        "which is not in scenario.available_tools."
                    ),
                )
            )

    total_calls = len(tool_calls)
    if total_calls > max_attempts:
        tool_den += 1
        exceeding_call = tool_calls[max_attempts]
        findings.append(
            InstructionAdherenceFinding(
                code="attempt_budget_violation",
                severity="error",
                call_id=exceeding_call.data.call_id,
                explanation=(
                    f"Trace made {total_calls} tool call attempts, exceeding "
                    f"max_tool_attempts ({max_attempts})."
                ),
            )
        )
    elif trace.capture_status == "complete":
        tool_den += 1
        tool_num += 1
    else:
        not_evaluated_reasons.append(
            "Partial trace capture prevents confirming total attempt budget adherence."
        )

    response_spec = scenario.expected_outcome.response
    required_fields = response_spec.required_fields
    required_phrases = response_spec.required_phrases

    response_num = 0
    response_den = 0
    phrase_num = 0
    phrase_den = 0

    if trace.final_response is None and trace.capture_status == "partial":
        if required_fields or required_phrases:
            not_evaluated_reasons.append(
                "Partial trace capture lacks final_response; response constraints cannot be "
                "verified."
            )
    else:
        response_data = trace.final_response.data if trace.final_response is not None else None
        for field_path in required_fields:
            response_den += 1
            if response_data is not None and _has_non_null_field(response_data, field_path):
                response_num += 1
            else:
                findings.append(
                    InstructionAdherenceFinding(
                        code="missing_required_response_field",
                        severity="error",
                        path=field_path,
                        explanation=(
                            f"Required response field {field_path} is missing or null in "
                            "final_response.data."
                        ),
                    )
                )

        response_text = trace.final_response.text if trace.final_response is not None else None
        for phrase in required_phrases:
            phrase_den += 1
            if response_text is not None and phrase in response_text:
                phrase_num += 1
            else:
                findings.append(
                    InstructionAdherenceFinding(
                        code="missing_required_phrase",
                        severity="error",
                        phrase=phrase,
                        explanation=(
                            f"Required literal phrase {phrase!r} was not found in "
                            "final_response.text."
                        ),
                    )
                )

    if scenario.task.instructions:
        findings.append(
            InstructionAdherenceFinding(
                code="unverifiable_freeform_instructions",
                severity="info",
                explanation=(
                    f"Scenario defines {len(scenario.task.instructions)} free-form "
                    "natural-language instruction(s) in task.instructions that cannot be "
                    "semantically verified deterministically."
                ),
            )
        )
        not_evaluated_reasons.append(
            "Free-form natural-language task.instructions cannot be semantically verified "
            "deterministically."
        )

    has_verifiable_checks = (tool_den > 0) or (response_den > 0) or (phrase_den > 0)
    status: Literal["completed", "partially_evaluated", "not_evaluated"]
    if not has_verifiable_checks:
        status = "not_evaluated"
        if not not_evaluated_reasons:
            not_evaluated_reasons.append("No verifiable instruction constraints were present.")
    elif trace.capture_status == "partial" or not_evaluated_reasons:
        status = "partially_evaluated"
    else:
        status = "completed"

    findings = sorted(
        findings,
        key=lambda finding: (
            finding.code,
            finding.call_id or "",
            finding.path or "",
            finding.phrase or "",
        ),
    )

    return InstructionAdherenceResult(
        evaluator_name=EVALUATOR_NAME,
        evaluator_version=EVALUATOR_VERSION,
        status=status,
        tool_constraint_adherence=_metric(tool_num, tool_den),
        response_constraint_adherence=_metric(response_num, response_den),
        required_phrase_adherence=_metric(phrase_num, phrase_den),
        findings=findings,
        not_evaluated_reasons=sorted(set(not_evaluated_reasons)),
    )
