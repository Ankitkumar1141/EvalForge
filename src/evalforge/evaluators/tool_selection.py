"""Deterministic tool-selection correctness evaluator."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from evalforge.schemas import (
    BenchmarkScenario,
    ToolCallEvent,
    Trace,
)
from evalforge.validation import (
    InteractionToolMismatchError,
    RepeatedInteractionOperationError,
    validate_trace_against_scenario,
)

EVALUATOR_NAME = "tool_selection_correctness"
EVALUATOR_VERSION = "1.0"


class StrictResultModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class ToolSelectionMetric(StrictResultModel):
    numerator: int | None
    denominator: int | None
    score: float | None


class ToolSelectionFinding(StrictResultModel):
    code: Literal[
        "missing_required_interaction",
        "unexpected_interaction",
        "tool_policy_violation",
        "ambiguous_interaction_match",
        "duplicate_interaction_selection",
    ]
    severity: Literal["info", "warning", "error"]
    interaction_id: str | None = None
    call_id: str | None = None
    explanation: str


class ToolSelectionResult(StrictResultModel):
    evaluator_name: str
    evaluator_version: str
    status: Literal["completed", "partially_evaluated", "not_evaluated"]
    required_interaction_coverage: ToolSelectionMetric
    selection_precision: ToolSelectionMetric
    policy_compliance: ToolSelectionMetric
    findings: list[ToolSelectionFinding]
    not_evaluated_reasons: list[str]


def _metric(numerator: int, denominator: int) -> ToolSelectionMetric:
    if denominator == 0:
        return ToolSelectionMetric(numerator=0, denominator=0, score=None)
    return ToolSelectionMetric(
        numerator=numerator,
        denominator=denominator,
        score=numerator / denominator,
    )


def evaluate_tool_selection(
    trace: Trace,
    scenario: BenchmarkScenario,
) -> ToolSelectionResult:
    """Evaluate only deterministic tool-selection behavior."""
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
        mismatched_findings: list[ToolSelectionFinding] = []
        mismatched_reasons: list[str] = []
        for event in trace.events:
            if not isinstance(event, ToolCallEvent):
                continue
            interaction_id = event.data.scenario_interaction_id
            if interaction_id is not None:
                mismatched_findings.append(
                    ToolSelectionFinding(
                        code="ambiguous_interaction_match",
                        severity="error",
                        interaction_id=interaction_id,
                        call_id=event.data.call_id,
                        explanation=(
                            "The trusted interaction ID is associated with a tool that "
                            "does not match the scenario's expected tool."
                        ),
                    )
                )
            if event.data.tool_name not in {tool.name for tool in scenario.available_tools}:
                mismatched_findings.append(
                    ToolSelectionFinding(
                        code="tool_policy_violation",
                        severity="error",
                        interaction_id=interaction_id,
                        call_id=event.data.call_id,
                        explanation=(
                            f"The observed tool {event.data.tool_name!r} is unavailable "
                            "in this scenario."
                        ),
                    )
                )
        mismatched_reasons.append(
            "A tool call's trusted interaction metadata conflicts with the scenario."
        )
        tool_calls = [event for event in trace.events if isinstance(event, ToolCallEvent)]
        policy_allowed = sum(
            event.data.tool_name in {tool.name for tool in scenario.available_tools}
            for event in tool_calls
        )
        return ToolSelectionResult(
            evaluator_name=EVALUATOR_NAME,
            evaluator_version=EVALUATOR_VERSION,
            status="not_evaluated",
            required_interaction_coverage=_metric(0, 0),
            selection_precision=_metric(0, 0),
            policy_compliance=_metric(policy_allowed, len(tool_calls))
            if tool_calls
            else _metric(0, 0),
            findings=mismatched_findings,
            not_evaluated_reasons=mismatched_reasons,
        )

    findings: list[ToolSelectionFinding] = []
    not_evaluated_reasons: list[str] = []
    tool_calls = [event for event in trace.events if isinstance(event, ToolCallEvent)]

    available_names = {tool.name for tool in scenario.available_tools}
    interaction_by_id = {
        interaction.id: interaction for interaction in scenario.expected_tool_interactions
    }
    expected_tool_names = {interaction.tool_name for interaction in interaction_by_id.values()}

    operation_representatives: dict[str, ToolCallEvent] = {}
    operation_interaction_ids: dict[str, str | None] = {}
    for event in tool_calls:
        operation_id = event.data.operation_id
        if operation_id not in operation_representatives:
            operation_representatives[operation_id] = event
            operation_interaction_ids[operation_id] = event.data.scenario_interaction_id

    matched_interaction_ids: set[str] = set()
    precision_denominator = 0
    precision_numerator = 0

    required_interactions = [
        interaction for interaction in scenario.expected_tool_interactions if interaction.required
    ]

    for operation_id, representative in operation_representatives.items():
        interaction_id = operation_interaction_ids[operation_id]
        if interaction_id is None:
            if representative.data.tool_name in available_names:
                if representative.data.tool_name not in expected_tool_names:
                    findings.append(
                        ToolSelectionFinding(
                            code="unexpected_interaction",
                            severity="warning",
                            call_id=representative.data.call_id,
                            explanation=(
                                f"The available tool {representative.data.tool_name!r} "
                                "is not associated with an expected interaction."
                            ),
                        )
                    )
                else:
                    findings.append(
                        ToolSelectionFinding(
                            code="ambiguous_interaction_match",
                            severity="warning",
                            call_id=representative.data.call_id,
                            explanation=(
                                "The tool call has no trusted scenario_interaction_id "
                                "and cannot be matched strictly."
                            ),
                        )
                    )
                    not_evaluated_reasons.append(
                        "An observed tool call lacks a trusted scenario_interaction_id."
                    )
            else:
                findings.append(
                    ToolSelectionFinding(
                        code="tool_policy_violation",
                        severity="error",
                        call_id=representative.data.call_id,
                        explanation=(
                            f"The observed tool {representative.data.tool_name!r} "
                            "is unavailable in this scenario."
                        ),
                    )
                )
                not_evaluated_reasons.append("A tool call used a tool unavailable in the scenario.")
            continue

        interaction = interaction_by_id[interaction_id]
        if representative.data.tool_name != interaction.tool_name:
            findings.append(
                ToolSelectionFinding(
                    code="ambiguous_interaction_match",
                    severity="error",
                    interaction_id=interaction_id,
                    call_id=representative.data.call_id,
                    explanation=(
                        "The trusted interaction ID is associated with a tool that "
                        "does not match the scenario."
                    ),
                )
            )
            not_evaluated_reasons.append(
                "A trusted interaction ID conflicts with the observed tool name."
            )
            continue

        precision_denominator += 1
        if interaction_id in matched_interaction_ids:
            findings.append(
                ToolSelectionFinding(
                    code="duplicate_interaction_selection",
                    severity="warning",
                    interaction_id=interaction_id,
                    call_id=representative.data.call_id,
                    explanation=("This logical operation repeats an already selected interaction."),
                )
            )
            continue

        matched_interaction_ids.add(interaction_id)
        precision_numerator += 1

    missing_findings: list[ToolSelectionFinding] = []
    for interaction in required_interactions:
        if interaction.id not in matched_interaction_ids:
            if trace.capture_status == "complete":
                missing_findings.append(
                    ToolSelectionFinding(
                        code="missing_required_interaction",
                        severity="error",
                        interaction_id=interaction.id,
                        explanation=(
                            f"The required interaction {interaction.id!r} was not selected "
                            "in the complete trace."
                        ),
                    )
                )
            else:
                not_evaluated_reasons.append(
                    f"Required interaction {interaction.id!r} was absent from a partial trace."
                )
    findings = missing_findings + findings

    coverage_numerator = sum(
        interaction.id in matched_interaction_ids for interaction in required_interactions
    )
    coverage_denominator = 0
    if trace.capture_status == "complete":
        coverage_denominator = len(required_interactions)
    else:
        for interaction in required_interactions:
            if interaction.id in matched_interaction_ids:
                coverage_denominator += 1
            elif any(call.data.scenario_interaction_id == interaction.id for call in tool_calls):
                coverage_denominator += 1

    policy_denominator = len(tool_calls)
    policy_numerator = sum(event.data.tool_name in available_names for event in tool_calls)

    partially_evaluated = bool(not_evaluated_reasons or trace.capture_status == "partial")
    meaningful_evidence = bool(tool_calls or required_interactions or matched_interaction_ids)

    if not meaningful_evidence:
        status: Literal["completed", "partially_evaluated", "not_evaluated"] = "not_evaluated"
        not_evaluated_reasons.append("No tool calls or required interactions were present.")
    elif partially_evaluated:
        status = "partially_evaluated"
    else:
        status = "completed"

    return ToolSelectionResult(
        evaluator_name=EVALUATOR_NAME,
        evaluator_version=EVALUATOR_VERSION,
        status=status,
        required_interaction_coverage=_metric(
            coverage_numerator,
            coverage_denominator,
        ),
        selection_precision=_metric(
            precision_numerator,
            precision_denominator,
        ),
        policy_compliance=_metric(
            policy_numerator,
            policy_denominator,
        ),
        findings=findings,
        not_evaluated_reasons=sorted(set(not_evaluated_reasons)),
    )
