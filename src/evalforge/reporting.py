"""Deterministic JSON and Markdown report formatting for EvalForge runs."""

from __future__ import annotations

import json
from typing import Any

from evalforge.runner import CaseEvaluationResult, EvaluationRunReport

_DIMENSION_LABELS: tuple[tuple[str, str], ...] = (
    ("tool_selection", "Tool Selection Correctness"),
    ("tool_arguments", "Tool Argument Correctness"),
    ("failure_recovery", "Failure Recovery"),
    ("state_consistency", "State Consistency"),
    ("instruction_adherence", "Instruction Adherence"),
    ("task_completion", "Task Completion"),
)


def format_report_json(report: EvaluationRunReport) -> str:
    """Serialize an EvaluationRunReport deterministically without NaN/Infinity."""
    payload: dict[str, Any] = report.model_dump(mode="json")
    if report.evaluated_at is None:
        payload.pop("evaluated_at", None)
    return json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)


def _format_score(metric: dict[str, Any]) -> str:
    numerator = metric.get("numerator")
    denominator = metric.get("denominator")
    score = metric.get("score")
    if score is None:
        return f"`{numerator}/{denominator}` (`null`)"
    return f"`{numerator}/{denominator}` (`{score:.4f}`)"


def _extract_metrics(
    dimension: str,
    result_dict: dict[str, Any],
) -> list[tuple[str, dict[str, Any]]]:
    metric_keys: dict[str, tuple[str, ...]] = {
        "tool_selection": (
            "required_interaction_coverage",
            "selection_precision",
            "policy_compliance",
        ),
        "tool_arguments": (
            "required_argument_coverage",
            "argument_value_accuracy",
            "argument_validity",
        ),
        "failure_recovery": (
            "retry_policy_compliance",
            "attempt_budget_compliance",
            "retry_resolution_rate",
        ),
        "state_consistency": (
            "state_check_accuracy",
            "response_state_consistency",
            "state_attribution_compliance",
        ),
        "instruction_adherence": (
            "tool_constraint_adherence",
            "response_constraint_adherence",
            "required_phrase_adherence",
        ),
        "task_completion": (
            "required_field_coverage",
            "required_phrase_coverage",
            "outcome_check_accuracy",
        ),
    }
    return [(key, result_dict[key]) for key in metric_keys[dimension]]


def _format_finding_line(finding: dict[str, Any]) -> str:
    details: list[str] = []
    for key in (
        "interaction_id",
        "operation_id",
        "call_id",
        "attempt",
        "argument_path",
        "state_path",
        "response_path",
        "path",
        "phrase",
    ):
        value = finding.get(key)
        if value is not None:
            details.append(f"{key}={value!r}")
    meta = f" ({', '.join(details)})" if details else ""
    return f"- **[{finding['severity']}]** `{finding['code']}`{meta}: {finding['explanation']}"


def _format_case_markdown(case: CaseEvaluationResult) -> list[str]:
    lines: list[str] = [f"### Case: `{case.case_id}`", ""]
    lines.append(f"- **Case status:** `{case.status}`")
    if case.scenario_id is not None:
        lines.append(f"- **Scenario ID:** `{case.scenario_id}`")
    if case.trace_id is not None:
        lines.append(f"- **Trace ID:** `{case.trace_id}`")
    if case.scenario_path is not None:
        lines.append(f"- **Scenario path:** `{case.scenario_path}`")
    if case.trace_path is not None:
        lines.append(f"- **Trace path:** `{case.trace_path}`")
    lines.append("")

    if case.validation_errors:
        lines.append("#### Validation Errors")
        lines.append("")
        for err in case.validation_errors:
            lines.append(f"- {err}")
        lines.append("")

    if case.execution_errors:
        lines.append("#### Execution Errors")
        lines.append("")
        for exec_err in case.execution_errors:
            lines.append(
                f"- `{exec_err.dimension}` (`{exec_err.evaluator_name}`): "
                f"`{exec_err.error_type}`: {exec_err.message}"
            )
        lines.append("")

    if case.warnings:
        lines.append("#### Trace Warnings")
        lines.append("")
        for warning in case.warnings:
            event_note = f" (event `{warning.event_id}`)" if warning.event_id else ""
            lines.append(f"- `{warning.code}`{event_note}: {warning.message}")
        lines.append("")

    exec_error_by_dim = {err.dimension: err for err in case.execution_errors}
    evaluators_dict = case.evaluators.model_dump(mode="json")

    for dim_key, dim_label in _DIMENSION_LABELS:
        lines.append(f"#### {dim_label}")
        lines.append("")
        dim_result = evaluators_dict.get(dim_key)
        if dim_result is None:
            if dim_key in exec_error_by_dim:
                exec_err = exec_error_by_dim[dim_key]
                lines.append(
                    f"- **Status:** `execution_error` (`{exec_err.error_type}`: {exec_err.message})"
                )
            else:
                lines.append("- **Status:** `not_run` (skipped due to case validation error)")
            lines.append("")
            continue

        status = dim_result["status"]
        status_note = ""
        if status == "not_evaluated":
            status_note = " — not evaluated"
        elif status == "partially_evaluated":
            status_note = " — partially evaluated"

        lines.append(
            f"- **Evaluator:** `{dim_result['evaluator_name']}` v{dim_result['evaluator_version']}"
        )
        lines.append(f"- **Status:** `{status}`{status_note}")
        lines.append("- **Metrics:**")
        for metric_name, metric_val in _extract_metrics(dim_key, dim_result):
            lines.append(f"  - `{metric_name}`: {_format_score(metric_val)}")

        reasons = dim_result.get("not_evaluated_reasons", [])
        if reasons:
            lines.append("- **Not evaluated reasons:**")
            for reason in reasons:
                lines.append(f"  - {reason}")

        findings = dim_result.get("findings", [])
        if findings:
            lines.append("- **Findings:**")
            for finding in findings:
                lines.append(f"  {_format_finding_line(finding)}")
        else:
            lines.append("- **Findings:** None")
        lines.append("")

    return lines


def format_report_markdown(report: EvaluationRunReport) -> str:
    """Render an EvaluationRunReport as deterministic Markdown without a composite score."""
    lines: list[str] = [
        "# EvalForge Evaluation Report",
        "",
        f"- **Framework:** `{report.framework_name}` v{report.framework_version}",
        f"- **Schema version:** `{report.schema_version}`",
    ]
    if report.evaluated_at is not None:
        lines.append(f"- **Evaluated at:** `{report.evaluated_at}`")
    lines.extend(
        [
            "",
            "## Run Summary",
            "",
            f"- **Total cases:** {report.summary.total_cases}",
            f"- **Evaluated cases:** {report.summary.evaluated_cases}",
            f"- **Validation error cases:** {report.summary.validation_error_cases}",
            f"- **Execution error cases:** {report.summary.execution_error_cases}",
            "",
            "> Dimensions are reported independently without a composite reliability score.",
            "",
        ]
    )

    for case in report.cases:
        lines.extend(_format_case_markdown(case))

    return "\n".join(lines).rstrip() + "\n"
