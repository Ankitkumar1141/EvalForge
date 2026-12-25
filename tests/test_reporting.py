import json
from pathlib import Path

from evalforge import (
    CaseEvaluationResult,
    EvaluationRunReport,
    EvaluatorErrorRecord,
    RunSummary,
    evaluate_trace,
    format_report_json,
    format_report_markdown,
    load_benchmark,
    load_trace,
)

ROOT = Path(__file__).resolve().parents[1]
SCENARIO_PATH = ROOT / "benchmarks" / "task_completion" / "weather-chennai-convert-001.json"
TRACE_PATH = ROOT / "tests" / "fixtures" / "weather_trace.json"


def test_format_report_json_omits_null_evaluated_at_and_round_trips() -> None:
    report = evaluate_trace(load_trace(TRACE_PATH), load_benchmark(SCENARIO_PATH))
    rendered = format_report_json(report)
    payload = json.loads(rendered)

    assert "evaluated_at" not in payload
    assert payload["framework_name"] == "evalforge"
    assert payload["summary"]["evaluated_cases"] == 1
    assert len(payload["cases"]) == 1

    with_ts = evaluate_trace(
        load_trace(TRACE_PATH),
        load_benchmark(SCENARIO_PATH),
        evaluated_at="2026-12-25T10:00:00Z",
    )
    payload_with_ts = json.loads(format_report_json(with_ts))
    assert payload_with_ts["evaluated_at"] == "2026-12-25T10:00:00Z"


def test_format_report_markdown_includes_all_six_dimensions_and_no_composite_score() -> None:
    report = evaluate_trace(
        load_trace(TRACE_PATH),
        load_benchmark(SCENARIO_PATH),
        evaluated_at="2026-12-25T10:00:00Z",
    )
    md = format_report_markdown(report)

    assert "# EvalForge Evaluation Report" in md
    assert "without a composite reliability score" in md
    for heading in (
        "#### Tool Selection Correctness",
        "#### Tool Argument Correctness",
        "#### Failure Recovery",
        "#### State Consistency",
        "#### Instruction Adherence",
        "#### Task Completion",
    ):
        assert heading in md
    assert "`retry_resolution_rate`: `0/0` (`null`)" in md
    assert "overall score" not in md.lower()


def test_format_report_markdown_renders_validation_and_execution_errors() -> None:
    report = EvaluationRunReport(
        framework_version="0.1.0",
        summary=RunSummary(
            total_cases=2,
            evaluated_cases=0,
            validation_error_cases=1,
            execution_error_cases=1,
        ),
        cases=[
            CaseEvaluationResult(
                case_id="bad-case",
                status="validation_error",
                validation_errors=["prompt mismatch"],
            ),
            CaseEvaluationResult(
                case_id="exec-err-case",
                status="execution_error",
                execution_errors=[
                    EvaluatorErrorRecord(
                        dimension="tool_selection",
                        evaluator_name="tool_selection_correctness",
                        error_type="RuntimeError",
                        message="boom",
                    )
                ],
            ),
        ],
    )
    md = format_report_markdown(report)

    assert "#### Validation Errors" in md
    assert "- prompt mismatch" in md
    assert "#### Execution Errors" in md
    assert "`execution_error` (`RuntimeError`: boom)" in md
    assert "`not_run` (skipped due to case validation error)" in md
