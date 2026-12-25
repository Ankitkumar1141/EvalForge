from pathlib import Path

from evalforge import (
    evaluate_jsonl,
    evaluate_manifest,
    load_benchmarks_directory,
)

ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS_DIR = ROOT / "benchmarks"


def test_all_benchmark_scenarios_load_and_cover_six_dimensions() -> None:
    scenarios = load_benchmarks_directory(BENCHMARKS_DIR)
    categories = {scenario.category for scenario in scenarios.values()}

    assert categories == {
        "tool_selection",
        "tool_arguments",
        "failure_recovery",
        "state_consistency",
        "instruction_adherence",
        "task_completion",
    }


def test_offline_manifest_and_jsonl_benchmark_suite_evaluate_cleanly() -> None:
    manifest_report = evaluate_manifest(BENCHMARKS_DIR / "manifest.json")
    assert manifest_report.summary.total_cases == 6
    assert manifest_report.summary.evaluated_cases == 6
    assert manifest_report.summary.validation_error_cases == 0
    assert manifest_report.summary.execution_error_cases == 0

    scenarios = load_benchmarks_directory(BENCHMARKS_DIR)
    jsonl_report = evaluate_jsonl(scenarios, BENCHMARKS_DIR / "traces.jsonl")
    assert jsonl_report.summary == manifest_report.summary
    assert [c.scenario_id for c in jsonl_report.cases] == [
        c.scenario_id for c in manifest_report.cases
    ]
