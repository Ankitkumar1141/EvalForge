import json
import os
import subprocess
import sys
from pathlib import Path

from evalforge.cli import main

ROOT = Path(__file__).resolve().parents[1]
SCENARIO_PATH = ROOT / "benchmarks" / "task_completion" / "weather-chennai-convert-001.json"
TRACE_PATH = ROOT / "tests" / "fixtures" / "weather_trace.json"
MANIFEST_PATH = ROOT / "benchmarks" / "manifest.json"
TRACES_JSONL_PATH = ROOT / "benchmarks" / "traces.jsonl"


def test_cli_validate_commands(capsys) -> None:
    code = main(["validate", "--scenario", str(SCENARIO_PATH), "--trace", str(TRACE_PATH)])
    assert code == 0
    assert "Validation succeeded." in capsys.readouterr().out

    manifest_code = main(["validate", "--manifest", str(MANIFEST_PATH)])
    assert manifest_code == 0
    assert "Validation succeeded." in capsys.readouterr().out

    bad_code = main(
        ["validate", "--scenario", str(SCENARIO_PATH), "--manifest", str(MANIFEST_PATH)]
    )
    assert bad_code == 2
    assert "cannot be combined" in capsys.readouterr().err


def test_cli_run_json_and_markdown_outputs(tmp_path: Path, capsys) -> None:
    json_out = tmp_path / "report.json"
    code = main(
        [
            "run",
            "--scenario",
            str(SCENARIO_PATH),
            "--trace",
            str(TRACE_PATH),
            "--format",
            "json",
            "--output",
            str(json_out),
            "--evaluated-at",
            "2026-12-25T10:00:00Z",
        ]
    )
    assert code == 0
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["summary"]["evaluated_cases"] == 1
    assert payload["evaluated_at"] == "2026-12-25T10:00:00Z"

    md_code = main(
        [
            "run",
            "--benchmarks",
            str(ROOT / "benchmarks"),
            "--traces",
            str(TRACES_JSONL_PATH),
            "--format",
            "markdown",
        ]
    )
    assert md_code == 0
    stdout = capsys.readouterr().out
    assert "# EvalForge Evaluation Report" in stdout
    assert "**Total cases:** 6" in stdout


def test_cli_run_exit_codes_for_validation_and_argument_errors(tmp_path: Path, capsys) -> None:
    missing_trace = tmp_path / "missing.json"
    code_validation = main(["run", "--scenario", str(SCENARIO_PATH), "--trace", str(missing_trace)])
    assert code_validation == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["summary"]["validation_error_cases"] == 1

    code_args = main(["run", "--scenario", str(SCENARIO_PATH)])
    assert code_args == 2
    assert "must be provided together" in capsys.readouterr().err


def test_python_module_entrypoint() -> None:
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    proc = subprocess.run(
        [sys.executable, "-m", "evalforge", "validate", "--manifest", str(MANIFEST_PATH)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "Validation succeeded." in proc.stdout
