# EvalForge

**An Open-Source AI Agent Reliability Evaluation Framework.**

EvalForge is a deterministic, provider-neutral, offline-capable Python framework for evaluating
recorded AI agent execution traces across six independent reliability dimensions—without paid APIs,
LLM judges, or arbitrary composite scores.

## Why Agent Reliability Evaluation Matters

Evaluating final text quality alone hides whether an agent called the right tools, passed valid
arguments, handled tool errors properly, kept application state consistent, or followed constraints.
EvalForge separates **execution reliability** from **answer prose** using strict schemas, replayed
traces, and transparent per-dimension evidence.

## What EvalForge Evaluates

EvalForge evaluates recorded `Trace` files against versioned `BenchmarkScenario` definitions across
**six independent dimensions**:

| # | Dimension | Evaluator | Specification |
|---|---|---|---|
| 1 | **Tool Selection Correctness** | `evaluate_tool_selection` | [docs/tool-selection.md](docs/tool-selection.md) |
| 2 | **Tool Argument Correctness** | `evaluate_tool_arguments` | [docs/tool-arguments.md](docs/tool-arguments.md) |
| 3 | **Failure Recovery** | `evaluate_failure_recovery` | [docs/failure-recovery.md](docs/failure-recovery.md) |
| 4 | **State Consistency** | `evaluate_state_consistency` | [docs/state-consistency.md](docs/state-consistency.md) |
| 5 | **Instruction Adherence** | `evaluate_instruction_adherence` | [docs/instruction-adherence.md](docs/instruction-adherence.md) |
| 6 | **Task Completion** | `evaluate_task_completion` | [docs/task-completion.md](docs/task-completion.md) |

Each dimension reports its own `status` (`completed`, `partially_evaluated`, `not_evaluated`),
independent `{numerator, denominator, score}` metrics (`null` on zero denominator),
`not_evaluated_reasons`, and structured `findings`. **EvalForge never combines these into an
arbitrary composite reliability score.**

### What EvalForge Deliberately Does Not Evaluate

- Live agent execution or arbitrary tool invocation (it evaluates recorded traces offline).
- Hidden agent memory or uncaptured internal reasoning.
- Free-form semantic prose equivalence via LLM-as-a-judge.
- Cross-operation fallback recovery without explicit trace/scenario support.

## Architecture and Execution Flow

```text
Scenario JSON + Trace JSON / JSONL / Manifest
  │
  ▼  loaders.py & schemas.py (Pydantic v2 strict validation)
  │  validation.py (task snapshot, interaction tags, non-fatal warnings)
  ▼
runner.py (runs all 6 evaluators independently; isolates validation/execution errors)
  │
  ▼
reporting.py (deterministic JSON & Markdown reports) / cli.py (`evalforge validate` & `evalforge run`)
```

See [docs/README.md](docs/README.md) for the full documentation index.

## Installation

Python **3.11 or newer** is required (CI runs on Python 3.13).

```shell
python -m pip install -e ".[dev]"
```

## Quickstart (Python)

```python
from pathlib import Path

from evalforge import evaluate_files, format_report_markdown

report = evaluate_files(
    Path("benchmarks/task_completion/weather-chennai-convert-001.json"),
    Path("tests/fixtures/weather_trace.json"),
)
print(format_report_markdown(report))
```

## CLI Usage

Validate scenarios, traces, JSONL streams, or manifests:

```shell
evalforge validate --manifest benchmarks/manifest.json
```

Run all six evaluators and output JSON or Markdown (`python -m evalforge` is also supported):

```shell
evalforge run --manifest benchmarks/manifest.json --format markdown
evalforge run --benchmarks benchmarks --traces benchmarks/traces.jsonl --format json --output report.json
evalforge run --scenario benchmarks/task_completion/weather-chennai-convert-001.json --trace tests/fixtures/weather_trace.json
```

See [docs/cli-and-runner.md](docs/cli-and-runner.md) for all flags and exit codes (`0`, `1`, `2`).

## Offline Benchmark Suite

Bundled offline scenarios and traces live under `benchmarks/` and `tests/fixtures/`, covering all
six `CoreDimension` categories via [benchmarks/manifest.json](benchmarks/manifest.json) and
[benchmarks/traces.jsonl](benchmarks/traces.jsonl).

## Example Reports

<details>
<summary>Example JSON report structure (single case)</summary>

```json
{
  "framework_name": "evalforge",
  "framework_version": "0.1.0",
  "schema_version": "1.0",
  "summary": {
    "total_cases": 1,
    "evaluated_cases": 1,
    "validation_error_cases": 0,
    "execution_error_cases": 0
  },
  "cases": [
    {
      "case_id": "trace-weather-chennai-0001",
      "scenario_id": "weather-chennai-convert-001",
      "status": "evaluated"
    }
  ]
}
```

</details>

<details>
<summary>Example Markdown report excerpt</summary>

```markdown
# EvalForge Evaluation Report

- **Framework:** `evalforge` v0.1.0
- **Schema version:** `1.0`

## Run Summary

- **Total cases:** 1
- **Evaluated cases:** 1
- **Validation error cases:** 0
- **Execution error cases:** 0

> Dimensions are reported independently without a composite reliability score.
```

</details>

## Running Tests and Development Checks

```shell
pytest -p no:cacheprovider -q
ruff check .
ruff format --check .
mypy --no-incremental
```

All tests use local fixtures and run completely offline.

## Contributing

Contributions are welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md) before opening an issue
or pull request.

## Legacy n8n Model-Answer Comparison

The original n8n workflow remains preserved at
[workflow/ai-model-evaluation.json](workflow/ai-model-evaluation.json), with its supporting
documentation in [docs/architecture.md](docs/architecture.md),
[docs/evaluation-methodology.md](docs/evaluation-methodology.md), and
[docs/setup-guide.md](docs/setup-guide.md).

That workflow compares model-generated text answers using provider APIs and an external AI judge.
It is **not** the EvalForge agent reliability evaluator and is not part of the zero-cost offline
core. Historical artifacts in `results/` and `screenshots/` are preserved for reference and do **not**
represent EvalForge agent reliability benchmarks.

## License

EvalForge and the preserved project assets are distributed under the MIT License; see
[LICENSE](LICENSE).
