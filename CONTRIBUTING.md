# Contributing to EvalForge

Thank you for your interest in contributing to **EvalForge**, an open-source, deterministic,
provider-neutral framework for evaluating AI agent reliability from recorded execution traces.

## Scope and Design Principles

- **Offline & Deterministic:** Core evaluators, loaders, runner, and CLI must run 100% offline
  without paid APIs, live model calls, or arbitrary tool execution.
- **Six Independent Dimensions:** EvalForge evaluates Tool Selection Correctness, Tool Argument
  Correctness, Failure Recovery, State Consistency, Instruction Adherence, and Task Completion
  independently. Do not collapse dimensions into a composite reliability score.
- **No Guessing:** Never infer positive matches or recovery links from tool names or superficial
  event ordering when trusted metadata is absent.
- **Legacy Preservation:** Keep the historical n8n model-answer comparison workflow (`workflow/`,
  `results/`, `screenshots/`) separate from EvalForge's agent reliability core.

## Development Setup

Python **3.11 or newer** is required (CI runs on Python 3.13).

```shell
git clone https://github.com/aat19-06/ai-model-evaluation-automation.git
cd ai-model-evaluation-automation
python -m pip install -e ".[dev]"
```

## Running Tests and Quality Checks

Run the full verification suite before opening a pull request:

```shell
pytest -p no:cacheprovider -q
ruff check .
ruff format --check .
mypy --no-incremental
```

## The Six Evaluation Dimensions

Each dimension has its own module in `src/evalforge/evaluators/` and specification in `docs/`:

1. `tool_selection` ([docs/tool-selection.md](docs/tool-selection.md))
2. `tool_arguments` ([docs/tool-arguments.md](docs/tool-arguments.md))
3. `failure_recovery` ([docs/failure-recovery.md](docs/failure-recovery.md))
4. `state_consistency` ([docs/state-consistency.md](docs/state-consistency.md))
5. `instruction_adherence` ([docs/instruction-adherence.md](docs/instruction-adherence.md))
6. `task_completion` ([docs/task-completion.md](docs/task-completion.md))

## Improving or Adding Evaluators

- Keep evaluator inputs strictly typed (`Trace`, `BenchmarkScenario`) and revalidate mutated traces
  with `Trace.model_validate(trace.model_dump(mode="json"))`.
- Return a strict Pydantic result model (`extra="forbid"`, `strict=True`) with `status`
  (`completed`, `partially_evaluated`, `not_evaluated`), independent metrics (`numerator`,
  `denominator`, `score` where `0/0 -> null`), structured `findings`, and `not_evaluated_reasons`.
- Preserve `validate_trace_against_scenario` behavior and existing mismatch contracts.

## Adding Benchmark Scenarios and Traces

- Place scenario JSON files under `benchmarks/<dimension>/<scenario-id>.json`.
- Place trace JSON fixtures under `tests/fixtures/` (or add lines to `benchmarks/traces.jsonl`).
- Register new scenario/trace pairs in `benchmarks/manifest.json`.
- Validate locally with:

```shell
python -m evalforge validate --manifest benchmarks/manifest.json
python -m evalforge run --manifest benchmarks/manifest.json --format markdown
```

## Expected Test Coverage

Every contribution must include offline, deterministic pytest coverage for:

- Nominal passing cases and expected failures.
- Edge cases (partial traces, missing results, zero denominators, invalid inputs).
- Determinism and JSON round-trip serialization where applicable.

## Pull Request Workflow

1. Fork the repository and create a focused branch for your change.
2. Keep changes scoped—avoid unrelated refactors or formatting churn.
3. Ensure `pytest`, `ruff check`, `ruff format --check`, and `mypy` all pass.
4. Update relevant documentation under `docs/` or `README.md` if behavior or CLI flags change.
5. Open a pull request using the repository PR template.
