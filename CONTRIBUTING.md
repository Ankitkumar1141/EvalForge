# Contributing to EvalForge

Thank you for your interest in contributing to EvalForge, an open-source framework for evaluating
AI agent reliability from recorded execution traces.

## Scope and Design Principles

- Keep the core offline and deterministic. Evaluators, loaders, runner, and CLI must not make
  provider calls or execute tools.
- Keep the six dimensions independent; do not introduce a composite reliability score.
- Do not infer positive matches or recovery links from tool names or event order when trusted
  metadata is absent.
- Preserve strict scenario and trace validation and the documented mismatch behavior.

## Development Setup

Python 3.11 or newer is required.

    git clone https://github.com/aat19-06/EvalForge.git
    cd EvalForge
    python -m pip install -e ".[dev]"

## Verification

    python -m pytest
    ruff check .
    ruff format --check .
    mypy src/

## Improving Evaluators

Each evaluator lives in src/evalforge/evaluators/ and has a specification under docs/. Keep inputs
strictly typed (Trace, BenchmarkScenario) and return the dimension's strict result model with an
independent status, metrics, structured findings, and reasons when evidence is insufficient. A
zero denominator must remain a null score. See docs/README.md for dimension references.

## Adding Scenarios and Traces

- Put scenario JSON files under benchmarks/<dimension>/<scenario-id>.json.
- Put trace fixtures under tests/fixtures/ or add JSONL records to benchmarks/traces.jsonl.
- Register scenario and trace pairs in benchmarks/manifest.json.
- Check additions locally with:

    python -m evalforge validate --manifest benchmarks/manifest.json
    python -m evalforge run --manifest benchmarks/manifest.json --format markdown

Use synthetic or appropriately redacted data. Do not commit credentials or unnecessary personal
information in traces.

## Pull Request Workflow

1. Fork the repository and create a focused branch.
2. Include deterministic offline tests for behavior changes.
3. Run the verification commands above.
4. Update the README or relevant documentation when behavior, schemas, or CLI flags change.
5. Open a pull request using the repository template.
