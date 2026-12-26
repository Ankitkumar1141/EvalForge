# EvalForge Architecture

EvalForge evaluates recorded agent execution traces against expected scenarios. Evaluation is
local and deterministic: the framework does not create an agent, invoke tools, call an LLM
provider, or depend on a dashboard.

## Data Flow

    Scenario JSON and Trace JSON, JSONL, or manifest
       -> Loaders and strict schemas
       -> Scenario validation and trace warnings
       -> Evaluation runner
       -> Six independent evaluators
       -> Independent result dimensions
       -> Deterministic JSON or Markdown reporting

The CLI exposes validation and evaluation over the same loading, runner, and reporting APIs.

## Main Components

- src/evalforge/schemas.py defines versioned scenario, trace, event, and result models.
- src/evalforge/loaders.py reads scenario and trace JSON, JSONL streams, directories, and manifests.
- src/evalforge/validation.py checks traces against scenarios and reports capture limitations.
- src/evalforge/evaluators/ contains six independent evaluators.
- src/evalforge/runner.py invokes evaluators independently and records per-case errors.
- src/evalforge/reporting.py formats deterministic JSON and Markdown reports.
- src/evalforge/cli.py exposes evalforge validate and evalforge run; __main__.py supports
  python -m evalforge.

## Scenarios and Traces

A scenario states the task, available tools, execution policy, expected tool interactions, and
outcome checks. A trace records the task snapshot, ordered events, captured state instrumentation,
and final response for one execution. Scenario expectations are authoritative; trace fields are
observations. A trace may be evaluated against a scenario only when its scenario ID and task
snapshot match.

Tool calls and results correlate by call ID. Retries share an operation ID and increase the
attempt number. Evaluators report insufficient evidence when a trace is partial or a needed state
surface was not captured. They do not infer hidden state or unrecorded agent reasoning.

## Repository Layout

- src/evalforge/ — schemas, loading, validation, evaluation, reporting, and CLI.
- benchmarks/ — six example scenarios, trace stream, and benchmark manifest.
- tests/ — evaluator, loader, runner, reporting, CLI, and benchmark tests with trace fixtures.
- docs/ — schema, architecture, CLI, and per-dimension references.

See [Schemas and Validation](schemas.md), [Runner, Reporting, and CLI](cli-and-runner.md), and the
six dimension pages for detailed contracts.
