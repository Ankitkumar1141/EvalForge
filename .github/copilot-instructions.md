# GitHub Copilot Instructions

## Project
EvalForge is a deterministic, provider-neutral, offline-capable Python framework for evaluating recorded AI agent traces against benchmark scenarios. It measures six independent dimensions: tool selection correctness, tool argument correctness, failure recovery, state consistency, instruction adherence, and task completion. It does not execute agents or tools, use paid APIs or LLM judges, or produce a composite reliability score.

## Architecture and data flow
Scenarios (`BenchmarkScenario`) declare the task, available tools, policies, expected interactions, and outcome checks. Traces (`Trace`) record the matching task snapshot and ordered execution events. Versioned strict Pydantic v2 schemas define both formats and result models; loaders read local JSON, JSONL, directories, and manifests into validated models. `validation.py` checks scenario/trace matching and trusted interaction annotations, and surfaces non-fatal capture warnings. The runner loads or accepts validated pairs, runs each evaluator independently, and isolates per-case validation or execution errors. Each module in `src/evalforge/evaluators/` evaluates observable evidence for one dimension and returns that dimension's status, metrics, findings, and any reasons evidence is insufficient. `reporting.py` serializes deterministic JSON and Markdown; the CLI uses these same loading, validation, runner, and reporting APIs.

## Implementation conventions
- Support Python 3.11 and newer; project tooling targets 3.11 and CI uses 3.13.
- Keep code typed and consistent with the existing strict MyPy configuration, Pydantic v2 models, and Ruff settings (100-character lines; `E`, `F`, `I`, `UP`, `B`). Prefer simple, maintainable implementations and follow nearby patterns.
- Preserve strict schema validation and existing validation/error behavior. Extend schemas and result models using established conventions; do not silently coerce or accept unknown fields where current models reject them.

## Tests and changes
- Use pytest and the existing local fixtures/builders. Add deterministic regression coverage for bug fixes and behavior changes.
- Tests must remain offline: do not add network calls, provider credentials, external API requirements, or live tool execution.
- Keep all six dimensions independent; do not add an aggregate or composite reliability score or LLM-based judging.
- Preserve backward compatibility unless the requested task explicitly requires a breaking change. Keep changes scoped to the issue and update README or relevant docs when behavior, schemas, or CLI behavior changes.
- Follow `CONTRIBUTING.md` for setup, verification, benchmark conventions, and pull request workflow. Inspect the implementation and docs before assuming a feature or contract exists.
