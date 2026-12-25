# EvalForge Documentation

Welcome to the documentation for **EvalForge**, a deterministic, provider-neutral, offline-capable
framework for evaluating AI agent reliability from recorded execution traces.

## Core Reference

- [Schemas and Validation](schemas.md) — Versioned Pydantic v2 models (`Trace`, `BenchmarkScenario`),
  JSON/JSONL loaders, integrity rules, and trace warnings.
- [Runner, Reporting, and CLI](cli-and-runner.md) — Multi-dimension evaluation runner APIs,
  deterministic JSON/Markdown report formats, CLI usage, and exit codes.

## Six Evaluation Dimensions

Each dimension is evaluated independently with zero-denominator `null` scores and structured findings:

1. [Tool Selection Correctness](tool-selection.md)
2. [Tool Argument Correctness](tool-arguments.md)
3. [Failure Recovery](failure-recovery.md)
4. [State Consistency](state-consistency.md)
5. [Instruction Adherence](instruction-adherence.md)
6. [Task Completion](task-completion.md)

## Contributing

- [Contributing Guide](../CONTRIBUTING.md) — Environment setup, running checks, adding evaluators
  and benchmark scenarios, and pull request workflow.

## Legacy n8n Model-Answer Comparison Workflow

The original n8n LLM answer-quality comparison workflow is preserved separately from EvalForge's
agent reliability core:

- [Workflow Architecture](architecture.md)
- [Evaluation Methodology](evaluation-methodology.md)
- [Setup Guide](setup-guide.md)
