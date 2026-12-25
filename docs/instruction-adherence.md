# Instruction Adherence

The instruction-adherence evaluator deterministically checks objectively verifiable scenario
constraints on tool usage, attempt budgets, and explicit response fields/phrases. It is fully
offline, provider-neutral, and does not use an LLM judge.

## Scope and limitations

`BenchmarkScenario.task.instructions` contains free-form natural-language instructions.
Deterministic offline code cannot semantically verify arbitrary prose instructions without an LLM
or human reviewer. When `task.instructions` is non-empty, `evaluate_instruction_adherence`:

- Emits an informational `unverifiable_freeform_instructions` finding.
- Records `"Free-form natural-language task.instructions cannot be semantically verified
  deterministically."` in `not_evaluated_reasons`.
- Reports `status="partially_evaluated"` rather than silently marking unverified prose as
  compliant.

## Metrics

- `tool_constraint_adherence`: compliant `tool_call` allowlist checks (plus the trace-wide
  `max_tool_attempts` check when evaluable) / evaluated tool and budget checks.
- `response_constraint_adherence`: `required_fields` present and non-null in
  `final_response.data` / `len(required_fields)`.
- `required_phrase_adherence`: `required_phrases` found as case-sensitive literal substrings in
  `final_response.text` / `len(required_phrases)`.

A zero denominator produces `score: null`.

## Findings

- `tool_allowlist_violation` (`error`): a tool call used a tool absent from `available_tools`.
- `attempt_budget_violation` (`error`): total `tool_call` count exceeded `max_tool_attempts`.
- `missing_required_response_field` (`error`): a path in `required_fields` is missing or `null`.
- `missing_required_phrase` (`error`): a literal string in `required_phrases` is missing from
  `final_response.text`.
- `unverifiable_freeform_instructions` (`info`): `task.instructions` contains natural-language
  prose outside deterministic verification.

## Example

```python
from evalforge import evaluate_instruction_adherence, load_benchmark, load_trace

scenario = load_benchmark("benchmarks/task_completion/weather-chennai-convert-001.json")
trace = load_trace("tests/fixtures/weather_trace.json", scenario=scenario)
result = evaluate_instruction_adherence(trace, scenario)

print(result.model_dump_json(indent=2))
```
