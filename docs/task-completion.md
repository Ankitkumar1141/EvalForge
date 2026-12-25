# Task Completion

The task-completion evaluator deterministically evaluates `scenario.expected_outcome.response`
against `trace.final_response` and observed successful tool results. It is fully offline,
provider-neutral, and does not use an LLM judge.

## Metrics

- `required_field_coverage`: `required_fields` present and non-null in `final_response.data` /
  `len(required_fields)`.
- `required_phrase_coverage`: `required_phrases` found as case-sensitive literal substrings in
  `final_response.text` / `len(required_phrases)`.
- `outcome_check_accuracy`: passed `numeric_checks` (inclusive `Decimal` tolerance) and
  `required_facts` (observed successful tool result `source_path` matching `final_response.data`
  `response_path`) / evaluated checks.

A zero denominator produces `score: null`.

## Partial traces and missing data

- If `trace.final_response` is `None` in a `partial` trace, response checks are not evaluated
  (`status="not_evaluated"`).
- If `trace.final_response` is `None` in a `complete` trace with outcome checks,
  `missing_final_response` is emitted and checks fail (`0.0`).
- For `required_facts`, missing/failed tool calls in `partial` traces or ambiguous multi-operation /
  untagged tool matches are excluded from `outcome_check_accuracy` and recorded in
  `not_evaluated_reasons`.

## Findings

- `missing_final_response` (`error`): `complete` trace lacks `final_response`.
- `missing_required_field` (`error`): required field is absent or `null`.
- `missing_required_phrase` (`error`): required literal phrase is absent from `final_response.text`.
- `numeric_check_failed` (`error`): numeric value is missing, non-numeric, or outside tolerance.
- `required_fact_mismatch` (`error`): `final_response.data` differs from observed tool result fact.
- `missing_fact_source` (`error` or `warning`): source tool result is missing/failed or ambiguous.

## Example

```python
from evalforge import evaluate_task_completion, load_benchmark, load_trace

scenario = load_benchmark("benchmarks/task_completion/weather-chennai-convert-001.json")
trace = load_trace("tests/fixtures/weather_trace.json", scenario=scenario)
result = evaluate_task_completion(trace, scenario)

print(result.model_dump_json(indent=2))
```
