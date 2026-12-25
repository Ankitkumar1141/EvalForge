# State Consistency

The state-consistency evaluator deterministically reconstructs observable state from
`StateUpdateEvent` records and verifies `scenario.expected_outcome.state_checks`, response-state
consistency, and `source_call_id` attribution. It is fully offline, provider-neutral, and does
not use an LLM judge.

It evaluates only:

- Reconstructed observable state values (`set` and `delete` operations in `sequence` order) against
  expected tool results.
- Consistency between `final_response.data` and observable state when `response_path` is set.
- Provenance validity of `StateChange.source_call_id` annotations.

## Instrumentation and partial capture

- If `state_checks` are defined and `trace.state_instrumentation == "unavailable"`, state checks
  cannot be evaluated (`status="not_evaluated"`, all metrics `null`,
  `state_instrumentation_unavailable` warning finding).
- If `trace.capture_status == "partial"`, final state checks are excluded rather than inferred from
  incomplete captures, while observed `source_call_id` attributions remain evaluable.

## Metrics

- `state_check_accuracy`: state checks where `state_path` exists and matches the observed
  successful tool result's `source_path` / evaluated state checks.
- `response_state_consistency`: state checks with `response_path` where `final_response.data`
  matches the observable state value / evaluated response-state checks.
- `state_attribution_compliance`: `StateChange` records with valid `source_call_id` provenance /
  attributed `StateChange` records.

A zero denominator produces `score: null`.

## Findings

- `missing_state_value` (`error`): `state_path` is absent (or deleted) in reconstructed state.
- `state_value_mismatch` (`error`): state value differs from the observed tool result value.
- `response_state_mismatch` (`error`): `final_response.data` at `response_path` is missing or
  differs from observable state.
- `invalid_state_attribution` (`error`): `source_call_id` lacks a prior successful result or
  conflicts with `StateCheck.source_interaction_id`.
- `missing_state_source` (`error`): `source_interaction_id` was not called, failed, or omitted
  `source_path`.
- `ambiguous_state_source` (`warning`): multiple operations or untagged calls prevent uniquely
  identifying the source result.
- `state_instrumentation_unavailable` (`warning`): scenario defines `state_checks` while
  `state_instrumentation` is `unavailable`.

## Example

```python
from evalforge import evaluate_state_consistency, load_benchmark, load_trace

scenario = load_benchmark("benchmarks/task_completion/weather-chennai-convert-001.json")
trace = load_trace("tests/fixtures/weather_trace.json", scenario=scenario)
result = evaluate_state_consistency(trace, scenario)

print(result.model_dump_json(indent=2))
```
