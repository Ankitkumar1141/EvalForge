# Failure Recovery

The failure-recovery evaluator deterministically checks retry policy compliance, attempt budget
compliance, and observed retry resolution across recorded execution traces. It is fully offline,
provider-neutral, and does not use an LLM judge or execute tools.

It evaluates only:

- Whether observed retries and terminal stops comply with `error.retryable`.
- Whether total tool-call attempts stay within `execution_policy.max_tool_attempts`.
- Whether retried operations (`attempt >= 2`) resolve to a successful tool result.

It does not evaluate tool selection, argument correctness, state consistency, instruction
adherence, or final response quality.

## Operation grouping and chronology

Tool calls are grouped by `operation_id` and evaluated in sequence order. A `FailedToolResult` is
treated as followed by an observed retry only when the trace sequence establishes:

```text
tool_call(attempt=i).sequence < tool_result(call_i).sequence < tool_call(attempt=i+1).sequence
```

Malformed event ordering (such as a retry placed before the prior result, a result before its call,
or non-contiguous sequence numbers) is rejected during `Trace` validation.

## Metrics

All three metrics are evaluated independently and return `numerator`, `denominator`, and `score`
(`0.0` to `1.0`, or `null` when `denominator == 0`).

### 1. Retry policy compliance

- **Complete traces (`capture_status == "complete"`):** evaluates every `FailedToolResult`:
  - Followed chronologically by a retry: compliant if `error.retryable` is `true`; non-compliant
    if `error.retryable` is `false`.
  - Terminal failure (no subsequent retry): compliant for both `retryable=true` and
    `retryable=false`, because `retryable=true` permits a retry without requiring one.
- **Partial traces (`capture_status == "partial"`):** evaluates only `FailedToolResult` events
  chronologically followed by an observed retry. Terminal failures are excluded because capture may
  have ended before another attempt was recorded.

### 2. Attempt budget compliance

Compares the total `ToolCallEvent` count across the trace against
`scenario.execution_policy.max_tool_attempts`:

- If `total_calls > max_tool_attempts`: `0 / 1` (`0.0`) in both complete and partial traces.
- Else if `capture_status == "complete"`: `1 / 1` (`1.0`).
- Else (`capture_status == "partial"` and `total_calls <= max_tool_attempts`): `0 / 0` (`null`).

### 3. Retry resolution rate

Evaluates retried operations (`attempt >= 2` for an `operation_id`):

- Final attempt has `SuccessfulToolResult`: `1` in numerator and denominator (complete or partial).
- Final attempt has `FailedToolResult`: `0` in numerator, `1` in denominator in a `complete` trace
  (excluded in a `partial` trace because further retries may be uncaptured).
- Final attempt lacks a `ToolResultEvent` in a `partial` trace: excluded.

An `ExpectedError` on the scenario interaction does **not** make an unresolved retry sequence
count as successful recovery.

## Findings

- `retry_after_non_retryable_error` (`error`): an observed retry followed a `FailedToolResult` with
  `retryable=false`.
- `attempt_budget_exceeded` (`error`): total `tool_call` count exceeded `max_tool_attempts`.
- `retry_exhausted_failure` (`error`): in a `complete` trace, a retried operation ended in a
  `FailedToolResult`.
- `unretried_retryable_failure` (`info`): in a `complete` trace, any terminal `FailedToolResult`
  with `retryable=true` (regardless of the operation's total attempt count) was not followed by a
  retry. Does not reduce `retry_policy_compliance`.

## Status

- `completed`: at least one tool call was present in a `complete` trace and all checks were
  evaluable.
- `partially_evaluated`: `capture_status == "partial"` or some checks could not be evaluated.
- `not_evaluated`: no tool calls were present, or trusted `scenario_interaction_id` metadata
  conflicted with the scenario.

## Example

```python
from evalforge import evaluate_failure_recovery, load_benchmark, load_trace

scenario = load_benchmark("benchmarks/task_completion/weather-chennai-convert-001.json")
trace = load_trace("tests/fixtures/weather_trace.json", scenario=scenario)
result = evaluate_failure_recovery(trace, scenario)

print(result.model_dump_json(indent=2))
```
