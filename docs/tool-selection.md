# Tool Selection Correctness

The tool-selection evaluator is the first deterministic EvalForge evaluator. It is offline,
provider-neutral, and does not use an LLM judge.

It evaluates only:

- Required expected interactions that were selected.
- Observed interactions that were unexpected.
- Calls that used tools unavailable in the scenario.

It does not evaluate arguments, execution results, failure recovery, state consistency,
instruction adherence, or final response quality.

## Matching

Positive matches require `scenario_interaction_id` from the trace event. This field is trusted
adapter metadata. A tool name alone is never used to infer a positive match.

Repeated attempts with the same `operation_id` are one logical selection. Retries are therefore
not duplicate selections. Separate operation IDs with the same interaction ID are duplicate
selection operations and produce `duplicate_interaction_selection`.

A missing interaction ID produces `ambiguous_interaction_match` for a tool name that could
otherwise correspond to an expected tool. An available tool that is not in any expected
interaction produces `unexpected_interaction`. An unavailable tool produces
`tool_policy_violation`.

## Metrics

Required interaction coverage:

```text
matched required interactions / evaluable required interactions
```

Selection precision:

```text
matched logical operations / logical operations that can be matched strictly
```

Policy compliance:

```text
tool calls using available tools / all tool calls
```

All metrics contain `numerator`, `denominator`, and `score`. The score is between `0.0` and
`1.0`. If the denominator is zero, `score` is `null`, not `0.0` or `1.0`.

## Status

- `completed`: the available evidence was sufficient for the applicable checks.
- `partially_evaluated`: some missing or ambiguous evidence prevented a complete evaluation.
- `not_evaluated`: no meaningful evaluation could be performed.

Status is separate from pass/fail findings. Use the structured finding codes and explanations
to inspect behavior.

## Example

```python
from evalforge import load_benchmark, load_trace
from evalforge.evaluators import evaluate_tool_selection

scenario = load_benchmark("benchmarks/task_completion/weather-chennai-convert-001.json")
trace = load_trace(
    "tests/fixtures/weather_trace.json",
    scenario=scenario,
)
result = evaluate_tool_selection(trace, scenario)

print(result.model_dump_json(indent=2))
```

The included weather trace normally produces `completed` status with one matched required
interaction, one matched logical operation, and one policy-compliant tool call.

## Limitations

The evaluator cannot inspect hidden agent memory or recover missing trace metadata. It does not
attempt fuzzy interaction matching. Partial captures can make missing required interactions
unevaluable, and ambiguous calls are excluded from selection precision.
