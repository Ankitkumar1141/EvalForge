# Tool Argument Correctness

The tool-argument evaluator deterministically compares matched tool calls against the
argument expectations in a benchmark scenario. It is fully offline and does not use an
LLM judge or execute tools.

It evaluates only:

- Required argument coverage.
- Argument value accuracy.
- Argument validity.

It does not evaluate missing tool selection, tool results, recovery, state consistency,
instruction adherence, or task completion.

## Matching

Positive matching requires `scenario_interaction_id`. Tool names are not used to infer a
match. Unknown IDs and wrong-tool associations follow the existing scenario validation
contract. Calls without trusted IDs are excluded.

## Exact mode

In exact mode, every key is required, nested object key sets match exactly, arrays use
ordered recursive comparison, and extras are invalid.

## Schema mode

Schema mode supports only:

- `type`
- `properties`
- `required`
- `additionalProperties`
- `items`
- `const`
- `enum`
- `minItems`
- `maxItems`

Unsupported keywords are rejected. `type` accepts one supported type string. Extra
properties are rejected unless `additionalProperties` is true.

## Numeric tolerance

Numeric values are exact by default. An optional `numeric_tolerances` list can declare a
JSON Pointer and inclusive, finite, non-negative tolerance. Exact-mode array indices
resolve against the expected array. In schema mode, an index traverses the reusable
`items` schema and the tolerance applies to matching observed array elements.

```json
{
  "path": "/latitude",
  "tolerance": 0.0001
}
```

## Metrics

- Required argument coverage: supplied required paths divided by evaluated required paths.
  It is structural and observation-dependent: a missing required object counts once,
  while a present correctly typed object allows traversal to its required descendants.
  A present object with the wrong type counts as supplied but remains invalid.
- Argument value accuracy: matched expected value checks divided by all expected value
  checks. Optional absent values and type-only scalar constraints do not count. Missing
  required schema objects count only required expected-value descendants. Arrays are one
  composite check per array path.
- Argument validity: matched tool-call attempts with no violations divided by matched
  tool-call attempts.

A zero denominator produces a `null` score.

## Retries and status

Every retry attempt is evaluated independently. `completed` means a complete trace with
matched calls and no untagged calls. `partially_evaluated` means matched calls have
partial evidence or untagged calls accompany matched calls. `not_evaluated` means no
argument evidence could be matched.
