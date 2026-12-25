"""Deterministic tool-argument correctness evaluator."""

from __future__ import annotations

from collections.abc import Mapping
from decimal import Decimal
from math import isfinite
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from evalforge.schemas import (
    BenchmarkScenario,
    ExpectedToolInteraction,
    ToolCallEvent,
    Trace,
    _is_array_schema,
    _is_canonical_array_index,
    _is_object_schema,
    _parse_json_pointer,
    _resolve_schema_pointer,
)
from evalforge.validation import (
    InteractionToolMismatchError,
    RepeatedInteractionOperationError,
    validate_trace_against_scenario,
)

EVALUATOR_NAME = "tool_argument_correctness"
EVALUATOR_VERSION = "1.0"
ToleranceMap = Mapping[Any, int | float]


class StrictResultModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class ToolArgumentMetric(StrictResultModel):
    numerator: int | None
    denominator: int | None
    score: float | None


class ToolArgumentFinding(StrictResultModel):
    code: Literal[
        "missing_required_argument",
        "argument_value_mismatch",
        "argument_type_mismatch",
        "unexpected_argument",
        "argument_structure_mismatch",
        "numeric_tolerance_exceeded",
        "ambiguous_interaction_match",
    ]
    severity: Literal["info", "warning", "error"]
    interaction_id: str | None = None
    call_id: str | None = None
    operation_id: str | None = None
    attempt: int | None = None
    argument_path: str
    explanation: str


class ToolArgumentResult(StrictResultModel):
    evaluator_name: str
    evaluator_version: str
    status: Literal["completed", "partially_evaluated", "not_evaluated"]
    required_argument_coverage: ToolArgumentMetric
    argument_value_accuracy: ToolArgumentMetric
    argument_validity: ToolArgumentMetric
    findings: list[ToolArgumentFinding]
    not_evaluated_reasons: list[str]


def _metric(numerator: int, denominator: int) -> ToolArgumentMetric:
    if denominator == 0:
        return ToolArgumentMetric(numerator=0, denominator=0, score=None)
    return ToolArgumentMetric(
        numerator=numerator,
        denominator=denominator,
        score=numerator / denominator,
    )


def _join(path: str, key: str) -> str:
    escaped = key.replace("~", "~0").replace("/", "~1")
    return f"{path}/{escaped}" if path != "/" else f"/{escaped}"


def _index(path: str, index: int) -> str:
    return f"{path}/{index}" if path != "/" else f"/{index}"


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)


def _json_type_name(value: Any) -> str:
    if isinstance(value, bool):
        return "boolean"
    if _is_number(value):
        return "number"
    if isinstance(value, str):
        return "string"
    if value is None:
        return "null"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def _strict_types_equal(observed: Any, expected: Any) -> bool:
    if _json_type_name(observed) != _json_type_name(expected):
        return False
    if _is_number(expected):
        return bool(observed == expected)
    if expected is None or observed is None:
        return expected is None and observed is None
    if isinstance(expected, str) or isinstance(observed, str):
        return isinstance(observed, str) and isinstance(expected, str) and observed == expected
    if isinstance(expected, list) or isinstance(observed, list):
        if not isinstance(expected, list) or not isinstance(observed, list):
            return False
        if len(expected) != len(observed):
            return False
        return all(_strict_types_equal(a, b) for a, b in zip(observed, expected, strict=True))
    if isinstance(expected, dict) or isinstance(observed, dict):
        if not isinstance(expected, dict) or not isinstance(observed, dict):
            return False
        if set(expected) != set(observed):
            return False
        return all(_strict_types_equal(observed[key], expected[key]) for key in expected)
    return bool(type(observed) is type(expected) and observed == expected)


def _numeric_value_matches(
    expected: Any,
    observed: Any,
    path: str,
    tolerance_map: ToleranceMap,
) -> bool:
    if not _is_number(expected) or not _is_number(observed):
        return False
    tolerance = _tolerance_for_path(path, tolerance_map)
    if tolerance is None:
        return bool(observed == expected)
    return bool(abs(Decimal(str(observed)) - Decimal(str(expected))) <= Decimal(str(tolerance)))


def _tolerance_for_path(path: str, tolerance_map: ToleranceMap) -> float | None:
    direct = tolerance_map.get(path)
    if direct is not None:
        return direct
    tokens = _parse_json_pointer(path)
    for pattern, tolerance in tolerance_map.items():
        if not isinstance(pattern, tuple) or len(pattern) != len(tokens):
            continue
        if all(
            (expected is None and _is_canonical_array_index(actual)) or expected == actual
            for expected, actual in zip(pattern, tokens, strict=True)
        ):
            return tolerance
    return None


def _schema_tolerance_map(
    schema: dict[str, Any],
    tolerances: Mapping[str, int | float],
) -> ToleranceMap:
    result: dict[tuple[str | None, ...], int | float] = {}
    for pointer, tolerance in tolerances.items():
        pattern, _ = _resolve_schema_pointer(schema, pointer)
        result[pattern] = tolerance
    return result


def _expected_value_matches(
    expected: Any,
    observed: Any,
    path: str,
    tolerance_map: ToleranceMap,
) -> bool:
    if _is_number(expected) or _is_number(observed):
        return _numeric_value_matches(expected, observed, path, tolerance_map)
    return _strict_types_equal(observed, expected)


def _exact_values_match(
    expected: Any,
    observed: Any,
    path: str,
    tolerance_map: ToleranceMap,
) -> bool:
    if isinstance(expected, dict):
        return (
            isinstance(observed, dict)
            and set(expected) == set(observed)
            and all(
                _exact_values_match(expected[key], observed[key], _join(path, key), tolerance_map)
                for key in expected
            )
        )
    if isinstance(expected, list):
        return (
            isinstance(observed, list)
            and len(expected) == len(observed)
            and all(
                _exact_values_match(
                    expected_item, observed_item, _index(path, index), tolerance_map
                )
                for index, (expected_item, observed_item) in enumerate(
                    zip(expected, observed, strict=True)
                )
            )
        )
    return _expected_value_matches(expected, observed, path, tolerance_map)


def _finding(
    findings: list[ToolArgumentFinding],
    seen: set[tuple[str, str, str]],
    code: Literal[
        "missing_required_argument",
        "argument_value_mismatch",
        "argument_type_mismatch",
        "unexpected_argument",
        "argument_structure_mismatch",
        "numeric_tolerance_exceeded",
    ],
    call: ToolCallEvent,
    interaction_id: str,
    path: str,
    explanation: str,
) -> None:
    key = (code, call.data.call_id, path)
    if key in seen:
        return
    seen.add(key)
    findings.append(
        ToolArgumentFinding(
            code=code,
            severity="error",
            interaction_id=interaction_id,
            call_id=call.data.call_id,
            operation_id=call.data.operation_id,
            attempt=call.data.attempt,
            argument_path=path,
            explanation=explanation,
        )
    )


def _required_exact(
    expected: Any,
    observed: Any,
    path: str,
    supplied: list[tuple[str, bool]],
) -> None:
    if isinstance(expected, dict):
        if not isinstance(observed, dict):
            supplied.append((path, True))
            return
        for key, child in expected.items():
            child_path = _join(path, key)
            if key not in observed:
                if isinstance(child, dict):
                    supplied.append((child_path, False))
                else:
                    supplied.append((child_path, False))
            elif isinstance(child, dict):
                _required_exact(child, observed[key], child_path, supplied)
            else:
                supplied.append((child_path, True))
        return
    supplied.append((path, isinstance(observed, type(observed))))


def _required_exact_root(
    expected: dict[str, Any],
    observed: dict[str, Any],
) -> list[tuple[str, bool]]:
    supplied: list[tuple[str, bool]] = []
    for key, child in expected.items():
        child_path = _join("/", key)
        if key not in observed:
            if isinstance(child, dict):
                supplied.append((child_path, False))
            else:
                supplied.append((child_path, False))
        elif isinstance(child, dict):
            _required_exact(child, observed[key], child_path, supplied)
        else:
            supplied.append((child_path, True))
    return supplied


def _required_schema(
    schema: dict[str, Any],
    observed: Any,
    path: str,
) -> list[tuple[str, bool]]:
    if not isinstance(observed, dict):
        return []
    required = schema.get("required", [])
    properties = schema.get("properties", {})
    result: list[tuple[str, bool]] = []
    if not isinstance(required, list) or not isinstance(properties, dict):
        return result
    for name in required:
        if not isinstance(name, str):
            continue
        child_path = _join(path, name)
        child_schema = properties.get(name)
        if not isinstance(child_schema, dict):
            continue
        if name not in observed:
            result.append((child_path, False))
        elif _is_object_schema(child_schema) and isinstance(observed[name], dict):
            result.extend(_required_schema(child_schema, observed[name], child_path))
        else:
            result.append((child_path, True))
    return result


def _strict_schema_type(schema_type: str, observed: Any) -> bool:
    if schema_type == "string":
        return isinstance(observed, str)
    if schema_type == "integer":
        return isinstance(observed, int) and not isinstance(observed, bool)
    if schema_type == "number":
        return _is_number(observed)
    if schema_type == "boolean":
        return isinstance(observed, bool)
    if schema_type == "null":
        return observed is None
    if schema_type == "array":
        return isinstance(observed, list)
    if schema_type == "object":
        return isinstance(observed, dict)
    return False


def _exact_compare(
    expected: Any,
    observed: Any,
    path: str,
    call: ToolCallEvent,
    interaction_id: str,
    findings: list[ToolArgumentFinding],
    seen: set[tuple[str, str, str]],
    tolerance_map: ToleranceMap,
    stop_after_first: bool = False,
) -> bool:
    if isinstance(expected, dict):
        if not isinstance(observed, dict):
            _finding(
                findings,
                seen,
                "argument_type_mismatch",
                call,
                interaction_id,
                path,
                f"Expected an object at {path}.",
            )
            return False
        valid = True
        for key in sorted(set(observed) - set(expected)):
            key_path = _join(path, key)
            _finding(
                findings,
                seen,
                "unexpected_argument",
                call,
                interaction_id,
                key_path,
                f"Unexpected argument at {key_path}.",
            )
            valid = False
            if stop_after_first:
                return False
        for key in expected:
            key_path = _join(path, key)
            if key not in observed:
                _finding(
                    findings,
                    seen,
                    "missing_required_argument",
                    call,
                    interaction_id,
                    key_path,
                    f"Missing required argument at {key_path}.",
                )
                valid = False
                if stop_after_first:
                    break
                continue
            if not _exact_compare(
                expected[key],
                observed[key],
                key_path,
                call,
                interaction_id,
                findings,
                seen,
                tolerance_map,
                stop_after_first,
            ):
                valid = False
                if stop_after_first:
                    break
        return valid

    if isinstance(expected, list):
        if not isinstance(observed, list):
            _finding(
                findings,
                seen,
                "argument_type_mismatch",
                call,
                interaction_id,
                path,
                f"Expected an array at {path}.",
            )
            return False
        if len(expected) != len(observed):
            _finding(
                findings,
                seen,
                "argument_structure_mismatch",
                call,
                interaction_id,
                path,
                f"Array length at {path} differs from the expected length.",
            )
            return False
        valid = True
        for index, (expected_item, observed_item) in enumerate(
            zip(expected, observed, strict=True)
        ):
            item_path = _index(path, index)
            if not _exact_compare(
                expected_item,
                observed_item,
                item_path,
                call,
                interaction_id,
                findings,
                seen,
                tolerance_map,
                True,
            ):
                valid = False
                break
        return valid

    if isinstance(expected, bool) or isinstance(observed, bool):
        if not (isinstance(expected, bool) and isinstance(observed, bool) and expected == observed):
            if isinstance(expected, bool) and isinstance(observed, bool):
                _finding(
                    findings,
                    seen,
                    "argument_value_mismatch",
                    call,
                    interaction_id,
                    path,
                    f"Expected {expected!r} at {path}, observed {observed!r}.",
                )
            else:
                _finding(
                    findings,
                    seen,
                    "argument_type_mismatch",
                    call,
                    interaction_id,
                    path,
                    f"Expected boolean at {path}, observed a different JSON type.",
                )
            return False
        return True

    if _is_number(expected) or _is_number(observed):
        if not _is_number(expected) or not _is_number(observed):
            _finding(
                findings,
                seen,
                "argument_type_mismatch",
                call,
                interaction_id,
                path,
                f"Expected numeric value at {path}.",
            )
            return False
        tolerance = _tolerance_for_path(path, tolerance_map)
        matched = _numeric_value_matches(expected, observed, path, tolerance_map)
        if not matched:
            if tolerance is not None:
                _finding(
                    findings,
                    seen,
                    "numeric_tolerance_exceeded",
                    call,
                    interaction_id,
                    path,
                    f"Numeric value at {path} differs from {expected!r} beyond tolerance.",
                )
            else:
                _finding(
                    findings,
                    seen,
                    "argument_value_mismatch",
                    call,
                    interaction_id,
                    path,
                    f"Expected {expected!r} at {path}, observed {observed!r}.",
                )
            return False
        return True

    if expected is None or observed is None:
        if expected is None and observed is None:
            return True
        _finding(
            findings,
            seen,
            "argument_type_mismatch",
            call,
            interaction_id,
            path,
            f"Unexpected JSON type at {path}.",
        )
        return False

    if not isinstance(observed, type(expected)):
        _finding(
            findings,
            seen,
            "argument_type_mismatch",
            call,
            interaction_id,
            path,
            f"Unexpected JSON type at {path}.",
        )
        return False
    if observed != expected:
        _finding(
            findings,
            seen,
            "argument_value_mismatch",
            call,
            interaction_id,
            path,
            f"Expected {expected!r} at {path}, observed {observed!r}.",
        )
        return False
    return True


def _count_exact_missing_expected(expected: Any) -> int:
    if isinstance(expected, dict):
        return sum(_count_exact_missing_expected(child) for child in expected.values())
    if isinstance(expected, list):
        return 1
    return 1


def _exact_value_accuracy(
    expected: Any,
    observed: Any,
    path: str,
    tolerance_map: ToleranceMap,
) -> tuple[int, int]:
    if isinstance(expected, dict):
        if not isinstance(observed, dict):
            return 0, _count_exact_missing_expected(expected)
        numerator = 0
        denominator = 0
        for key, child in expected.items():
            child_path = _join(path, key)
            if key not in observed:
                denominator += _count_exact_missing_expected(child)
            else:
                child_num, child_den = _exact_value_accuracy(
                    child,
                    observed[key],
                    child_path,
                    tolerance_map,
                )
                numerator += child_num
                denominator += child_den
        return numerator, denominator

    if isinstance(expected, list):
        if not isinstance(observed, list):
            return 0, 1
        array_matches = _exact_values_match(expected, observed, path, tolerance_map)
        return (1 if array_matches else 0), 1

    if isinstance(expected, bool) or isinstance(observed, bool):
        if isinstance(expected, bool) and isinstance(observed, bool) and observed == expected:
            return 1, 1
        return 0, 1

    if _is_number(expected) or _is_number(observed):
        return (1 if _expected_value_matches(expected, observed, path, tolerance_map) else 0), 1

    if expected is None or observed is None:
        return (1 if expected is None and observed is None else 0), 1

    return (1 if _strict_types_equal(observed, expected) else 0), 1


def _schema_expected_value_count(
    schema: dict[str, Any],
) -> int:
    if _is_object_schema(schema):
        properties = schema.get("properties", {})
        required = schema.get("required", [])
        if not isinstance(properties, dict) or not isinstance(required, list):
            return 0
        return sum(
            _schema_expected_value_count(properties[name])
            for name in required
            if name in properties and isinstance(properties[name], dict)
        )
    if _is_array_schema(schema):
        return 1
    if "const" in schema or "enum" in schema:
        return 1
    return 0


def _enum_matches(schema: dict[str, Any], observed: Any) -> bool:
    enum = schema.get("enum")
    if not isinstance(enum, list):
        return True
    return any(_strict_types_equal(observed, member) for member in enum)


def _schema_value_accuracy(
    schema: dict[str, Any],
    observed: dict[str, Any],
    path: str,
    tolerance_map: ToleranceMap,
) -> tuple[int, int]:
    if not _is_object_schema(schema):
        return 0, 0
    numerator = 0
    denominator = 0
    required = schema.get("required", [])
    properties = schema.get("properties", {})
    if not isinstance(required, list) or not isinstance(properties, dict):
        return 0, 0

    for name, child_schema in properties.items():
        if not isinstance(child_schema, dict):
            continue
        child_path = _join(path, name)
        if name not in observed:
            if name in required:
                denominator += _schema_expected_value_count(child_schema)
            continue
        numerator_child, denominator_child = _schema_property_value_accuracy(
            child_schema,
            observed[name],
            child_path,
            tolerance_map,
        )
        numerator += numerator_child
        denominator += denominator_child
    return numerator, denominator


def _schema_property_value_accuracy(
    schema: dict[str, Any],
    observed: Any,
    path: str,
    tolerance_map: ToleranceMap,
) -> tuple[int, int]:
    if _is_object_schema(schema):
        if not isinstance(observed, dict):
            return 0, _schema_expected_value_count(schema)
        return _schema_value_accuracy(schema, observed, path, tolerance_map)
    if _is_array_schema(schema):
        if not isinstance(observed, list):
            return 0, 1
        return (1 if _schema_array_matches(schema, observed, path, tolerance_map) else 0), 1
    if "const" in schema or "enum" in schema:
        return (1 if _schema_item_matches(schema, observed, path, tolerance_map) else 0), 1
    return 0, 0


def _schema_item_matches(
    schema: dict[str, Any],
    observed: Any,
    path: str,
    tolerance_map: ToleranceMap,
) -> bool:
    schema_type = schema.get("type")
    if schema_type is not None and not _strict_schema_type(schema_type, observed):
        return False
    if "const" in schema:
        if not _expected_value_matches(schema["const"], observed, path, tolerance_map):
            return False
    if "enum" in schema:
        enum = schema["enum"]
        if (
            isinstance(enum, list)
            and len(enum) == 1
            and _is_number(enum[0])
            and _tolerance_for_path(path, tolerance_map) is not None
        ):
            if not _numeric_value_matches(enum[0], observed, path, tolerance_map):
                return False
        elif not _enum_matches(schema, observed):
            return False
    if isinstance(observed, dict) and (
        schema_type == "object"
        or "properties" in schema
        or "required" in schema
        or "additionalProperties" in schema
    ):
        properties = schema.get("properties", {})
        required = schema.get("required", [])
        additional = schema.get("additionalProperties", False)
        if not isinstance(properties, dict) or not isinstance(required, list):
            return False
        if not all(name in observed for name in required):
            return False
        if not additional:
            if any(name not in properties for name in observed):
                return False
        for name, property_schema in properties.items():
            if name in observed:
                if not isinstance(property_schema, dict):
                    return False
                if not _schema_item_matches(
                    property_schema,
                    observed[name],
                    _join(path, name),
                    tolerance_map,
                ):
                    return False
    if isinstance(observed, list) and _is_array_schema(schema):
        items = schema.get("items")
        min_items = schema.get("minItems")
        max_items = schema.get("maxItems")
        if isinstance(min_items, int) and len(observed) < min_items:
            return False
        if isinstance(max_items, int) and len(observed) > max_items:
            return False
        if isinstance(items, dict):
            if not all(
                _schema_item_matches(items, item, _index(path, index), tolerance_map)
                for index, item in enumerate(observed)
            ):
                return False
    return True


def _schema_array_matches(
    schema: dict[str, Any],
    observed: list[Any],
    path: str,
    tolerance_map: ToleranceMap,
) -> bool:
    for keyword in ("const", "enum"):
        if keyword in schema and (
            _schema_constraint_failure(
                schema,
                observed,
                path,
                tolerance_map,
                keyword=keyword,
            )
            is not None
        ):
            return False
    min_items = schema.get("minItems")
    max_items = schema.get("maxItems")
    if isinstance(min_items, int) and len(observed) < min_items:
        return False
    if isinstance(max_items, int) and len(observed) > max_items:
        return False
    items = schema.get("items")
    if isinstance(items, dict):
        for index, item in enumerate(observed):
            if not _schema_item_matches(items, item, _index(path, index), tolerance_map):
                return False
    return True


def _schema_constraint_failure(
    schema: dict[str, Any],
    observed: Any,
    path: str,
    tolerance_map: ToleranceMap,
    *,
    keyword: Literal["const", "enum"],
) -> (
    Literal[
        "argument_type_mismatch",
        "argument_value_mismatch",
        "numeric_tolerance_exceeded",
    ]
    | None
):
    if keyword == "const":
        expected = schema["const"]
        if _expected_value_matches(expected, observed, path, tolerance_map):
            return None
        if _json_type_name(expected) != _json_type_name(observed):
            return "argument_type_mismatch"
        if _is_number(expected) and _tolerance_for_path(path, tolerance_map) is not None:
            return "numeric_tolerance_exceeded"
        return "argument_value_mismatch"

    enum = schema.get("enum")
    if not isinstance(enum, list) or any(_strict_types_equal(observed, member) for member in enum):
        return None
    if (
        len(enum) == 1
        and _is_number(enum[0])
        and _tolerance_for_path(path, tolerance_map) is not None
    ):
        if not _is_number(observed):
            return "argument_type_mismatch"
        if _numeric_value_matches(enum[0], observed, path, tolerance_map):
            return None
        return "numeric_tolerance_exceeded"
    if _json_type_name(observed) not in {_json_type_name(member) for member in enum}:
        return "argument_type_mismatch"
    return "argument_value_mismatch"


def _schema_validate_item(
    schema: dict[str, Any],
    observed: Any,
    path: str,
    call: ToolCallEvent,
    interaction_id: str,
    findings: list[ToolArgumentFinding],
    seen: set[tuple[str, str, str]],
    tolerance_map: ToleranceMap,
) -> bool:
    schema_type = schema.get("type")
    if schema_type is not None and not _strict_schema_type(schema_type, observed):
        _finding(
            findings,
            seen,
            "argument_type_mismatch",
            call,
            interaction_id,
            path,
            f"Observed value at {path} has an unexpected JSON type.",
        )
        return False
    if _is_object_schema(schema) and not isinstance(observed, dict):
        _finding(
            findings,
            seen,
            "argument_type_mismatch",
            call,
            interaction_id,
            path,
            f"Expected an object at {path}.",
        )
        return False
    if _is_array_schema(schema) and not isinstance(observed, list):
        _finding(
            findings,
            seen,
            "argument_type_mismatch",
            call,
            interaction_id,
            path,
            f"Expected an array at {path}.",
        )
        return False

    for keyword in ("const", "enum"):
        if keyword not in schema:
            continue
        failure = _schema_constraint_failure(
            schema,
            observed,
            path,
            tolerance_map,
            keyword=keyword,
        )
        if failure is None:
            continue
        if failure == "argument_type_mismatch":
            explanation = f"Observed value at {path} has an incompatible JSON type."
        elif failure == "numeric_tolerance_exceeded":
            explanation = f"Numeric value at {path} exceeds its configured tolerance."
        elif keyword == "const":
            explanation = f"Expected {schema['const']!r} at {path}, observed {observed!r}."
        else:
            explanation = f"Observed value {observed!r} at {path} is not in the allowed enum."
        _finding(
            findings,
            seen,
            failure,
            call,
            interaction_id,
            path,
            explanation,
        )
        return False

    if isinstance(observed, dict) and _is_object_schema(schema):
        properties = schema.get("properties", {})
        required = schema.get("required", [])
        additional = schema.get("additionalProperties", False)
        if not isinstance(properties, dict) or not isinstance(required, list):
            return False
        if not additional:
            extras = sorted(set(observed) - set(properties))
            if extras:
                extra_path = _join(path, extras[0])
                _finding(
                    findings,
                    seen,
                    "unexpected_argument",
                    call,
                    interaction_id,
                    extra_path,
                    f"Unexpected argument at {extra_path}.",
                )
                return False
        for name in required:
            if name not in observed:
                child_path = _join(path, name)
                _finding(
                    findings,
                    seen,
                    "missing_required_argument",
                    call,
                    interaction_id,
                    child_path,
                    f"Missing required argument at {child_path}.",
                )
                return False
        for name, property_schema in properties.items():
            if name not in observed or not isinstance(property_schema, dict):
                continue
            if not _schema_validate_item(
                property_schema,
                observed[name],
                _join(path, name),
                call,
                interaction_id,
                findings,
                seen,
                tolerance_map,
            ):
                return False

    if isinstance(observed, list) and _is_array_schema(schema):
        return _schema_validate_array(
            schema,
            observed,
            path,
            call,
            interaction_id,
            findings,
            seen,
            tolerance_map,
        )
    return True


def _schema_validate_array(
    schema: dict[str, Any],
    observed: list[Any],
    path: str,
    call: ToolCallEvent,
    interaction_id: str,
    findings: list[ToolArgumentFinding],
    seen: set[tuple[str, str, str]],
    tolerance_map: ToleranceMap,
) -> bool:
    min_items = schema.get("minItems")
    max_items = schema.get("maxItems")
    if isinstance(min_items, int) and len(observed) < min_items:
        _finding(
            findings,
            seen,
            "argument_structure_mismatch",
            call,
            interaction_id,
            path,
            f"Array at {path} has fewer than {min_items} items.",
        )
        return False
    if isinstance(max_items, int) and len(observed) > max_items:
        _finding(
            findings,
            seen,
            "argument_structure_mismatch",
            call,
            interaction_id,
            path,
            f"Array at {path} has more than {max_items} items.",
        )
        return False
    items = schema.get("items")
    if isinstance(items, dict):
        for index, item in enumerate(observed):
            if not _schema_validate_item(
                items,
                item,
                _index(path, index),
                call,
                interaction_id,
                findings,
                seen,
                tolerance_map,
            ):
                return False
    return True


def _schema_validate_object(
    schema: dict[str, Any],
    observed: dict[str, Any],
    path: str,
    call: ToolCallEvent,
    interaction_id: str,
    findings: list[ToolArgumentFinding],
    seen: set[tuple[str, str, str]],
    tolerance_map: ToleranceMap,
) -> bool:
    valid = True
    properties = schema.get("properties", {})
    required = schema.get("required", [])
    additional = schema.get("additionalProperties", False)
    if not isinstance(properties, dict) or not isinstance(required, list):
        return False

    for name in required:
        if name not in observed:
            child_schema = properties.get(name)
            child_path = _join(path, name)
            if isinstance(child_schema, dict) and child_schema.get("type") == "object":
                _finding(
                    findings,
                    seen,
                    "missing_required_argument",
                    call,
                    interaction_id,
                    child_path,
                    f"Missing required argument at {child_path}.",
                )
            else:
                _finding(
                    findings,
                    seen,
                    "missing_required_argument",
                    call,
                    interaction_id,
                    child_path,
                    f"Missing required argument at {child_path}.",
                )
            valid = False

    if not additional:
        for name in sorted(set(observed) - set(properties)):
            key_path = _join(path, name)
            _finding(
                findings,
                seen,
                "unexpected_argument",
                call,
                interaction_id,
                key_path,
                f"Unexpected argument at {key_path}.",
            )
            valid = False

    for name, property_schema in properties.items():
        if name not in observed or not isinstance(property_schema, dict):
            continue
        child_path = _join(path, name)
        observed_child = observed[name]
        if _is_object_schema(property_schema):
            if not isinstance(observed_child, dict):
                _finding(
                    findings,
                    seen,
                    "argument_type_mismatch",
                    call,
                    interaction_id,
                    child_path,
                    f"Expected an object at {child_path}.",
                )
                valid = False
            elif not _schema_validate_object(
                property_schema,
                observed_child,
                child_path,
                call,
                interaction_id,
                findings,
                seen,
                tolerance_map,
            ):
                valid = False
        elif _is_array_schema(property_schema):
            if not isinstance(observed_child, list):
                _finding(
                    findings,
                    seen,
                    "argument_type_mismatch",
                    call,
                    interaction_id,
                    child_path,
                    f"Expected an array at {child_path}.",
                )
                valid = False
            elif not _schema_validate_item(
                property_schema,
                observed_child,
                child_path,
                call,
                interaction_id,
                findings,
                seen,
                tolerance_map,
            ):
                valid = False
        else:
            if not _schema_validate_item(
                property_schema,
                observed_child,
                child_path,
                call,
                interaction_id,
                findings,
                seen,
                tolerance_map,
            ):
                valid = False
    return valid


def _evaluate_call_exact(
    interaction: ExpectedToolInteraction,
    call: ToolCallEvent,
    arguments: dict[str, Any],
    findings: list[ToolArgumentFinding],
    seen: set[tuple[str, str, str]],
    tolerance_map: Mapping[str, int | float],
) -> tuple[int, int, int, int, int, int]:
    expected = interaction.arguments_exact
    if not isinstance(expected, dict):
        return 0, 0, 0, 0, 0, 0

    required_before = len(findings)
    required_entries = _required_exact_root(expected, arguments)
    required_num = sum(1 for _, supplied in required_entries if supplied)
    required_den = len(required_entries)
    valid_entries = _exact_compare(
        expected,
        arguments,
        "/",
        call,
        interaction.id,
        findings,
        seen,
        tolerance_map,
    )
    value_num, value_den = _exact_value_accuracy(
        expected,
        arguments,
        "/",
        tolerance_map,
    )
    validity_valid = valid_entries and len(findings) == required_before
    validity_num = 1 if validity_valid else 0
    validity_den = 1
    return required_num, required_den, value_num, value_den, validity_num, validity_den


def _evaluate_call_schema(
    interaction: ExpectedToolInteraction,
    call: ToolCallEvent,
    arguments: dict[str, Any],
    findings: list[ToolArgumentFinding],
    seen: set[tuple[str, str, str]],
    tolerance_map: Mapping[str, int | float],
) -> tuple[int, int, int, int, int, int]:
    schema = interaction.arguments_schema
    if not isinstance(schema, dict):
        return 0, 0, 0, 0, 0, 0
    schema_tolerances = _schema_tolerance_map(schema, tolerance_map)
    required_entries = _required_schema(schema, arguments, "/")
    required_num = sum(1 for _, supplied in required_entries if supplied)
    required_den = len(required_entries)
    findings_before = len(findings)
    valid = _schema_validate_object(
        schema,
        arguments,
        "/",
        call,
        interaction.id,
        findings,
        seen,
        schema_tolerances,
    )
    value_num, value_den = _schema_value_accuracy(
        schema,
        arguments,
        "/",
        schema_tolerances,
    )
    validity_valid = valid and len(findings) == findings_before
    validity_num = 1 if validity_valid else 0
    return required_num, required_den, value_num, value_den, validity_num, 1


def evaluate_tool_arguments(
    trace: Trace,
    scenario: BenchmarkScenario,
) -> ToolArgumentResult:
    """Evaluate deterministic tool-argument correctness."""
    if not isinstance(trace, Trace):
        raise TypeError("trace must be an EvalForge Trace")
    if not isinstance(scenario, BenchmarkScenario):
        raise TypeError("scenario must be an EvalForge BenchmarkScenario")

    try:
        trace = Trace.model_validate(trace.model_dump(mode="json"))
    except ValidationError:
        raise

    try:
        validate_trace_against_scenario(trace, scenario)
    except RepeatedInteractionOperationError:
        pass
    except InteractionToolMismatchError:
        mismatched_findings: list[ToolArgumentFinding] = []
        for event in trace.events:
            if not isinstance(event, ToolCallEvent):
                continue
            interaction_id = event.data.scenario_interaction_id
            if interaction_id is not None:
                mismatched_findings.append(
                    ToolArgumentFinding(
                        code="ambiguous_interaction_match",
                        severity="error",
                        interaction_id=interaction_id,
                        call_id=event.data.call_id,
                        operation_id=event.data.operation_id,
                        attempt=event.data.attempt,
                        argument_path="/",
                        explanation=(
                            "The trusted interaction ID is associated with a tool "
                            "that does not match the scenario's expected tool."
                        ),
                    )
                )
        mismatch_reason = "A tool call's trusted interaction metadata conflicts with the scenario."
        return ToolArgumentResult(
            evaluator_name=EVALUATOR_NAME,
            evaluator_version=EVALUATOR_VERSION,
            status="not_evaluated",
            required_argument_coverage=_metric(0, 0),
            argument_value_accuracy=_metric(0, 0),
            argument_validity=_metric(0, 0),
            findings=mismatched_findings,
            not_evaluated_reasons=[mismatch_reason],
        )

    interactions = {
        interaction.id: interaction for interaction in scenario.expected_tool_interactions
    }
    tool_calls = [event for event in trace.events if isinstance(event, ToolCallEvent)]
    matched_calls = [
        event
        for event in tool_calls
        if event.data.scenario_interaction_id in interactions
        and interactions[event.data.scenario_interaction_id].tool_name == event.data.tool_name
    ]
    untagged_calls = [event for event in tool_calls if event.data.scenario_interaction_id is None]

    findings: list[ToolArgumentFinding] = []
    seen: set[tuple[str, str, str]] = set()
    required_num = 0
    required_den = 0
    value_num = 0
    value_den = 0
    validity_num = 0
    validity_den = 0

    for call in matched_calls:
        interaction_id = call.data.scenario_interaction_id
        if interaction_id is None:
            continue
        interaction = interactions[interaction_id]
        tolerance_map = {
            numeric_tolerance.path: numeric_tolerance.tolerance
            for numeric_tolerance in interaction.numeric_tolerances
        }
        if interaction.arguments_exact is not None:
            (
                call_required_num,
                call_required_den,
                call_value_num,
                call_value_den,
                call_validity_num,
                call_validity_den,
            ) = _evaluate_call_exact(
                interaction,
                call,
                call.data.arguments,
                findings,
                seen,
                tolerance_map,
            )
        else:
            (
                call_required_num,
                call_required_den,
                call_value_num,
                call_value_den,
                call_validity_num,
                call_validity_den,
            ) = _evaluate_call_schema(
                interaction,
                call,
                call.data.arguments,
                findings,
                seen,
                tolerance_map,
            )
        required_num += call_required_num
        required_den += call_required_den
        value_num += call_value_num
        value_den += call_value_den
        validity_num += call_validity_num
        validity_den += call_validity_den

    not_evaluated_reasons: list[str] = []
    if untagged_calls:
        not_evaluated_reasons.append(
            "One or more tool calls lacked a trusted scenario_interaction_id."
        )

    if not matched_calls:
        status: Literal["completed", "partially_evaluated", "not_evaluated"] = "not_evaluated"
        if tool_calls:
            not_evaluated_reasons.append(
                "No tool-call arguments could be matched to a scenario interaction."
            )
        else:
            not_evaluated_reasons.append("No tool calls were present.")
    elif trace.capture_status == "partial" or untagged_calls:
        status = "partially_evaluated"
    else:
        status = "completed"

    findings = sorted(
        findings,
        key=lambda finding: (
            finding.interaction_id or "",
            finding.call_id or "",
            finding.operation_id or "",
            finding.attempt or 0,
            finding.argument_path,
            finding.code,
        ),
    )

    return ToolArgumentResult(
        evaluator_name=EVALUATOR_NAME,
        evaluator_version=EVALUATOR_VERSION,
        status=status,
        required_argument_coverage=_metric(required_num, required_den),
        argument_value_accuracy=_metric(value_num, value_den),
        argument_validity=_metric(validity_num, validity_den),
        findings=findings,
        not_evaluated_reasons=sorted(set(not_evaluated_reasons)),
    )
