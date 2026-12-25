"""Cross-record validation and non-fatal trace warnings."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime

from evalforge.schemas import (
    BenchmarkScenario,
    ToolCallEvent,
    Trace,
)

_SENSITIVE_KEY_PARTS = {
    "access_token",
    "api_key",
    "auth_token",
    "authorization",
    "client_secret",
    "credential",
    "credentials",
    "password",
    "passwd",
    "private_key",
    "refresh_token",
    "secret",
    "secret_key",
    "token",
}
_BEARER_VALUE = re.compile(r"\bbearer\s+\S{8,}", re.IGNORECASE)


@dataclass(frozen=True)
class TraceWarning:
    code: str
    message: str
    event_id: str | None = None


class UnknownScenarioInteractionError(ValueError):
    """A trusted interaction ID is absent from the benchmark scenario."""


class InteractionToolMismatchError(ValueError):
    """A trusted interaction ID conflicts with the observed tool name."""


class RepeatedInteractionOperationError(ValueError):
    """One interaction was mapped to more than one logical operation."""


def validate_trace_against_scenario(
    trace: Trace,
    scenario: BenchmarkScenario,
) -> None:
    """Validate the scenario reference, task snapshot, and trusted call annotations."""
    if trace.scenario_id != scenario.scenario_id:
        raise ValueError(
            f"trace scenario_id {trace.scenario_id!r} does not match "
            f"scenario {scenario.scenario_id!r}"
        )
    if trace.task.prompt != scenario.task.prompt:
        raise ValueError("trace task prompt does not match its benchmark scenario")
    if trace.task.instructions != scenario.task.instructions:
        raise ValueError("trace task instructions do not match its benchmark scenario")

    interactions = {
        interaction.id: interaction for interaction in scenario.expected_tool_interactions
    }
    interaction_operations: dict[str, str] = {}
    operation_interactions: dict[str, str] = {}
    repeated_interactions: set[str] = set()

    for event in trace.events:
        if not isinstance(event, ToolCallEvent):
            continue
        interaction_id = event.data.scenario_interaction_id
        if interaction_id is None:
            continue
        interaction = interactions.get(interaction_id)
        if interaction is None:
            raise UnknownScenarioInteractionError(
                f"tool call references unknown scenario interaction: {interaction_id}"
            )
        if event.data.tool_name != interaction.tool_name:
            raise InteractionToolMismatchError(
                "trusted scenario_interaction_id does not match the called tool"
            )
        prior_operation = interaction_operations.setdefault(
            interaction_id,
            event.data.operation_id,
        )
        if prior_operation != event.data.operation_id:
            repeated_interactions.add(interaction_id)
        prior_interaction = operation_interactions.setdefault(
            event.data.operation_id,
            interaction_id,
        )
        if prior_interaction != interaction_id:
            raise ValueError("one logical operation cannot map to multiple scenario interactions")

    if repeated_interactions:
        raise RepeatedInteractionOperationError(
            "one scenario interaction cannot map to multiple logical operations"
        )


def collect_trace_warnings(
    trace: Trace,
    scenario: BenchmarkScenario | None = None,
) -> list[TraceWarning]:
    """Return non-fatal capture limitations; structural errors are raised by Trace."""
    warnings: list[TraceWarning] = []
    if trace.capture_status == "partial":
        warnings.append(
            TraceWarning(
                code="partial_capture",
                message="Trace capture is partial; absence of events is not evidence of absence.",
            )
        )

    result_call_ids = {event.data.call_id for event in trace.events if event.type == "tool_result"}
    for event in trace.events:
        if isinstance(event, ToolCallEvent) and event.data.call_id not in result_call_ids:
            warnings.append(
                TraceWarning(
                    code="missing_tool_result",
                    message=(
                        f"Call {event.data.call_id!r} has no captured result; "
                        "result-dependent checks cannot pass."
                    ),
                    event_id=event.event_id,
                )
            )

    has_state_checks = scenario is not None and bool(scenario.expected_outcome.state_checks)
    if has_state_checks and trace.state_instrumentation == "unavailable":
        warnings.append(
            TraceWarning(
                code="state_instrumentation_unavailable",
                message="Scenario state checks cannot be evaluated from this trace.",
            )
        )

    if _contains_possible_secret(trace.model_dump(mode="python")):
        warnings.append(
            TraceWarning(
                code="possible_sensitive_value",
                message=(
                    "A field name or value resembles sensitive data; redact it before "
                    "sharing the trace."
                ),
            )
        )

    timestamps = [
        datetime.fromisoformat(event.timestamp.replace("Z", "+00:00"))
        for event in trace.events
        if event.timestamp is not None
    ]
    if any(
        current < previous for previous, current in zip(timestamps, timestamps[1:], strict=False)
    ):
        warnings.append(
            TraceWarning(
                code="non_monotonic_timestamps",
                message="Timestamps move backwards; event sequence remains authoritative.",
            )
        )

    return warnings


def _contains_possible_secret(value: object) -> bool:
    pending = [value]
    while pending:
        current = pending.pop()
        if isinstance(current, Mapping):
            for key, child in current.items():
                normalized_key = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(key)).lower()
                if normalized_key in _SENSITIVE_KEY_PARTS:
                    return True
                pending.append(child)
        elif isinstance(current, (list, tuple)):
            pending.extend(current)
        elif isinstance(current, str) and _BEARER_VALUE.search(current):
            return True
    return False
