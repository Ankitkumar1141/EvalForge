"""Tests for non-fatal trace warning conditions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from evalforge import load_benchmark
from evalforge.schemas import Trace
from evalforge.validation import collect_trace_warnings

ROOT = Path(__file__).resolve().parents[1]
TRACE_PATH = ROOT / "tests" / "fixtures" / "weather_trace.json"
STATE_SCENARIO_PATH = ROOT / "benchmarks" / "state_consistency" / "profile-update-001.json"


def _load_trace_data() -> dict[str, Any]:
    return json.loads(TRACE_PATH.read_text(encoding="utf-8"))


def _resequence(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    for index, event in enumerate(events, start=1):
        event["sequence"] = index
    return events


def test_missing_tool_result_warning_reports_event_id() -> None:
    data = _load_trace_data()
    data["capture_status"] = "partial"
    tool_call_event = next(event for event in data["events"] if event["type"] == "tool_call")
    call_id = tool_call_event["data"]["call_id"]
    data["events"] = _resequence(
        [
            event
            for event in data["events"]
            if event["type"] != "state_update"
            and not (event["type"] == "tool_result" and event["data"]["call_id"] == call_id)
        ]
    )
    trace = Trace.model_validate(data)

    warnings = collect_trace_warnings(trace)
    missing = [w for w in warnings if w.code == "missing_tool_result"]

    assert len(missing) == 1
    assert missing[0].event_id == tool_call_event["event_id"]


def test_state_instrumentation_unavailable_warning_with_state_checks() -> None:
    scenario = load_benchmark(STATE_SCENARIO_PATH)
    assert scenario.expected_outcome.state_checks

    data = _load_trace_data()
    data["scenario_id"] = scenario.scenario_id
    data["task"] = scenario.task.model_dump(mode="python")
    data["state_instrumentation"] = "unavailable"
    data["events"] = _resequence(
        [event for event in data["events"] if event["type"] != "state_update"]
    )
    trace = Trace.model_validate(data)

    warnings = collect_trace_warnings(trace, scenario=scenario)

    assert any(w.code == "state_instrumentation_unavailable" for w in warnings)


def test_possible_sensitive_value_warning_for_api_key_field() -> None:
    data = _load_trace_data()
    tool_call_event = next(event for event in data["events"] if event["type"] == "tool_call")
    tool_call_event["data"]["arguments"]["api_key"] = "sk-test-12345678"
    trace = Trace.model_validate(data)

    warnings = collect_trace_warnings(trace)

    assert any(w.code == "possible_sensitive_value" for w in warnings)


def test_non_monotonic_timestamps_warning() -> None:
    data = _load_trace_data()
    data["events"][0]["timestamp"] = "2026-01-01T10:00:05Z"
    data["events"][1]["timestamp"] = "2026-01-01T10:00:01Z"
    trace = Trace.model_validate(data)

    warnings = collect_trace_warnings(trace)

    assert any(w.code == "non_monotonic_timestamps" for w in warnings)
