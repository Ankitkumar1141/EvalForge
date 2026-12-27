import json
from collections.abc import Callable
from pathlib import Path

import pytest

from evalforge import (
    iter_traces_jsonl,
    load_benchmark,
    load_trace,
)
from evalforge.schemas import MAX_SCENARIO_BYTES, MAX_TRACE_BYTES

ROOT = Path(__file__).resolve().parents[1]
SCENARIO_PATH = ROOT / "benchmarks" / "task_completion" / "weather-chennai-convert-001.json"
TRACE_PATH = ROOT / "tests" / "fixtures" / "weather_trace.json"


def test_load_trace_with_scenario(tmp_path: Path) -> None:
    scenario = load_benchmark(SCENARIO_PATH)
    trace = load_trace(TRACE_PATH, scenario=scenario)

    assert trace.trace_id == "trace-weather-chennai-0001"


def test_jsonl_loader_yields_traces_and_skips_blank_lines(tmp_path: Path) -> None:
    trace_json = json.dumps(
        json.loads(TRACE_PATH.read_text(encoding="utf-8")),
        separators=(",", ":"),
    )
    jsonl_path = tmp_path / "traces.jsonl"
    jsonl_path.write_text(f"\n{trace_json}\n\n{trace_json}\n", encoding="utf-8")

    traces = list(iter_traces_jsonl(jsonl_path))

    assert [trace.trace_id for trace in traces] == [
        "trace-weather-chennai-0001",
        "trace-weather-chennai-0001",
    ]


def test_jsonl_loader_validates_against_scenario_mapping(tmp_path: Path) -> None:
    scenario = load_benchmark(SCENARIO_PATH)
    trace_json = json.dumps(
        json.loads(TRACE_PATH.read_text(encoding="utf-8")),
        separators=(",", ":"),
    )
    jsonl_path = tmp_path / "traces.jsonl"
    jsonl_path.write_text(trace_json, encoding="utf-8")

    traces = list(
        iter_traces_jsonl(
            jsonl_path,
            scenarios={scenario.scenario_id: scenario},
        )
    )

    assert len(traces) == 1


def test_jsonl_loader_reports_line_number(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "traces.jsonl"
    jsonl_path.write_text('{"schema_version":"1.0"}\n', encoding="utf-8")

    with pytest.raises(ValueError, match=r":1:"):
        list(iter_traces_jsonl(jsonl_path))


def test_jsonl_loader_rejects_unknown_scenario_mapping(tmp_path: Path) -> None:
    trace_json = json.loads(TRACE_PATH.read_text(encoding="utf-8"))
    jsonl_path = tmp_path / "traces.jsonl"
    jsonl_path.write_text(json.dumps(trace_json), encoding="utf-8")

    with pytest.raises(ValueError, match="no scenario supplied"):
        list(iter_traces_jsonl(jsonl_path, scenarios={}))


@pytest.mark.parametrize(
    ("loader", "source", "limit"),
    [
        (load_benchmark, SCENARIO_PATH, MAX_SCENARIO_BYTES),
        (load_trace, TRACE_PATH, MAX_TRACE_BYTES),
    ],
)
def test_json_loader_rejects_oversized_file(
    tmp_path: Path, loader: Callable[[Path], object], source: Path, limit: int
) -> None:
    path = tmp_path / source.name
    path.write_bytes(source.read_bytes().ljust(limit + 1))

    with pytest.raises(ValueError) as exc:
        loader(path)

    assert str(exc.value) == f"{path} exceeds the {limit}-byte file limit"


def test_jsonl_loader_reports_oversized_line(tmp_path: Path) -> None:
    path = tmp_path / "traces.jsonl"
    line = json.dumps(json.loads(TRACE_PATH.read_bytes())).encode()
    path.write_bytes(line + b"\n" + line.ljust(MAX_TRACE_BYTES + 1))

    with pytest.raises(ValueError) as exc:
        list(iter_traces_jsonl(path))

    assert str(exc.value) == f"{path}:2 exceeds the {MAX_TRACE_BYTES}-byte trace limit"


def test_json_loader_rejects_duplicate_object_keys(tmp_path: Path) -> None:
    duplicate_key_path = tmp_path / "duplicate.json"
    duplicate_key_path.write_text(
        '{"schema_version":"1.0","schema_version":"1.0"}',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="duplicate key"):
        load_benchmark(duplicate_key_path)


def test_jsonl_loader_rejects_duplicate_keys_and_reports_line(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "duplicate.jsonl"
    jsonl_path.write_text(
        '{"schema_version":"1.0","trace_id":"a","trace_id":"b"}\n'
        '{"schema_version":"1.0","task":{"prompt":"T","instructions":[],"prompt":"Again"}}\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=r":1:.*duplicate key"):
        list(iter_traces_jsonl(jsonl_path))

    jsonl_path.write_text(
        '{"schema_version":"1.0","trace_id":"a","scenario_id":"s",'
        '"task":{"prompt":"T","instructions":[],"prompt":"Again"}}\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=r":1:.*duplicate key"):
        list(iter_traces_jsonl(jsonl_path))
