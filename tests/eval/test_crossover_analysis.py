"""Tests for eval/crossover_analysis.py — pure-Python CSV→MD report.

These tests pin the contract that the writeup's "Batch-Size Crossover"
section depends on: feed in an acceptance grid, get back a markdown
report whose numbers are traceable to the CSV. CPU-only, no GPU.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eval.acceptance import collect_rows_from_serve, write_acceptance_grid
from eval.crossover_analysis import analyze_crossover


def _pair(batch: int, spec: float, *, repeat: str = "1") -> list[dict]:
    common = {
        "domain": "finance",
        "temperature": 0.7,
        "batch_size": batch,
        "measurement_status": "measured",
        "is_demo": False,
        "workload_id": "cpu-fixture",
        "target_revision": "target",
        "runtime_revision": "runtime-rev",
        "hardware_id": "device-setup",
        "sampling_config": '{"top_p":1}',
        "repeat_id": repeat,
    }
    return [
        {**common, "itl_ms": 10, "mode": "baseline", "source": f"baseline-{batch}-{repeat}"},
        {
            **common,
            "itl_ms": spec,
            "mode": "speculative",
            "draft_revision": "draft",
            "source": f"speculative-{batch}-{repeat}",
        },
    ]


def test_reports_crossing_across_paired_batches_and_tie(tmp_path: Path) -> None:
    csv_path = tmp_path / "grid.csv"
    rows = _pair(1, 8) + _pair(1, 6, repeat="2") + _pair(2, 10) + _pair(4, 12)
    write_acceptance_grid(rows, csv_path)
    out = tmp_path / "report.md"
    result = analyze_crossover(csv_path, out)
    assert list(result["crossovers"].values()) == [[(1, 4)]]
    assert "| 1 | 2 | -3.000 |" in out.read_text()


def test_always_slower_and_unmatched_rows_do_not_create_crossing(tmp_path: Path) -> None:
    csv_path = tmp_path / "grid.csv"
    rows = _pair(1, 12) + _pair(2, 13) + _pair(4, 2)[1:]
    write_acceptance_grid(rows, csv_path)
    out = tmp_path / "report.md"
    result = analyze_crossover(csv_path, out)
    assert list(result["crossovers"].values()) == [[]]
    assert result["excluded"] == {"unmatched": 1}
    assert "No observed crossing" in out.read_text()


def test_rejects_duplicate_observation(tmp_path: Path) -> None:
    csv_path = tmp_path / "grid.csv"
    write_acceptance_grid(_pair(1, 8) + _pair(1, 5), csv_path)
    with pytest.raises(ValueError, match="duplicate observation"):
        analyze_crossover(csv_path, tmp_path / "report.md")


def test_legacy_numeric_rows_have_no_match_provenance(tmp_path: Path) -> None:
    csv_path = tmp_path / "grid.csv"
    csv_path.write_text("domain,temperature,batch_size,itl_ms\nfinance,0.7,4,35.2\n")
    result = analyze_crossover(csv_path, tmp_path / "report.md")
    assert result == {"crossovers": {}, "excluded": {"unavailable_or_unidentified": 1}}


def test_cli_main_success(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """CLI: --grid valid.csv → exit 0 + markdown written + stdout message."""
    csv_path = tmp_path / "grid.csv"
    write_acceptance_grid(
        [
            {
                "domain": "general",
                "temperature": 0.0,
                "batch_size": 4,
                "mean_acceptance": 0.71,
                "eal": 3.45,
                "itl_ms": 28.1,
            },
        ],
        csv_path,
    )
    out = tmp_path / "report.md"
    # main() reads sys.argv — invoke via subprocess for full CLI path coverage.
    import subprocess
    import sys

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "eval.crossover_analysis",
            "--grid",
            str(csv_path),
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert out.exists()
    assert "[crossover] report written to" in proc.stdout


def test_cli_main_error_exit_code(tmp_path: Path) -> None:
    """CLI: --grid <missing> → exit 1 + stderr message."""
    import subprocess
    import sys

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "eval.crossover_analysis",
            "--grid",
            str(tmp_path / "nope.csv"),
            "--out",
            str(tmp_path / "out.md"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "error" in proc.stderr


@pytest.mark.parametrize(
    ("field", "mismatch"),
    [
        ("runtime_revision", "runtime-other"),
        ("hardware_id", "device-other"),
        ("sampling_config", '{"top_p":0.7}'),
    ],
)
def test_mismatched_runtime_hardware_or_sampling_is_unpaired(
    tmp_path: Path, field: str, mismatch: str
) -> None:
    rows = _pair(1, 8) + _pair(2, 12)
    rows[1][field] = mismatch
    grid = tmp_path / "grid.csv"
    write_acceptance_grid(rows, grid)
    result = analyze_crossover(grid, tmp_path / "report.md")
    assert list(result["crossovers"].values()) == [[], []]
    assert result["excluded"] == {"unmatched": 2}


def test_unknown_demo_marker_stays_ineligible_after_collection(tmp_path: Path) -> None:
    serve = tmp_path / "serve"
    serve.mkdir()
    for row in _pair(1, 8):
        name = row.pop("source")
        row.pop("is_demo")
        row["sampling_config"] = json.loads(row["sampling_config"])
        (serve / f"{name}.json").write_text(json.dumps(row))
    rows = collect_rows_from_serve(tmp_path)
    assert [row["is_demo"] for row in rows] == [None, None]
    grid = tmp_path / "grid.csv"
    write_acceptance_grid(rows, grid)
    assert analyze_crossover(grid, tmp_path / "report.md") == {
        "crossovers": {},
        "excluded": {"unavailable_or_unidentified": 2},
    }
