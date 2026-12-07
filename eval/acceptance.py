"""Acceptance-length sweep — combined dataset, GPU-rendered; analytics here."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from math import isfinite
from pathlib import Path


def expected_acceptance_length(mean_acceptance: float, horizon: int) -> float:
    """Geometric mean acceptance length given per-token acceptance probability."""
    if 0.0 <= mean_acceptance < 1.0:
        # E[c] = 1 / (1 - p)
        return 1.0 / (1.0 - mean_acceptance)
    return float(horizon) if mean_acceptance >= 1.0 else 1.0


def crossover_batch_size(
    base_itl_ms: float, spec_itl_ms: float, decode_saturation_itl_ms: float
) -> float:
    """Estimate batch size where speculative ITL meets baseline (crossover).

    Linear model:
        spec_itl(B) = base_itl * (1 - alpha) + decode_saturation * alpha
        where alpha = min(1, B / B0).
    """
    if base_itl_ms <= 0 or spec_itl_ms <= 0:
        return 0.0
    if spec_itl_ms >= base_itl_ms:
        return float("inf")
    benefit = base_itl_ms - spec_itl_ms
    saturation = base_itl_ms - decode_saturation_itl_ms
    if saturation <= 0:
        return 1.0
    return benefit / max(1e-6, saturation)


GRID_FIELDS = (
    "domain",
    "temperature",
    "batch_size",
    "mean_acceptance",
    "eal",
    "itl_ms",
    "measurement_status",
    "acceptance_status",
    "source",
    "mode",
    "workload_id",
    "target_revision",
    "draft_revision",
    "repeat_id",
    "is_demo",
    "runtime_revision",
    "hardware_id",
    "sampling_config",
)


def write_acceptance_grid(rows: list[dict], out_path: Path) -> None:
    """Write source-tagged observations; missing numeric values become blank cells."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=GRID_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_grid(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def json_dump(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)


# ---- Walk bench outputs into grid rows -------------------------------------


def finite_float(value: object) -> float | None:
    if not isinstance(value, (int, float, str)) or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (ValueError, OverflowError):
        return None
    return number if isfinite(number) else None


def _guess_domain(parts: tuple[str, ...]) -> str | None:
    for p in parts:
        if p in {"general", "finance", "code", "math"}:
            return p
    return None


def _guess_temperature(parts: tuple[str, ...]) -> float | None:
    for p in parts:
        if p.startswith("t") and len(p) > 1:
            try:
                return float(p[1:])
            except ValueError:
                continue
    return None


def _guess_batch(parts: tuple[str, ...]) -> int | None:
    for p in parts:
        if p.startswith("b") and len(p) > 1:
            try:
                return int(p[1:])
            except ValueError:
                continue
    return None


def collect_rows_from_serve(results_root: Path) -> list[dict]:
    """Collect serving summaries without substituting missing measurements.

    A workload ID identifies the prompt set. Crossover analysis requires
    matching runtime, hardware and sampling metadata across modes.
    """
    rows: list[dict] = []
    serve_root = results_root / "serve"
    for path in sorted(serve_root.rglob("*.json")):
        source = path.relative_to(results_root).as_posix()
        parts = path.relative_to(serve_root).parts
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            data = None
        if not isinstance(data, dict):
            rows.append({"source": source, "measurement_status": "invalid_source"})
            continue

        temperature = finite_float(data.get("temperature", _guess_temperature(parts)))
        batch = finite_float(data.get("batch_size", _guess_batch(parts)))
        batch_size = int(batch) if batch is not None and batch > 0 and batch.is_integer() else None
        acceptance = finite_float(data.get("mean_acceptance"))
        itl = finite_float(data.get("itl_ms"))
        demo_marker = data.get("is_demo")
        is_demo = demo_marker if isinstance(demo_marker, bool) else None
        sampling = data.get("sampling_config")
        try:
            sampling_config = (
                json.dumps(sampling, sort_keys=True, separators=(",", ":"), allow_nan=False)
                if isinstance(sampling, dict) and sampling
                else None
            )
        except ValueError:
            sampling_config = None
        status = data.get("measurement_status", "measured")
        if is_demo or data.get("error") or status != "measured":
            itl_status = "demo" if is_demo else "unavailable"
            itl = acceptance = None
        elif "itl_ms" not in data or data["itl_ms"] is None:
            itl_status = "missing"
        elif itl is None or itl <= 0:
            itl_status = "invalid"
            itl = None
        else:
            itl_status = "measured"

        if is_demo or data.get("error") or status != "measured":
            acceptance_status = "unavailable"
        elif "mean_acceptance" not in data or data["mean_acceptance"] is None:
            acceptance_status = "missing"
        elif acceptance is None or not 0 <= acceptance <= 1:
            acceptance_status = "invalid"
            acceptance = None
        else:
            acceptance_status = "measured"

        rows.append(
            {
                "domain": data.get("domain", _guess_domain(parts)),
                "temperature": temperature,
                "batch_size": batch_size,
                "mean_acceptance": acceptance,
                "eal": expected_acceptance_length(acceptance, horizon=4)
                if acceptance is not None
                else None,
                "itl_ms": itl,
                "measurement_status": itl_status,
                "acceptance_status": acceptance_status,
                "source": source,
                "is_demo": is_demo,
                "sampling_config": sampling_config,
                **{
                    key: data.get(key)
                    for key in (
                        "mode",
                        "workload_id",
                        "target_revision",
                        "draft_revision",
                        "repeat_id",
                        "runtime_revision",
                        "hardware_id",
                    )
                },
            }
        )
    return rows


# ---- CLI -----------------------------------------------------------------


def main(results_root: Path, out: Path) -> int:
    """Build acceptance_grid.csv from serve JSONs.

    Always writes `out` (header only if no rows) so downstream stages
    never crash on a missing file. Exits 0 either way; warning goes to
    stderr if no bench outputs were found.
    """
    rows = collect_rows_from_serve(results_root)
    write_acceptance_grid(rows, out)
    if not rows:
        print(
            f"[eval.acceptance] no serve JSONs under {results_root / 'serve'}; "
            f"wrote empty grid to {out}",
            file=sys.stderr,
        )
    else:
        print(f"[eval.acceptance] wrote {len(rows)} rows to {out}")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Build acceptance_grid.csv from serve JSON outputs."
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        required=True,
        help="results/ directory to scan for serve JSONs",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="acceptance_grid.csv output path",
    )
    args = parser.parse_args()
    sys.exit(main(args.results_root, args.out))
