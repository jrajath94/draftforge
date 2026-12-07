"""Report observed ITL crossovers on paired baseline and speculative runs."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from eval.acceptance import finite_float, load_grid


def analyze_crossover(grid_path: Path, out_path: Path) -> dict[str, object]:
    """Compare measured modes by workload, target, batch and repeat.

    Each workload and target uses one speculative draft revision. A
    crossover denotes a move from strictly faster speculation to strictly
    slower speculation across observed batches. Ties bound neither side.
    """
    if not grid_path.exists():
        raise ValueError(f"acceptance grid empty or not found: {grid_path}")
    rows = load_grid(grid_path)
    groups: dict[tuple[str, ...], dict[tuple[int, str, str], tuple[float, str | None]]] = (
        defaultdict(dict)
    )
    excluded: Counter[str] = Counter()
    for row in rows:
        mode = row.get("mode")
        temperature = finite_float(row.get("temperature"))
        try:
            sampling = json.loads(row.get("sampling_config") or "null")
            sampling_config = (
                json.dumps(sampling, sort_keys=True, separators=(",", ":"), allow_nan=False)
                if isinstance(sampling, dict) and sampling
                else None
            )
        except ValueError:
            sampling_config = None
        workload: tuple[str, ...] = (
            row.get("domain") or "",
            str(temperature) if temperature is not None else "",
            row.get("workload_id") or "",
            row.get("target_revision") or "",
            row.get("runtime_revision") or "",
            row.get("hardware_id") or "",
            sampling_config or "",
        )
        batch = finite_float(row.get("batch_size"))
        itl = finite_float(row.get("itl_ms"))
        repeat = row.get("repeat_id")
        if (
            row.get("measurement_status") != "measured"
            or str(row.get("is_demo") or "").strip().lower() != "false"
            or mode not in {"baseline", "speculative"}
            or not all(part and part.strip() for part in workload)
            or batch is None
            or not batch.is_integer()
            or batch <= 0
            or itl is None
            or itl <= 0
            or not repeat
            or not row.get("source")
            or (mode == "speculative" and not row.get("draft_revision"))
        ):
            excluded["unavailable_or_unidentified"] += 1
            continue
        key = (int(batch), repeat, mode)
        if key in groups[workload]:
            raise ValueError(f"duplicate observation for {workload}, {key}")
        groups[workload][key] = (itl, row.get("draft_revision"))

    report = [
        "# Batch-Size Crossover Analysis",
        "",
        "Deltas are speculative minus baseline ITL, averaged over matched repeats at each batch.",
        "An observed interval spans a strictly faster batch and a later strictly slower batch.",
        "",
    ]
    crossovers = {}
    for workload, observations in sorted(groups.items()):
        revisions = {
            revision for (*_, mode), (_, revision) in observations.items() if mode == "speculative"
        }
        if len(revisions) > 1:
            raise ValueError(f"multiple speculative revisions for {workload}")
        deltas = defaultdict(list)
        for (batch, repeat, mode), (itl, _) in observations.items():
            opposite = "speculative" if mode == "baseline" else "baseline"
            paired = observations.get((batch, repeat, opposite))
            if paired is None:
                excluded["unmatched"] += 1
            elif mode == "speculative":
                deltas[batch].append(itl - paired[0])
        report.extend(
            [
                "## " + " / ".join(workload),
                "",
                "| Batch | Matched repeats | Mean ITL delta (ms) |",
                "|---:|---:|---:|",
            ]
        )
        intervals = []
        last_faster = None
        for batch, values in sorted(deltas.items()):
            delta = mean(values)
            report.append(f"| {batch} | {len(values)} | {delta:+.3f} |")
            if delta < 0:
                last_faster = batch
            elif delta > 0 and last_faster is not None:
                intervals.append((last_faster, batch))
                last_faster = None
        crossovers["|".join(workload)] = intervals
        report.extend(
            [
                "",
                f"Observed crossing intervals: {intervals}."
                if intervals
                else "No observed crossing.",
                "",
            ]
        )

    if not groups:
        report.extend(["No eligible matched observations.", ""])
    report.append(
        f"Input rows: {len(rows)}. Unavailable or unidentified: {excluded['unavailable_or_unidentified']}. "
        f"Unmatched observations: {excluded['unmatched']}."
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"[crossover] report written to {out_path}")
    return {"crossovers": crossovers, "excluded": dict(excluded)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch-size crossover analysis")
    parser.add_argument("--grid", type=Path, required=True, help="Acceptance grid CSV")
    parser.add_argument("--out", type=Path, default=Path("results/crossover_analysis.md"))
    args = parser.parse_args()
    try:
        analyze_crossover(args.grid, args.out)
    except (OSError, ValueError) as exc:
        print(f"[crossover] error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
