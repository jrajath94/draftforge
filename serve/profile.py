"""Nsight Systems wrapper for draft-verify loop profiling.

`nsys profile --trace=cuda,nvtx --output=... python ...` captures kernels
issued by the draft model + verify pass. Compare against the same
workload without speculation to see whether ITL bottleneck is
draft-bound or verify-bound.

Usage:
   nsys profile --trace=cuda,nvtx --output=results/serve/nsys/speculative \\
        -- python ...serve_speculative.py

This file wraps the nsys invocation so the bench script stays portable.

The classifier expects an exclusive timing partition of one loop.
"""

from __future__ import annotations

import subprocess
from math import isclose, isfinite
from pathlib import Path


def classify_binding(
    draft_pct: float, verify_pct: float | None = None, other_pct: float | None = None
) -> str:
    """Classify measured shares of one loop, including unclassified overhead."""
    if verify_pct is None or other_pct is None:
        return "unknown"
    shares = (draft_pct, verify_pct, other_pct)
    if any(not isfinite(share) or not 0 <= share <= 1 for share in shares):
        return "unknown"
    if not isclose(sum(shares), 1.0, abs_tol=1e-6):
        return "unknown"
    if draft_pct >= 0.60:
        return "draft-bound"
    if verify_pct >= 0.60:
        return "verify-bound"
    if other_pct >= max(draft_pct, verify_pct):
        return "unknown"
    return "balanced"


def nsys_run(
    target_cmd: list[str],
    output: Path,
    *,
    trace: str = "cuda,nvtx",
    extra: list[str] | None = None,
) -> int:
    """Invoke nsys profile. Returns subprocess exit code."""
    output.parent.mkdir(parents=True, exist_ok=True)
    nsys_args = [
        "nsys",
        "profile",
        f"--trace={trace}",
        f"--output={output}",
        *(extra or []),
        "--",
    ]
    return subprocess.call(nsys_args + target_cmd)


def nsys_analyze_hint(report_path: Path) -> str:
    """Suggest nsys stats command for the top kernels."""
    return f"nsys stats --report cuda_gpu_kern_sum,gputrace {report_path}.nsys-rep"
