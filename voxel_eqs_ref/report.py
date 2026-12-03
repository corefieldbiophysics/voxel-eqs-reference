"""Printing and CSV output of the sphere runs, side by side with the paper's values."""

from __future__ import annotations

import argparse
import csv
from typing import Iterable, Sequence

from .paper_values import PAPER
from .sphere_cases import CASE_LABELS, CaseResult, run_sphere_cases


def print_comparison(results: Iterable[CaseResult]) -> None:
    """One line per result: errors in percent, the paper's value, the difference in percentage points, iterations."""
    print(
        f"{'case':38s} {'variant':7s} {'h mm':>6s} {'unknowns':>9s} {'error %':>8s} {'paper %':>8s} "
        f"{'diff pp':>8s} {'it':>4s} {'paper it':>8s} {'solve s':>8s}"
    )
    for r in results:
        ref = PAPER.get((r.case, r.variant, float(r.h_mm)))
        pe = f"{100 * ref[2]:8.4f}" if ref else f"{'-':>8s}"
        dd = f"{100 * (r.error - ref[2]):+8.4f}" if ref else f"{'-':>8s}"
        pit = f"{ref[1]:8d}" if ref else f"{'-':>8s}"
        print(
            f"{CASE_LABELS[r.case]:38s} {r.variant:7s} {r.h_mm:6g} {r.unknowns:9d} {100 * r.error:8.4f} {pe} {dd} "
            f"{r.iterations:4d} {pit} {r.solve_s:8.2f}",
            flush=True,
        )


def write_csv(path: str, results: Iterable[CaseResult]) -> None:
    """CSV in the layout of the paper's data file, plus the paper's error and the difference."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case", "variant", "h_mm", "unknowns", "iterations", "setup_s", "solve_s", "rel_rms_error",
                    "paper_rel_rms_error", "diff_percentage_points"])
        for r in results:
            ref = PAPER.get((r.case, r.variant, float(r.h_mm)))
            w.writerow([r.case, r.variant, f"{r.h_mm:g}", r.unknowns, r.iterations, f"{r.setup_s:.3f}",
                        f"{r.solve_s:.3f}", f"{r.error:.6e}", f"{ref[2]:.6e}" if ref else "",
                        f"{100 * (r.error - ref[2]):+.5f}" if ref else ""])


def main(cases: Sequence[str], description: str, default_h: str = "5,2.5,1.25", default_sub: str = "0,2") -> list[CaseResult]:
    """Command-line front end shared by the example scripts."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--h-mm", default=default_h, help=f"voxel sizes in mm, comma separated (default {default_h}; "
                   "0.625 is the paper's finest grid, 2.9 M unknowns)")
    p.add_argument("--sub", default=default_sub, help="sub-cells per voxel edge, 0 = staircase (default %(default)s)")
    p.add_argument("--backend", default="kcycle", choices=["kcycle", "vcycle", "pyamg", "jacobi"],
                   help="preconditioner (default: the paper's aggregation multigrid with the K-cycle)")
    p.add_argument("--theta", type=float, default=0.0,
                   help="strength threshold of the aggregation (0: plain 2x2x2 blocks, as in Table 4)")
    p.add_argument("--csv", default="", help="also write the results to this CSV file")
    a = p.parse_args()
    results: list[CaseResult] = []
    for h in (float(t) for t in a.h_mm.split(",")):
        for s in (int(t) for t in a.sub.split(",")):
            res = run_sphere_cases(h, s, backend=a.backend, theta=a.theta, cases=tuple(cases))
            print_comparison(res)
            results += res
    if a.csv:
        write_csv(a.csv, results)
    return results
