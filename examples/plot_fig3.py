"""Fig. 3 of the paper: relative rms error against the voxel size for the five closed forms.

Reads a CSV written by ``reproduce_table4.py --csv results.csv`` (or the paper's data in
``reference_data/paper_V1_convergence.csv``) and draws (a) staircase voxels and (b) 2^3 and 4^3 sub-voxel
conductances (solid and dashed). Needs matplotlib.

    python examples/plot_fig3.py results.csv fig3.png
"""

import csv
import sys
from collections import defaultdict

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from voxel_eqs_ref.sphere_cases import CASE_LABELS, CASES  # noqa: E402


def load(path):
    data = defaultdict(list)
    with open(path) as f:
        for row in csv.DictReader(f):
            data[(row["case"], row["variant"])].append((float(row["h_mm"]), 100 * float(row["rel_rms_error"])))
    return {k: sorted(v) for k, v in data.items()}


def main(src, out):
    data = load(src)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    colours = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for ax, variants in zip(axes, (["voxel"], ["sub2", "sub4"])):
        for c, col in zip(CASES, colours):
            for v, ls in zip(variants, ("-", "--")):
                if (c, v) in data:
                    h, e = zip(*data[(c, v)])
                    ax.loglog(h, e, ls, marker="o", ms=4, color=col, label=CASE_LABELS[c] if v != "sub4" else None)
        ax.set_xlabel("voxel size h (mm)")
        ax.set_xticks([0.625, 1.25, 2.5, 5.0])
        ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.grid(True, which="both", alpha=0.3)
    axes[0].set_ylabel("relative rms error (%)")
    axes[0].set_title("(a) staircase")
    axes[1].set_title("(b) sub-voxel, 2^3 (solid) and 4^3 (dashed)")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    print(f"wrote {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "reference_data/paper_V1_convergence.csv",
         sys.argv[2] if len(sys.argv) > 2 else "fig3.png")
