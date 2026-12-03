"""All five closed-form cases on all grids: the paper's Table 4 and the data of Fig. 3.

Prints every case, variant and grid next to the paper's value, then Table 4 in the paper's layout (relative rms error
in percent; staircase at h = 5, 2.5, 1.25, 0.625 mm and 2^3 sub-voxel conductances at 2.5 and 0.625 mm).

    python examples/reproduce_table4.py                       # h = 5, 2.5, 1.25 mm, s = 0, 2, 4 (a few minutes)
    python examples/reproduce_table4.py --h-mm 5,2.5,1.25,0.625 --csv results.csv   # full set, about 5 min and 3.5 GB
"""

from voxel_eqs_ref.paper_values import PAPER, TABLE4_COLUMNS
from voxel_eqs_ref.report import main
from voxel_eqs_ref.sphere_cases import CASE_LABELS, CASES

if __name__ == "__main__":
    results = main(list(CASES), __doc__.splitlines()[0], default_h="5,2.5,1.25", default_sub="0,2,4")
    got = {(r.case, r.variant, float(r.h_mm)): r.error for r in results}
    print("\nTable 4, relative rms error in percent: this code (paper)")
    head = "".join(f"{('stair' if v == 'voxel' else '2^3') + ' ' + format(h, 'g'):>18s}" for v, h in TABLE4_COLUMNS)
    print(f"{'case':38s}{head}")
    for c in CASES:
        cells = []
        for v, h in TABLE4_COLUMNS:
            p = PAPER[(c, v, h)][2]
            cells.append(f"{100 * got[(c, v, h)]:8.2f} ({100 * p:5.2f})" if (c, v, h) in got else f"{'-':>8s} ({100 * p:5.2f})")
        print(f"{CASE_LABELS[c]:38s}" + "".join(f"{x:>18s}" for x in cells))
