"""The paper's closed-form sphere cases at h = 5 mm (and 2.5 mm, staircase): errors, unknowns and iterations."""

import pytest

from voxel_eqs_ref.paper_values import PAPER
from voxel_eqs_ref.sphere_cases import run_sphere_cases


@pytest.mark.parametrize("h,s", [(5.0, 0), (5.0, 2), (5.0, 4), (2.5, 0)])
def test_matches_paper(h, s):
    for r in run_sphere_cases(h, s):
        unknowns, iterations, error = PAPER[(r.case, r.variant, h)]
        assert r.unknowns == unknowns
        assert abs(100 * (r.error - error)) < 0.02, (r.case, r.error, error)
        assert abs(r.iterations - iterations) <= 1, (r.case, r.iterations, iterations)


def test_pyamg_reproduces_fields_not_iterations():
    pytest.importorskip("pyamg")
    for r in run_sphere_cases(5.0, 2, backend="pyamg"):
        assert abs(100 * (r.error - PAPER[(r.case, r.variant, 5.0)][2])) < 0.02
