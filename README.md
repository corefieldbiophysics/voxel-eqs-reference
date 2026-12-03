# voxel-eqs-reference

Reference implementation, in Python, of the voxel electro-quasi-static (EQS) method of

> R. Gholami and N. Hendijani, *Sub-voxel face conductances and aggregation multigrid for voxel-based low-frequency
> dosimetry: accuracy and cost in transcranial magnetic stimulation*, Phys. Med. Biol., under review.

It implements the published method (sub-voxel face conductances, finite-volume assembly on the voxel grid, and
conjugate gradients preconditioned by aggregation multigrid with a K-cycle) and the scripts that reproduce the
paper's closed-form tests: Table 4, the data of Fig. 3 and the staircase-free checks of the closed-form validation. It is written
for clarity and to be read against the Methods section. It is not the full solver used in the paper, and its run
times are not comparable to the paper's.

Repository: <https://github.com/corefieldbiophysics/voxel-eqs-reference>

## What is in it

| Module | Content |
|---|---|
| `voxel_eqs_ref/grid.py` | voxel grid; the corner-centred cube of the sphere tests, `n = ceil(2R/h) + 4` voxels per axis |
| `voxel_eqs_ref/conductivity.py` | staircase sampling at voxel centres, harmonic face conductance, the sub-voxel slab rule from `s^3` sub-cells, analytic conductivity functions (sphere, concentric shells) |
| `voxel_eqs_ref/sources.py` | vector potential of a uniform `dB/dt`, a magnetic dipole and a wire polyline; face emf by Simpson's rule; uniform applied field; current dipoles |
| `voxel_eqs_ref/assembly.py` | sparse matrix (SciPy CSR) and right-hand side; electrodes, floating metal, grounding of insulated parts; field at voxel centres, electrode currents, power |
| `voxel_eqs_ref/amg.py` | aggregation multigrid: `2x2x2` blocks (optionally split by a strength threshold), Galerkin coarse operators, damped Jacobi, dense coarsest solve, K-cycle; optional PyAMG preconditioner |
| `voxel_eqs_ref/pcg.py` | flexible PCG (Polak-Ribiere), stopping at `||r|| / ||b|| < 1e-8` from `x0 = 0` |
| `voxel_eqs_ref/closed_forms.py` | exact solutions (uniform `dB/dt`, Sarvas field, Neumann function of the insulated sphere) and error measures |
| `voxel_eqs_ref/sphere_cases.py` | the five sphere cases of Table 2 (errors in Table 4) |
| `examples/` | one script per closed-form test, Table 4, Fig. 3 |
| `tests/` | pytest suite on small grids (about 20 s) |
| `reference_data/paper_V1_convergence.csv` | the paper's values for all cases, grids and variants (errors as fractions) |
| `VALIDATION.md`, `validation/` | comparison with the paper, run by run, with run times; the results CSV |

About 1600 lines of documented Python in the package; NumPy and SciPy only, PyAMG optional.

## Install

Python 3.10 or later.

```
pip install .            # numpy, scipy
pip install .[pyamg]     # optional PyAMG backend
pip install .[plot,test] # matplotlib for Fig. 3, pytest
```

or run in place with `PYTHONPATH=.`.

## Reproducing the paper

| Paper item | Command |
|---|---|
| Table 4, cases 1-5 (h = 5, 2.5, 1.25 mm; s = 0, 2, 4) | `python examples/reproduce_table4.py` |
| Table 4 with the finest grid, h = 0.625 mm | `python examples/reproduce_table4.py --h-mm 5,2.5,1.25,0.625 --csv results.csv` |
| Cases 1, 2, 3, 5 (homogeneous sphere) | `python examples/homogeneous_sphere.py [--h-mm ...] [--sub ...]` |
| Case 4 (two-layer sphere) | `python examples/two_layer_sphere.py [--h-mm ...] [--sub ...]` |
| Fig. 3 | `python examples/plot_fig3.py results.csv fig3.png` |
| Staircase-free checks (i) and (ii) | `python examples/bar_and_metal.py` |
| Tests | `pytest` |

Every script prints, per case, variant and grid: the relative rms error of this code, the paper's value, their
difference in percentage points, and the CG iteration counts of both.

### The closed-form cases

Sphere of radius R = 55 mm and conductivity 0.33 S/m, centred on a voxel corner; relative rms error over the voxel
centres of the evaluation region, all field components.

| Case | Model and source | Compared quantity | Region |
|---|---|---|---|
| 1 | homogeneous sphere; uniform `dB/dt` along (1, 1, 1) | E against `-(dB/dt x r)/2` | r <= R - 2h |
| 2 | homogeneous sphere; magnetic dipole along x, 20 mm above the sphere | E against the Sarvas (1987) field by reciprocity | r <= 0.8R |
| 3 | same solution | rms radial part of E relative to E (exactly zero) | 2h <= r <= 0.8R |
| 4 | core r < 45 mm at 0.33 S/m, shell 45-55 mm at 0.011 S/m; source of case 2 | E against the same field | r <= 0.7R |
| 5 | insulated homogeneous sphere; current dipole (2, 0, 1) mA m at the voxel centre nearest (20, -7.5, 15) mm | mean-removed surface potential against the Neumann function | R - 1.5h <= r < R |

### Expected results

With the default preconditioner (aggregation multigrid, plain `2x2x2` blocks, K-cycle), the code reproduces every
error of the paper's sphere runs to the seven significant digits stored in `reference_data/`, and the same CG
iteration counts, on all grids from h = 5 mm to 0.625 mm, staircase and sub-voxel. Table 4 (relative rms error in
percent):

| Case | 5 | 2.5 | 1.25 | 0.625 | 2^3, 2.5 | 2^3, 0.625 |
|---|---|---|---|---|---|---|
| 1: uniform dB/dt, E | 3.20 | 2.21 | 1.22 | 0.74 | 0.62 | 0.22 |
| 2: magnetic dipole, E | 5.49 | 2.21 | 1.01 | 0.49 | 0.74 | 0.17 |
| 3: same, radial part of E | 4.01 | 1.49 | 0.68 | 0.33 | 0.51 | 0.11 |
| 4: same, two-layer sphere, E | 7.19 | 2.41 | 1.27 | 0.58 | 0.88 | 0.18 |
| 5: current dipole, surface potential | 5.87 | 2.90 | 1.45 | 0.75 | 0.76 | 0.21 |

The staircase-free checks: (i) the bar between grounded electrodes in a uniform E0 carries `sigma S E0` to a relative
error of about 6e-16; (ii) the floating block's potential is the divider value 0.5 V to the solver tolerance.

Run times on one Linux node (Intel Xeon Gold 6226R, 4 threads), all five cases per grid and variant, including model
and multigrid set-up: h = 1.25 mm about 5 s (staircase) to 11 s (4^3); h = 0.625 mm 42 s, 49 s and 190 s for
staircase, 2^3 and 4^3, with a peak memory of 3.5 GB. The full table, all twelve grid and variant combinations, takes
about 5 minutes. The pytest suite takes about 20 s. The complete comparison, run by run, is in `VALIDATION.md`.

### Which preconditioner reproduces what

* `--backend kcycle` (default, `--theta 0`): the paper's aggregation multigrid with plain `2x2x2` aggregation and the
  K-cycle, the setting of the paper's closed-form runs. Reproduces the errors and the CG iteration counts.
* `--backend kcycle --theta 0.03`: the strength-of-connection aggregation used for the paper's anatomical models.
  Same errors; on the sphere tests also the same iteration counts.
* `--backend vcycle`: the same hierarchy with a scaled V-cycle (no K-cycle). Same errors, more iterations.
* `--backend pyamg`: PyAMG smoothed aggregation (Bell et al 2022) as an independent preconditioner. Reproduces the
  fields and errors (they do not depend on the preconditioner beyond the tolerance), not the iteration counts.
* `--backend jacobi`: diagonal scaling; same fields, many more iterations.

## Method summary

* Unknowns: one potential per voxel with conductivity > 0; voxels with zero conductivity have no faces, so
  `n . J = 0` holds on the body surface without a boundary term.
* Face current `I_ab = G_ab (phi_a - phi_b + emf_ab)`; staircase `G_ab = 2 h sigma_a sigma_b / (sigma_a + sigma_b)`.
* Sub-voxel face conductance: the segment between the centres of a and b is cut into `s` slabs normal to the face;
  each slab is the parallel sum of its `s x s` sub-cells over the full face cross-section, and the face is the series
  sum of the slabs. Exact for planar layers on the sub-cell lattice; voxel conductivity is the sub-cell mean. Stored in
  single precision, as in the paper's computations.
* Emf of `E0 = -(dI/dt) A` along each face by Simpson's rule on the segment between the voxel centres.
* Electrodes: fixed-potential voxels, faces to them keep only the tissue half (`2 sigma h`) and half the emf. Floating
  metal: one unknown per face-connected group, zero net current. Insulated parts without an electrode are grounded at
  one unknown through a conductance equal to its diagonal; the right-hand side is consistent, so the solution is
  unchanged.
* Field at voxel centres: `E_alpha = (J_{-1/2} + J_{+1/2}) / (2 sigma)` with `J = I / h^2` on the two faces.
* Multigrid: `2x2x2` aggregates (optional strength threshold `theta`), piecewise-constant prolongation, Galerkin
  coarse operators, damped Jacobi (omega 0.67, 2 + 2 sweeps), dense Cholesky below 1500 unknowns, coarse corrections
  scaled by 1.6 where a plain cycle is used, and on intermediate levels the K-cycle (at most two flexible-CG steps,
  the second skipped when the first reduces the residual fourfold).
* Outer solver: flexible PCG with the Polak-Ribiere coefficient, `||r|| / ||b|| < 1e-8`.

## Limits

This is a reference implementation of the published method, not the full solver used in the paper. It contains only
what the closed-form tests need. Not included: anatomical models, coil-wire models of real devices, coupling to
external FEM meshes, the cube and line dosimetric metrics, the EEG lead-field workflow, bioheat, the electrosurgery
application, the full-wave comparison, and all performance work (multithreading, matrix-free operators, memory
layout). It is single-threaded apart from what NumPy and SciPy do internally. The finest grid of the paper
(h = 0.625 mm, 2.9 million unknowns) runs in about 1 to 3 minutes per variant with 3.5 GB of memory.

## Citation

Please cite the paper (see `CITATION.cff`): R. Gholami and N. Hendijani, Phys. Med. Biol., under review.

## Licence

BSD 3-Clause, see `LICENSE`.
