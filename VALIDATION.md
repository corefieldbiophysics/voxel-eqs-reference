# Validation against the paper

Run of `python examples/reproduce_table4.py --h-mm 5,2.5,1.25,0.625 --sub 0,2,4 --csv validation/results.csv`
(default preconditioner: aggregation multigrid with plain 2x2x2 blocks and the K-cycle; CG tolerance 1e-8) on one
Linux node (Intel Xeon Gold 6226R, 4 threads, Python 3.11, NumPy 2.4, SciPy 1.17), 30 November 2026.
`python -m pytest` passes (17 tests, 17 s). `python examples/plot_fig3.py validation/results.csv fig3.png` redraws
Fig. 3 from these results.

## Summary

* All 60 sphere results (5 cases x 4 grids x 3 variants) agree with the paper's stored values
  (`reference_data/paper_V1_convergence.csv`, 7 significant digits) to every stored digit: the largest difference is
  0.0000 percentage points (acceptance limit 0.02).
* The number of unknowns and the CG iteration counts are identical in all 60 runs, including the 37-93 iterations
  of the 4^3 sub-cells at h = 0.625 mm.
* Staircase-free checks: (i) bar current `sigma S E0` to 6.4e-16 relative (paper 6e-16);
  (ii) floating block potential 0.5 V to 2.7e-9 and the bar resistance to 3e-14 (paper: 1e-8).
* Alternative preconditioners (h = 5, 2.5, 1.25 mm, staircase and 2^3): the strength-threshold aggregation
  (theta 0.03) gives the same errors and the same iteration counts; the scaled V-cycle the same errors with 0-7 more
  iterations; PyAMG smoothed aggregation the same errors to within 3.3e-5 percentage points (the CG tolerance) with
  8-14 iterations.

## Table 4 (relative rms error, percent)

| Case | h (mm) | Variant | Paper | This code | Difference (pp) |
|---|---|---|---|---|---|
| 1: uniform dB/dt, E | 5 | staircase | 3.20 | 3.20 | +0.0000 |
| 2: magnetic dipole, E | 5 | staircase | 5.49 | 5.49 | +0.0000 |
| 3: radial part of E | 5 | staircase | 4.01 | 4.01 | +0.0000 |
| 4: two-layer sphere, E | 5 | staircase | 7.19 | 7.19 | +0.0000 |
| 5: current dipole, surface potential | 5 | staircase | 5.87 | 5.87 | +0.0000 |
| 1: uniform dB/dt, E | 2.5 | staircase | 2.21 | 2.21 | +0.0000 |
| 2: magnetic dipole, E | 2.5 | staircase | 2.21 | 2.21 | +0.0000 |
| 3: radial part of E | 2.5 | staircase | 1.49 | 1.49 | +0.0000 |
| 4: two-layer sphere, E | 2.5 | staircase | 2.41 | 2.41 | +0.0000 |
| 5: current dipole, surface potential | 2.5 | staircase | 2.90 | 2.90 | +0.0000 |
| 1: uniform dB/dt, E | 2.5 | 2^3 | 0.62 | 0.62 | +0.0000 |
| 2: magnetic dipole, E | 2.5 | 2^3 | 0.74 | 0.74 | +0.0000 |
| 3: radial part of E | 2.5 | 2^3 | 0.51 | 0.51 | +0.0000 |
| 4: two-layer sphere, E | 2.5 | 2^3 | 0.88 | 0.88 | +0.0000 |
| 5: current dipole, surface potential | 2.5 | 2^3 | 0.76 | 0.76 | +0.0000 |
| 1: uniform dB/dt, E | 1.25 | staircase | 1.22 | 1.22 | +0.0000 |
| 2: magnetic dipole, E | 1.25 | staircase | 1.01 | 1.01 | +0.0000 |
| 3: radial part of E | 1.25 | staircase | 0.68 | 0.68 | +0.0000 |
| 4: two-layer sphere, E | 1.25 | staircase | 1.27 | 1.27 | +0.0000 |
| 5: current dipole, surface potential | 1.25 | staircase | 1.45 | 1.45 | +0.0000 |
| 1: uniform dB/dt, E | 0.625 | staircase | 0.74 | 0.74 | +0.0000 |
| 2: magnetic dipole, E | 0.625 | staircase | 0.49 | 0.49 | +0.0000 |
| 3: radial part of E | 0.625 | staircase | 0.33 | 0.33 | +0.0000 |
| 4: two-layer sphere, E | 0.625 | staircase | 0.58 | 0.58 | +0.0000 |
| 5: current dipole, surface potential | 0.625 | staircase | 0.75 | 0.75 | +0.0000 |
| 1: uniform dB/dt, E | 0.625 | 2^3 | 0.22 | 0.22 | +0.0000 |
| 2: magnetic dipole, E | 0.625 | 2^3 | 0.17 | 0.17 | +0.0000 |
| 3: radial part of E | 0.625 | 2^3 | 0.11 | 0.11 | +0.0000 |
| 4: two-layer sphere, E | 0.625 | 2^3 | 0.18 | 0.18 | +0.0000 |
| 5: current dipole, surface potential | 0.625 | 2^3 | 0.21 | 0.21 | +0.0000 |

## All runs (errors as fractions, as stored; iterations of preconditioned CG)

| Case | Variant | h (mm) | Unknowns | Paper error | Code error | Difference (pp) | Paper it | Code it | Solve (s) |
|---|---|---|---|---|---|---|---|---|---|
| bdot | voxel | 5 | 5616 | 3.197428e-02 | 3.197428e-02 | +0.000000 | 11 | 11 | 0.01 |
| dipole | voxel | 5 | 5616 | 5.490126e-02 | 5.490126e-02 | +0.000000 | 11 | 11 | 0.01 |
| radial | voxel | 5 | 5616 | 4.010397e-02 | 4.010397e-02 | +0.000000 | 11 | 11 | 0.01 |
| twolayer | voxel | 5 | 5616 | 7.192931e-02 | 7.192931e-02 | +0.000000 | 12 | 12 | 0.01 |
| poles | voxel | 5 | 5616 | 5.866803e-02 | 5.866803e-02 | +0.000000 | 10 | 10 | 0.01 |
| bdot | sub2 | 5 | 6152 | 1.466912e-02 | 1.466912e-02 | +0.000000 | 10 | 10 | 0.01 |
| dipole | sub2 | 5 | 6152 | 2.220359e-02 | 2.220359e-02 | +0.000000 | 11 | 11 | 0.01 |
| radial | sub2 | 5 | 6152 | 1.544069e-02 | 1.544069e-02 | +0.000000 | 11 | 11 | 0.01 |
| twolayer | sub2 | 5 | 6152 | 2.101800e-02 | 2.101800e-02 | +0.000000 | 12 | 12 | 0.02 |
| poles | sub2 | 5 | 6152 | 1.900253e-02 | 1.900253e-02 | +0.000000 | 10 | 10 | 0.01 |
| bdot | sub4 | 5 | 6512 | 1.485943e-02 | 1.485943e-02 | +0.000000 | 14 | 14 | 0.02 |
| dipole | sub4 | 5 | 6512 | 2.216774e-02 | 2.216774e-02 | +0.000000 | 14 | 14 | 0.03 |
| radial | sub4 | 5 | 6512 | 1.511054e-02 | 1.511054e-02 | +0.000000 | 14 | 14 | 0.03 |
| twolayer | sub4 | 5 | 6512 | 2.133265e-02 | 2.133265e-02 | +0.000000 | 14 | 14 | 0.02 |
| poles | sub4 | 5 | 6512 | 2.309859e-02 | 2.309859e-02 | +0.000000 | 14 | 14 | 0.02 |
| bdot | voxel | 2.5 | 44720 | 2.214087e-02 | 2.214087e-02 | +0.000000 | 12 | 12 | 0.08 |
| dipole | voxel | 2.5 | 44720 | 2.208368e-02 | 2.208368e-02 | +0.000000 | 13 | 13 | 0.09 |
| radial | voxel | 2.5 | 44720 | 1.485713e-02 | 1.485713e-02 | +0.000000 | 13 | 13 | 0.09 |
| twolayer | voxel | 2.5 | 44720 | 2.413231e-02 | 2.413231e-02 | +0.000000 | 14 | 14 | 0.09 |
| poles | voxel | 2.5 | 44720 | 2.901495e-02 | 2.901495e-02 | +0.000000 | 12 | 12 | 0.08 |
| bdot | sub2 | 2.5 | 47000 | 6.223644e-03 | 6.223644e-03 | +0.000000 | 12 | 12 | 0.09 |
| dipole | sub2 | 2.5 | 47000 | 7.377049e-03 | 7.377049e-03 | +0.000000 | 13 | 13 | 0.11 |
| radial | sub2 | 2.5 | 47000 | 5.056008e-03 | 5.056008e-03 | +0.000000 | 13 | 13 | 0.11 |
| twolayer | sub2 | 2.5 | 47000 | 8.849802e-03 | 8.849802e-03 | +0.000000 | 14 | 14 | 0.10 |
| poles | sub2 | 2.5 | 47000 | 7.593757e-03 | 7.593757e-03 | +0.000000 | 12 | 12 | 0.09 |
| bdot | sub4 | 2.5 | 48080 | 8.295594e-03 | 8.295594e-03 | +0.000000 | 19 | 19 | 0.16 |
| dipole | sub4 | 2.5 | 48080 | 8.734380e-03 | 8.734380e-03 | +0.000000 | 20 | 20 | 0.15 |
| radial | sub4 | 2.5 | 48080 | 5.788612e-03 | 5.788612e-03 | +0.000000 | 20 | 20 | 0.15 |
| twolayer | sub4 | 2.5 | 48080 | 8.987267e-03 | 8.987267e-03 | +0.000000 | 21 | 21 | 0.19 |
| poles | sub4 | 2.5 | 48080 | 1.030944e-02 | 1.030944e-02 | +0.000000 | 19 | 19 | 0.14 |
| bdot | voxel | 1.25 | 357128 | 1.223582e-02 | 1.223582e-02 | +0.000000 | 12 | 12 | 0.67 |
| dipole | voxel | 1.25 | 357128 | 1.010266e-02 | 1.010266e-02 | +0.000000 | 13 | 13 | 0.69 |
| radial | voxel | 1.25 | 357128 | 6.848379e-03 | 6.848379e-03 | +0.000000 | 13 | 13 | 0.69 |
| twolayer | voxel | 1.25 | 357128 | 1.266650e-02 | 1.266650e-02 | +0.000000 | 14 | 14 | 0.75 |
| poles | voxel | 1.25 | 357128 | 1.446157e-02 | 1.446157e-02 | +0.000000 | 12 | 12 | 0.62 |
| bdot | sub2 | 1.25 | 366088 | 3.773675e-03 | 3.773675e-03 | +0.000000 | 12 | 12 | 0.69 |
| dipole | sub2 | 1.25 | 366088 | 3.245531e-03 | 3.245531e-03 | +0.000000 | 13 | 13 | 0.73 |
| radial | sub2 | 1.25 | 366088 | 2.211488e-03 | 2.211488e-03 | +0.000000 | 13 | 13 | 0.73 |
| twolayer | sub2 | 1.25 | 366088 | 3.439621e-03 | 3.439621e-03 | +0.000000 | 14 | 14 | 0.79 |
| poles | sub2 | 1.25 | 366088 | 4.012466e-03 | 4.012466e-03 | +0.000000 | 12 | 12 | 0.68 |
| bdot | sub4 | 1.25 | 370312 | 4.506330e-03 | 4.506330e-03 | +0.000000 | 22 | 22 | 1.26 |
| dipole | sub4 | 1.25 | 370312 | 3.893038e-03 | 3.893038e-03 | +0.000000 | 22 | 22 | 1.32 |
| radial | sub4 | 1.25 | 370312 | 2.567961e-03 | 2.567961e-03 | +0.000000 | 22 | 22 | 1.32 |
| twolayer | sub4 | 1.25 | 370312 | 3.917053e-03 | 3.917053e-03 | +0.000000 | 20 | 20 | 1.16 |
| poles | sub4 | 1.25 | 370312 | 4.930129e-03 | 4.930129e-03 | +0.000000 | 18 | 18 | 1.00 |
| bdot | voxel | 0.625 | 2854968 | 7.366229e-03 | 7.366229e-03 | +0.000000 | 12 | 12 | 5.82 |
| dipole | voxel | 0.625 | 2854968 | 4.920362e-03 | 4.920362e-03 | +0.000000 | 13 | 13 | 6.27 |
| radial | voxel | 0.625 | 2854968 | 3.310175e-03 | 3.310175e-03 | +0.000000 | 13 | 13 | 6.27 |
| twolayer | voxel | 0.625 | 2854968 | 5.829553e-03 | 5.829553e-03 | +0.000000 | 14 | 14 | 6.62 |
| poles | voxel | 0.625 | 2854968 | 7.541674e-03 | 7.541674e-03 | +0.000000 | 12 | 12 | 5.57 |
| bdot | sub2 | 0.625 | 2891160 | 2.246109e-03 | 2.246109e-03 | +0.000000 | 12 | 12 | 5.79 |
| dipole | sub2 | 0.625 | 2891160 | 1.650049e-03 | 1.650049e-03 | +0.000000 | 13 | 13 | 6.29 |
| radial | sub2 | 0.625 | 2891160 | 1.108417e-03 | 1.108417e-03 | +0.000000 | 13 | 13 | 6.29 |
| twolayer | sub2 | 0.625 | 2891160 | 1.801610e-03 | 1.801610e-03 | +0.000000 | 14 | 14 | 6.77 |
| poles | sub2 | 0.625 | 2891160 | 2.070589e-03 | 2.070589e-03 | +0.000000 | 12 | 12 | 5.95 |
| bdot | sub4 | 0.625 | 2909760 | 2.650025e-03 | 2.650025e-03 | +0.000000 | 93 | 93 | 43.92 |
| dipole | sub4 | 0.625 | 2909760 | 1.953386e-03 | 1.953386e-03 | +0.000000 | 88 | 88 | 42.84 |
| radial | sub4 | 0.625 | 2909760 | 1.281219e-03 | 1.281219e-03 | +0.000000 | 88 | 88 | 42.84 |
| twolayer | sub4 | 0.625 | 2909760 | 1.956954e-03 | 1.956954e-03 | +0.000000 | 62 | 62 | 31.14 |
| poles | sub4 | 0.625 | 2909760 | 2.622806e-03 | 2.622806e-03 | +0.000000 | 37 | 37 | 18.22 |

## Run times

Wall-clock time per grid and variant for all five cases (model set-up, multigrid set-up and five solves), and the
peak memory of the whole run. Each solve at h = 0.625 mm takes about 6 s (12-14 iterations).

| h (mm) | Unknowns | Staircase (s) | 2^3 (s) | 4^3 (s) |
|---|---|---|---|---|
| 5 | 5 616 | 0.2 | 0.2 | 0.3 |
| 2.5 | 44 720 | 0.8 | 0.8 | 1.7 |
| 1.25 | 357 128 | 5.2 | 6.0 | 11.0 |
| 0.625 | 2 854 968 | 42 | 49 | 190 |

Whole run (12 grid/variant combinations): 302 s, peak resident memory 3.5 GB.
