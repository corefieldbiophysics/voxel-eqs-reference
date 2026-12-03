"""Cases 1, 2, 3 and 5 of the paper (Table 4, Fig. 3): the homogeneous sphere, R = 55 mm, 0.33 S/m.

1  uniform dB/dt along (1, 1, 1)/sqrt(3): E against -(dB/dt x r)/2 within R - 2h
2  magnetic dipole 20 mm above the sphere: E against the Sarvas field within 0.8 R
3  same solution: rms radial part of E relative to E (exactly zero) for 2h <= r <= 0.8 R
5  current dipole near (20, -7.5, 15) mm in the insulated sphere: mean-removed surface potential, R - 1.5h <= r < R

    python examples/homogeneous_sphere.py                      # h = 5, 2.5, 1.25 mm; staircase and 2^3 sub-cells
    python examples/homogeneous_sphere.py --h-mm 0.625 --sub 0,2,4
"""

from voxel_eqs_ref.report import main

if __name__ == "__main__":
    main(["bdot", "dipole", "radial", "poles"], __doc__.splitlines()[0])
