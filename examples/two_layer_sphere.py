"""Case 4 of the paper (Table 4, Fig. 3): the two-layer concentric sphere.

Core r < 45 mm at 0.33 S/m, shell 45-55 mm at 0.011 S/m (sigma / 30), centred on a voxel corner; magnetic dipole
20 mm above the sphere. Inside any spherically symmetric conductor the field does not depend on the radial
conductivity profile, so E is compared with the homogeneous-sphere Sarvas field within 0.7 R (inside the core).

    python examples/two_layer_sphere.py
    python examples/two_layer_sphere.py --h-mm 0.625 --sub 0,2,4
"""

from voxel_eqs_ref.report import main

if __name__ == "__main__":
    main(["twolayer"], __doc__.splitlines()[0])
