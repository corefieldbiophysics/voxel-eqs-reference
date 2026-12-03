"""Reference implementation of the voxel electro-quasi-static solver of Gholami and Hendijani (Phys. Med. Biol.,
under review): sub-voxel face conductances, finite-volume assembly and CG preconditioned by aggregation multigrid
with a K-cycle, with the paper's closed-form sphere tests.

Modules
-------
grid          voxel grid; the corner-centred cube of the sphere tests
conductivity  staircase sampling, harmonic face conductance, sub-voxel slab rule, analytic conductivity functions
sources       vector potentials of coils, Simpson emf, uniform applied field, current dipoles
assembly      sparse matrix and right-hand side; electrodes, floating metal, grounding; field, currents, power
amg           aggregation multigrid with the K-cycle; optional PyAMG preconditioner
pcg           flexible PCG and the solver front end
closed_forms  exact solutions and error measures
sphere_cases  the five closed-form sphere cases of the paper
"""

from .assembly import EqsModel
from .closed_forms import (
    insulated_sphere_pole_potential,
    mean_removed_relative_rms,
    radial_fraction,
    relative_rms,
    sarvas_dipole_field,
    uniform_dbdt_field,
)
from .conductivity import (
    concentric_shells,
    harmonic_face_conductance,
    sample_at_centres,
    sphere,
    subvoxel_conductances,
    two_layer_sphere,
)
from .grid import VoxelGrid, corner_centred_cube
from .amg import AggregationAMG
from .pcg import flexible_pcg, make_preconditioner, solve
from .sources import (
    current_dipole,
    magnetic_dipole_potential,
    primary_field,
    simpson_emf,
    uniform_emf,
    uniform_field_potential,
    wire_polyline_potential,
)

__version__ = "0.1.0"

__all__ = [
    "AggregationAMG",
    "EqsModel",
    "VoxelGrid",
    "concentric_shells",
    "corner_centred_cube",
    "current_dipole",
    "flexible_pcg",
    "harmonic_face_conductance",
    "insulated_sphere_pole_potential",
    "magnetic_dipole_potential",
    "make_preconditioner",
    "mean_removed_relative_rms",
    "primary_field",
    "radial_fraction",
    "relative_rms",
    "sample_at_centres",
    "sarvas_dipole_field",
    "simpson_emf",
    "solve",
    "sphere",
    "subvoxel_conductances",
    "two_layer_sphere",
    "uniform_dbdt_field",
    "uniform_emf",
    "uniform_field_potential",
    "wire_polyline_potential",
]
