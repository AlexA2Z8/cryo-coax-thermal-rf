"""Coupled electro-thermal and thermal-photon noise modeling for cryogenic coax lines."""

from .materials import MATERIAL_LIBRARY, CryoMaterial, get_material
from .thermal_pde import (
    ThermalSolveResult,
    analytical_constant_k_exponential_q,
    analytical_constant_k_uniform_q,
    analytical_constant_k_uniform_q_robin,
    eph_linearized_conductance,
    kapitza_linearized_conductance,
    passive_conduction_integral,
    solve_1d_thermal_pde,
)
from .rf_noise import (
    bose_einstein_occupation,
    cascaded_thermal_photons,
    effective_noise_temperature,
    propagate_photons_through_coax,
)
from .stage_coupling import PlateCooling
from .analysis import (
    CoaxGeometry,
    StageSegment,
    StageSummary,
    default_dilution_fridge_line,
    simulate_cryo_line,
)

__all__ = [
    "MATERIAL_LIBRARY",
    "CryoMaterial",
    "get_material",
    "ThermalSolveResult",
    "analytical_constant_k_exponential_q",
    "analytical_constant_k_uniform_q",
    "analytical_constant_k_uniform_q_robin",
    "eph_linearized_conductance",
    "kapitza_linearized_conductance",
    "passive_conduction_integral",
    "solve_1d_thermal_pde",
    "bose_einstein_occupation",
    "cascaded_thermal_photons",
    "effective_noise_temperature",
    "propagate_photons_through_coax",
    "PlateCooling",
    "CoaxGeometry",
    "StageSegment",
    "StageSummary",
    "default_dilution_fridge_line",
    "simulate_cryo_line",
]
