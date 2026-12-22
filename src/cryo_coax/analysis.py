"""End-to-end multi-stage dilution refrigerator coaxial line simulator."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .materials import get_material
from .rf_noise import (
    atten_db_per_m_to_neper_per_m,
    cascaded_thermal_photons,
    db_to_linear_power,
    effective_noise_temperature,
)
from .thermal_pde import ThermalSolveResult, solve_1d_thermal_pde


@dataclass(frozen=True)
class CoaxGeometry:
    """Cross-sectional geometry of a semi-rigid coaxial cable (defaults: UT-085)."""

    outer_od_m: float = 2.19e-3
    outer_id_m: float = 1.67e-3
    inner_od_m: float = 0.51e-3

    @property
    def metal_area_m2(self) -> float:
        """Combined metallic cross-sectional area (outer shield + center conductor)."""
        r_out = 0.5 * self.outer_od_m
        r_in_shield = 0.5 * self.outer_id_m
        r_center = 0.5 * self.inner_od_m
        return float(np.pi * ((r_out**2 - r_in_shield**2) + r_center**2))


@dataclass(frozen=True)
class StageSegment:
    """One coaxial segment bridging two adjacent cryostat temperature stages."""

    name: str
    t_hot_k: float
    t_cold_k: float
    length_m: float
    material_key: str
    cold_stage_atten_db: float = 0.0
    geometry: CoaxGeometry = CoaxGeometry()


@dataclass(frozen=True)
class StageSummary:
    """Thermal and RF budget summary at the cold end of a stage segment."""

    stage_name: str
    t_cold_k: float
    material_key: str
    passive_plus_coax_rf_load_w: float
    coax_rf_dissipated_w: float
    attenuator_rf_dissipated_w: float
    total_cold_stage_load_w: float
    p_rf_out_w: float
    n_photons_after_stage: float
    t_eff_noise_k: float
    pde_result: ThermalSolveResult


def default_dilution_fridge_line() -> list[StageSegment]:
    """Standard 5-stage drive line (300 K -> 50 K -> 4 K -> 0.8 K -> 0.1 K -> 10 mK)."""
    return [
        StageSegment("50K Stage", t_hot_k=300.0, t_cold_k=50.0, length_m=0.25, material_key="SS304", cold_stage_atten_db=0.0),
        StageSegment("4K Stage", t_hot_k=50.0, t_cold_k=4.0, length_m=0.25, material_key="SS304", cold_stage_atten_db=20.0),
        StageSegment("Still (0.8K)", t_hot_k=4.0, t_cold_k=0.8, length_m=0.20, material_key="SS304", cold_stage_atten_db=0.0),
        StageSegment("CP (0.1K)", t_hot_k=0.8, t_cold_k=0.1, length_m=0.15, material_key="SS304", cold_stage_atten_db=20.0),
        StageSegment("MXC (10mK)", t_hot_k=0.1, t_cold_k=0.01, length_m=0.15, material_key="NbTi", cold_stage_atten_db=20.0),
    ]


def simulate_cryo_line(
    segments: list[StageSegment],
    p_rf_in_w: float = 1e-3,
    freq_hz: float = 5.0e9,
    n_nodes: int = 101,
) -> list[StageSummary]:
    """Simulate coupled thermal conduction, RF Joule loss, and photon noise across all stages."""
    if not segments:
        raise ValueError("segments must be non-empty.")

    stage_temps = [s.t_cold_k for s in segments]
    stage_attens = [s.cold_stage_atten_db for s in segments]
    n_chain = cascaded_thermal_photons(
        freq_hz=freq_hz,
        t_input_k=segments[0].t_hot_k,
        stage_temps_k=stage_temps,
        stage_attens_db=stage_attens,
    )

    summaries: list[StageSummary] = []
    p_curr = float(p_rf_in_w)

    for idx, seg in enumerate(segments):
        mat = get_material(seg.material_key)
        alpha_np = atten_db_per_m_to_neper_per_m(mat.rf_atten_db_per_m_5ghz)

        def q_prime(x_arr: np.ndarray, p0: float = p_curr, a: float = alpha_np) -> np.ndarray:
            return 2.0 * a * p0 * np.exp(-2.0 * a * x_arr)

        res = solve_1d_thermal_pde(
            length_m=seg.length_m,
            area_m2=seg.geometry.metal_area_m2,
            t_hot_k=seg.t_hot_k,
            t_cold_k=seg.t_cold_k,
            k_func=mat.thermal_conductivity,
            dk_dt_func=mat.dk_dt,
            q_prime_func=q_prime,
            n_nodes=n_nodes,
        )

        # RF power arriving at the cold-stage attenuator
        p_after_coax = p_curr * float(np.exp(-2.0 * alpha_np * seg.length_m))
        a_lin = db_to_linear_power(seg.cold_stage_atten_db)
        p_after_atten = p_after_coax / a_lin
        p_atten_diss = p_after_coax - p_after_atten

        n_after = n_chain[idx + 1]
        t_eff = effective_noise_temperature(freq_hz, n_after)

        summaries.append(
            StageSummary(
                stage_name=seg.name,
                t_cold_k=seg.t_cold_k,
                material_key=seg.material_key,
                passive_plus_coax_rf_load_w=res.q_cold_out_w,
                coax_rf_dissipated_w=res.q_rf_total_w,
                attenuator_rf_dissipated_w=p_atten_diss,
                total_cold_stage_load_w=res.q_cold_out_w + p_atten_diss,
                p_rf_out_w=p_after_atten,
                n_photons_after_stage=n_after,
                t_eff_noise_k=t_eff,
                pde_result=res,
            )
        )
        p_curr = p_after_atten

    return summaries
