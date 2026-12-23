"""End-to-end multi-stage dilution refrigerator coaxial line simulator."""

from __future__ import annotations

from dataclasses import dataclass, replace
import warnings

import numpy as np

from .materials import CryoMaterial, get_material
from .rf_noise import (
    atten_db_per_m_to_neper_per_m,
    bose_einstein_occupation,
    db_to_linear_power,
    effective_noise_temperature,
    propagate_photons_through_coax,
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
    cold_clamp_conductance_w_per_k: float | None = None
    cold_bc_exponent: float = 1.0


@dataclass(frozen=True)
class StageSummary:
    """Thermal and RF budget summary at the cold end of a stage segment.

    ``total_cold_stage_load_w`` is the heat arriving from the warmer side (coax plus
    attenuator). ``net_stage_load_w`` also subtracts the heat leaving into the next colder
    segment, which is negative when RF heating drives heat back up into this stage.
    Compare ``net_stage_load_w`` with the stage's cooling power.
    """

    stage_name: str
    t_cold_k: float
    material_key: str
    passive_plus_coax_rf_load_w: float
    coax_rf_dissipated_w: float
    attenuator_rf_dissipated_w: float
    total_cold_stage_load_w: float
    net_stage_load_w: float
    p_rf_out_w: float
    n_photons_after_stage: float
    t_eff_noise_k: float
    pde_result: ThermalSolveResult
    t_cold_actual_k: float = 0.0
    delta_t_clamp_k: float = 0.0


def default_dilution_fridge_line() -> list[StageSegment]:
    """Standard 5-stage drive line (300 K -> 50 K -> 4 K -> 0.8 K -> 0.1 K -> 10 mK)."""
    return [
        StageSegment("50K Stage", t_hot_k=300.0, t_cold_k=50.0, length_m=0.25, material_key="SS304", cold_stage_atten_db=0.0),
        StageSegment("4K Stage", t_hot_k=50.0, t_cold_k=4.0, length_m=0.25, material_key="SS304", cold_stage_atten_db=20.0),
        StageSegment("Still (0.8K)", t_hot_k=4.0, t_cold_k=0.8, length_m=0.20, material_key="SS304", cold_stage_atten_db=0.0),
        StageSegment("CP (0.1K)", t_hot_k=0.8, t_cold_k=0.1, length_m=0.15, material_key="SS304", cold_stage_atten_db=20.0),
        StageSegment("MXC (10mK)", t_hot_k=0.1, t_cold_k=0.01, length_m=0.15, material_key="NbTi", cold_stage_atten_db=20.0),
    ]


def _validate_line(segments: list[StageSegment], p_rf_in_w: float) -> None:
    """Reject inputs that would otherwise give silently wrong results."""
    if not segments:
        raise ValueError("segments must be non-empty.")
    if not np.isfinite(p_rf_in_w) or p_rf_in_w < 0.0:
        raise ValueError("p_rf_in_w must be finite and non-negative.")
    for warmer, colder in zip(segments, segments[1:]):
        if not np.isclose(warmer.t_cold_k, colder.t_hot_k, rtol=1e-9, atol=0.0):
            raise ValueError(
                f"Segment '{colder.name}' has t_hot_k={colder.t_hot_k} K but the preceding "
                f"segment '{warmer.name}' has t_cold_k={warmer.t_cold_k} K; they share a plate."
            )


def _check_solution(seg: StageSegment, mat: CryoMaterial, res: ThermalSolveResult) -> None:
    """Raise if the solve failed or left the superconducting state; warn on extrapolated k(T)."""
    if not res.converged:
        raise RuntimeError(
            f"Thermal solve for segment '{seg.name}' did not converge in {res.iterations} iterations."
        )
    t_min, t_max = float(np.min(res.temp_k)), float(np.max(res.temp_k))
    if mat.is_superconducting and mat.tc_k is not None and t_max >= mat.tc_k:
        raise ValueError(
            f"Segment '{seg.name}' reaches {t_max:.4g} K, at or above the {seg.material_key} critical "
            f"temperature ({mat.tc_k:g} K). Its RF loss is only known in the superconducting state."
        )
    if t_min < mat.t_grid_k[0] * (1.0 - 1e-9) or t_max > mat.t_grid_k[-1] * (1.0 + 1e-9):
        warnings.warn(
            f"Segment '{seg.name}' spans {t_min:.4g}-{t_max:.4g} K, outside the {seg.material_key} "
            f"conductivity data ({mat.t_grid_k[0]:g}-{mat.t_grid_k[-1]:g} K); k(T) is extrapolated.",
            UserWarning,
            stacklevel=3,
        )


def simulate_cryo_line(
    segments: list[StageSegment],
    p_rf_in_w: float = 1e-3,
    freq_hz: float = 5.0e9,
    n_nodes: int = 101,
    propagate_stage_temps: bool = True,
    drive_freq_hz: float | None = None,
) -> list[StageSummary]:
    """Simulate coupled thermal conduction, RF Joule loss, and photon noise across all stages.

    When a segment specifies ``cold_clamp_conductance_w_per_k``, the attenuator's dissipated
    RF power flows through that finite boundary resistance together with coax heat load,
    raising ``t_cold_actual_k`` above the nominal plate temperature ``t_cold_k``. Both the
    stage attenuator's blackbody noise temperature and (if ``propagate_stage_temps=True``)
    the hot boundary of the next colder coax segment use ``t_cold_actual_k``.

    ``freq_hz`` is the frequency at which photon noise is evaluated. The RF drive that heats
    the line is at ``drive_freq_hz``, which defaults to ``freq_hz``; set it explicitly to
    sweep the noise frequency at fixed heating.

    Photon noise includes attenuation and thermal emission distributed along each coax.

    Segments are solved from warm to cold in one pass, so heat drawn by the next segment
    appears in ``net_stage_load_w`` but does not feed back into a finite clamp's temperature.

    Raises ``ValueError`` for invalid power or mismatched adjacent plate temperatures, or
    if a superconducting segment reaches its critical temperature, and ``RuntimeError`` if a
    thermal solve does not converge. Warns if a segment's temperature leaves the range of
    its conductivity data.
    """
    _validate_line(segments, p_rf_in_w)

    f_drive = freq_hz if drive_freq_hz is None else drive_freq_hz
    summaries: list[StageSummary] = []
    p_curr = float(p_rf_in_w)
    t_hot_next = segments[0].t_hot_k
    n_curr = bose_einstein_occupation(freq_hz, segments[0].t_hot_k)

    for idx, seg in enumerate(segments):
        mat = get_material(seg.material_key)
        alpha_np = atten_db_per_m_to_neper_per_m(mat.rf_attenuation_db_per_m(f_drive))
        alpha_noise_np = atten_db_per_m_to_neper_per_m(mat.rf_attenuation_db_per_m(freq_hz))

        p_after_coax = p_curr * float(np.exp(-2.0 * alpha_np * seg.length_m))
        a_lin = db_to_linear_power(seg.cold_stage_atten_db)
        p_after_atten = p_after_coax / a_lin
        p_atten_diss = p_after_coax - p_after_atten

        t_hot_eff = t_hot_next if (idx > 0 and propagate_stage_temps) else seg.t_hot_k

        def q_prime(x_arr: np.ndarray, p0: float = p_curr, a: float = alpha_np) -> np.ndarray:
            return 2.0 * a * p0 * np.exp(-2.0 * a * x_arr)

        use_robin = seg.cold_clamp_conductance_w_per_k is not None
        res = solve_1d_thermal_pde(
            length_m=seg.length_m,
            area_m2=seg.geometry.metal_area_m2,
            t_hot_k=t_hot_eff,
            t_cold_k=seg.t_cold_k,
            k_func=mat.thermal_conductivity,
            dk_dt_func=mat.dk_dt,
            q_prime_func=q_prime,
            n_nodes=n_nodes,
            g_cold_w_per_k=seg.cold_clamp_conductance_w_per_k,
            cold_bc_exponent=seg.cold_bc_exponent,
            cold_heat_input_w=p_atten_diss if use_robin else 0.0,
        )
        _check_solution(seg, mat, res)
        if summaries:
            prev = summaries[-1]
            summaries[-1] = replace(
                prev, net_stage_load_w=prev.total_cold_stage_load_w - res.q_hot_in_w
            )

        t_cold_actual = float(res.temp_k[-1])
        coax_load = (res.q_cold_out_w - p_atten_diss) if use_robin else res.q_cold_out_w
        total_load = res.q_cold_out_w if use_robin else (res.q_cold_out_w + p_atten_diss)

        n_curr = propagate_photons_through_coax(freq_hz, n_curr, alpha_noise_np, res.x_m, res.temp_k)
        n_stage_eq = bose_einstein_occupation(freq_hz, t_cold_actual)
        n_curr = float((n_curr / a_lin) + (1.0 - 1.0 / a_lin) * n_stage_eq)
        t_eff = effective_noise_temperature(freq_hz, n_curr)

        summaries.append(
            StageSummary(
                stage_name=seg.name,
                t_cold_k=seg.t_cold_k,
                material_key=seg.material_key,
                passive_plus_coax_rf_load_w=coax_load,
                coax_rf_dissipated_w=res.q_rf_total_w,
                attenuator_rf_dissipated_w=p_atten_diss,
                total_cold_stage_load_w=total_load,
                net_stage_load_w=total_load,
                p_rf_out_w=p_after_atten,
                n_photons_after_stage=n_curr,
                t_eff_noise_k=t_eff,
                pde_result=res,
                t_cold_actual_k=t_cold_actual,
                delta_t_clamp_k=float(t_cold_actual - seg.t_cold_k),
            )
        )
        p_curr = p_after_atten
        t_hot_next = t_cold_actual

    return summaries
