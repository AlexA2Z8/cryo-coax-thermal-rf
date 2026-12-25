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
from .stage_coupling import PlateCooling, StageNode, solve_stage_temperatures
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
    cold_plate_cooling: PlateCooling | None = None


@dataclass(frozen=True)
class StageSummary:
    """Thermal and RF budget summary at the cold end of a stage segment.

    ``total_cold_stage_load_w`` is the heat arriving from the warmer side (coax plus
    attenuator). ``net_stage_load_w`` also subtracts the heat leaving into the next colder
    segment, which is negative when RF heating drives heat back up into this stage.
    Compare ``net_stage_load_w`` (per line) with the stage's cooling power.

    ``t_cold_k`` is the nominal plate temperature, ``t_plate_k`` the solved one, and
    ``t_cold_actual_k`` the attenuator-body temperature, ``delta_t_clamp_k`` above the plate.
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
    t_plate_k: float = 0.0


def default_dilution_fridge_line() -> list[StageSegment]:
    """Standard 5-stage drive line (300 K -> 50 K -> 4 K -> 0.8 K -> 0.1 K -> 10 mK)."""
    return [
        StageSegment("50K Stage", t_hot_k=300.0, t_cold_k=50.0, length_m=0.25, material_key="SS304", cold_stage_atten_db=0.0),
        StageSegment("4K Stage", t_hot_k=50.0, t_cold_k=4.0, length_m=0.25, material_key="SS304", cold_stage_atten_db=20.0),
        StageSegment("Still (0.8K)", t_hot_k=4.0, t_cold_k=0.8, length_m=0.20, material_key="SS304", cold_stage_atten_db=0.0),
        StageSegment("CP (0.1K)", t_hot_k=0.8, t_cold_k=0.1, length_m=0.15, material_key="SS304", cold_stage_atten_db=20.0),
        StageSegment("MXC (10mK)", t_hot_k=0.1, t_cold_k=0.01, length_m=0.15, material_key="NbTi", cold_stage_atten_db=20.0),
    ]


def _validate_line(segments: list[StageSegment], p_rf_in_w: float, n_lines: int) -> None:
    """Reject inputs that would otherwise give silently wrong results."""
    if not segments:
        raise ValueError("segments must be non-empty.")
    if not np.isfinite(p_rf_in_w) or p_rf_in_w < 0.0:
        raise ValueError("p_rf_in_w must be finite and non-negative.")
    if n_lines < 1 or int(n_lines) != n_lines:
        raise ValueError("n_lines must be a positive integer.")
    for warmer, colder in zip(segments, segments[1:]):
        if not np.isclose(warmer.t_cold_k, colder.t_hot_k, rtol=1e-9, atol=0.0):
            raise ValueError(
                f"Segment '{colder.name}' has t_hot_k={colder.t_hot_k} K but the preceding "
                f"segment '{warmer.name}' has t_cold_k={warmer.t_cold_k} K; they share a plate."
            )


def _check_solution(seg: StageSegment, mat: CryoMaterial, res: ThermalSolveResult) -> None:
    """Raise if the segment left the superconducting state; warn on extrapolated k(T)."""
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
    n_lines: int = 1,
) -> list[StageSummary]:
    """Simulate coupled thermal conduction, RF Joule loss, and photon noise across all stages.

    When a segment specifies ``cold_clamp_conductance_w_per_k``, the attenuator's dissipated
    RF power flows through that finite boundary resistance together with coax heat load,
    raising ``t_cold_actual_k`` above the plate temperature. Both the stage attenuator's
    blackbody noise temperature and (if ``propagate_stage_temps=True``) the hot boundary of
    the next colder coax segment use ``t_cold_actual_k``. Otherwise the next segment starts
    at the plate temperature.

    When a segment specifies ``cold_plate_cooling``, its plate warms until cooling power
    matches the net load of ``n_lines`` identical lines plus any background load. Plates
    without a cooling curve stay at ``t_cold_k``. All loads in the result are per line.

    All stage temperatures are solved together, so heat passed on to the next segment is
    included in every clamp and plate balance.

    ``freq_hz`` is the frequency at which photon noise is evaluated. The RF drive that heats
    the line is at ``drive_freq_hz``, which defaults to ``freq_hz``; set it explicitly to
    sweep the noise frequency at fixed heating.

    Photon noise includes attenuation and thermal emission distributed along each coax.

    Raises ``ValueError`` for invalid power, line count or mismatched adjacent plate
    temperatures, or if a superconducting segment reaches its critical temperature, and
    ``RuntimeError`` if a thermal solve does not converge. Warns if a segment's temperature
    leaves the range of its conductivity data.
    """
    _validate_line(segments, p_rf_in_w, n_lines)

    # RF power along the line does not depend on temperature, so it is fixed up front.
    f_drive = freq_hz if drive_freq_hz is None else drive_freq_hz
    materials = [get_material(seg.material_key) for seg in segments]
    alphas = [atten_db_per_m_to_neper_per_m(m.rf_attenuation_db_per_m(f_drive)) for m in materials]
    p_in, p_atten_diss, p_out = [], [], []
    p_curr = float(p_rf_in_w)
    for seg, alpha in zip(segments, alphas):
        p_in.append(p_curr)
        p_after_coax = p_curr * float(np.exp(-2.0 * alpha * seg.length_m))
        p_curr = p_after_coax / db_to_linear_power(seg.cold_stage_atten_db)
        p_atten_diss.append(p_after_coax - p_curr)
        p_out.append(p_curr)

    pde_results: dict[tuple[int, float, float], ThermalSolveResult] = {}

    def solve_pde(idx: int, t_hot: float, t_cold: float) -> ThermalSolveResult:
        key = (idx, t_hot, t_cold)
        if key not in pde_results:
            seg, mat, alpha, p0 = segments[idx], materials[idx], alphas[idx], p_in[idx]
            res = solve_1d_thermal_pde(
                length_m=seg.length_m,
                area_m2=seg.geometry.metal_area_m2,
                t_hot_k=t_hot,
                t_cold_k=t_cold,
                k_func=mat.thermal_conductivity,
                dk_dt_func=mat.dk_dt,
                q_prime_func=lambda x: 2.0 * alpha * p0 * np.exp(-2.0 * alpha * x),
                n_nodes=n_nodes,
            )
            if not res.converged:
                raise RuntimeError(
                    f"Thermal solve for segment '{seg.name}' did not converge in {res.iterations} iterations."
                )
            pde_results[key] = res
        return pde_results[key]

    def solve_segment(idx: int, t_hot: float, t_cold: float) -> tuple[float, float, float, float]:
        res = solve_pde(idx, t_hot, t_cold)
        # The heating is independent of T, so perturbations of k(T)*dT/dx are uniform in x and
        # both end fluxes share the same exact sensitivities.
        area_per_length = segments[idx].geometry.metal_area_m2 / segments[idx].length_m
        k_hot, k_cold = materials[idx].thermal_conductivity(np.array([t_hot, t_cold]))
        return res.q_hot_in_w, res.q_cold_out_w, area_per_length * k_hot, -area_per_length * k_cold

    t_junction, t_plate = solve_stage_temperatures(
        [
            StageNode(
                t_nominal_k=seg.t_cold_k,
                atten_heat_w=heat,
                clamp_conductance_w_per_k=seg.cold_clamp_conductance_w_per_k,
                clamp_exponent=seg.cold_bc_exponent,
                cooling=seg.cold_plate_cooling,
            )
            for seg, heat in zip(segments, p_atten_diss)
        ],
        t_hot_k=segments[0].t_hot_k,
        solve_segment=solve_segment,
        n_lines=n_lines,
        propagate=propagate_stage_temps,
    )

    summaries: list[StageSummary] = []
    n_curr = bose_einstein_occupation(freq_hz, segments[0].t_hot_k)
    t_hot = segments[0].t_hot_k
    for idx, (seg, mat) in enumerate(zip(segments, materials)):
        t_cold, plate = float(t_junction[idx]), float(t_plate[idx])
        res = solve_pde(idx, t_hot, t_cold)
        _check_solution(seg, mat, res)
        if summaries:
            prev = summaries[-1]
            summaries[-1] = replace(
                prev, net_stage_load_w=prev.total_cold_stage_load_w - res.q_hot_in_w
            )

        a_lin = db_to_linear_power(seg.cold_stage_atten_db)
        alpha_noise = atten_db_per_m_to_neper_per_m(mat.rf_attenuation_db_per_m(freq_hz))
        n_curr = propagate_photons_through_coax(freq_hz, n_curr, alpha_noise, res.x_m, res.temp_k)
        n_stage_eq = bose_einstein_occupation(freq_hz, t_cold)
        n_curr = float((n_curr / a_lin) + (1.0 - 1.0 / a_lin) * n_stage_eq)

        total_load = res.q_cold_out_w + p_atten_diss[idx]
        summaries.append(
            StageSummary(
                stage_name=seg.name,
                t_cold_k=seg.t_cold_k,
                material_key=seg.material_key,
                passive_plus_coax_rf_load_w=res.q_cold_out_w,
                coax_rf_dissipated_w=res.q_rf_total_w,
                attenuator_rf_dissipated_w=p_atten_diss[idx],
                total_cold_stage_load_w=total_load,
                net_stage_load_w=total_load,
                p_rf_out_w=p_out[idx],
                n_photons_after_stage=n_curr,
                t_eff_noise_k=effective_noise_temperature(freq_hz, n_curr),
                pde_result=replace(res, delta_t_clamp_k=t_cold - plate),
                t_cold_actual_k=t_cold,
                delta_t_clamp_k=t_cold - plate,
                t_plate_k=plate,
            )
        )
        t_hot = t_cold if propagate_stage_temps else plate

    return summaries
