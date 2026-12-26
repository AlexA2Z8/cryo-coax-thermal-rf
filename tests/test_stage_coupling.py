"""Coupled stage solve: finite clamps on any stage and plates that warm under load."""

import dataclasses

import numpy as np
import pytest
from scipy.optimize import brentq

import cryo_coax
from cryo_coax.analysis import CoaxGeometry, StageSegment, default_dilution_fridge_line, simulate_cryo_line
from cryo_coax.materials import get_material
from cryo_coax.thermal_pde import passive_conduction_integral, solve_1d_thermal_pde


def _cooling(**overrides):
    params = dict(t_base_k=0.075, t_ref_k=0.2, cooling_power_at_ref_w=2.5e-4, exponent=2.0)
    return cryo_coax.PlateCooling(**{**params, **overrides})


def _line_with(changes: dict[int, dict]) -> list[StageSegment]:
    line = default_dilution_fridge_line()
    for idx, fields in changes.items():
        line[idx] = dataclasses.replace(line[idx], **fields)
    return line


def _fully_coupled_line() -> list[StageSegment]:
    """Every plate has a cooling curve; the CP and MXC attenuators also have finite clamps."""
    return _line_with({
        0: dict(cold_plate_cooling=_cooling(t_base_k=35.0, t_ref_k=50.0, cooling_power_at_ref_w=30.0, exponent=1.0)),
        1: dict(cold_plate_cooling=_cooling(t_base_k=3.0, t_ref_k=4.2, cooling_power_at_ref_w=1.5, exponent=1.0)),
        2: dict(cold_plate_cooling=_cooling(t_base_k=0.7, t_ref_k=0.9, cooling_power_at_ref_w=0.03)),
        3: dict(cold_plate_cooling=_cooling(), cold_clamp_conductance_w_per_k=2e-5),
        4: dict(
            cold_plate_cooling=_cooling(t_base_k=0.01, t_ref_k=0.02, cooling_power_at_ref_w=2e-5),
            cold_clamp_conductance_w_per_k=1e-8, cold_bc_exponent=5.0,
        ),
    })


# --- Cooling curve ----------------------------------------------------------

def test_cooling_power_is_zero_at_base_and_rated_at_reference() -> None:
    cooling = _cooling()
    assert cooling.cooling_power_w(0.075) == 0.0
    assert np.isclose(cooling.cooling_power_w(0.2), 2.5e-4, rtol=1e-12)


@pytest.mark.parametrize("bad", [
    dict(t_base_k=0.0), dict(t_ref_k=0.05), dict(cooling_power_at_ref_w=0.0),
    dict(exponent=0.0), dict(background_load_w=-1e-6),
])
def test_invalid_cooling_curve_raises(bad: dict) -> None:
    with pytest.raises(ValueError):
        _cooling(**bad)


# --- Clamps -----------------------------------------------------------------

def test_final_stage_clamp_matches_standalone_robin_solve() -> None:
    seg = StageSegment("MXC", 0.1, 0.01, 0.15, "NbTi", 0.0, cold_clamp_conductance_w_per_k=1e-9, cold_bc_exponent=4.0)
    mat = get_material("NbTi")
    robin = solve_1d_thermal_pde(
        0.15, CoaxGeometry().metal_area_m2, 0.1, 0.01, mat.thermal_conductivity, mat.dk_dt,
        n_nodes=101, g_cold_w_per_k=1e-9, cold_bc_exponent=4.0,
    )
    out = simulate_cryo_line([seg], p_rf_in_w=0.0)[0]
    assert out.t_cold_actual_k > 0.011  # the clamp is actually limiting
    assert np.isclose(out.t_cold_actual_k, robin.temp_k[-1], rtol=1e-7)


def test_intermediate_clamp_carries_only_the_heat_left_after_the_next_segment() -> None:
    line = _line_with({3: dict(cold_clamp_conductance_w_per_k=1e-5), 4: dict(material_key="BeCu")})
    cp = simulate_cryo_line(line)[3]
    clamp_flux = 1e-5 * (cp.t_cold_actual_k - 0.1)
    assert np.isclose(clamp_flux, cp.net_stage_load_w, rtol=1e-6)


def test_next_segment_starts_at_clamped_temperature_unless_propagation_is_off() -> None:
    line = _line_with({3: dict(cold_clamp_conductance_w_per_k=1e-5)})
    coupled = simulate_cryo_line(line)
    anchored = simulate_cryo_line(line, propagate_stage_temps=False)
    assert coupled[4].pde_result.temp_k[0] == coupled[3].t_cold_actual_k > 0.2
    assert anchored[4].pde_result.temp_k[0] == 0.1


@pytest.mark.parametrize("bad", [
    dict(cold_clamp_conductance_w_per_k=-1.0),
    dict(cold_clamp_conductance_w_per_k=1.0, cold_bc_exponent=0.5),
])
def test_invalid_clamp_raises(bad: dict) -> None:
    with pytest.raises(ValueError):
        simulate_cryo_line(_line_with({4: bad}))


# --- Plates -----------------------------------------------------------------

def test_plate_temperature_matches_independent_root_find() -> None:
    cooling = _cooling(t_base_k=3.0, t_ref_k=5.0, cooling_power_at_ref_w=5e-3, exponent=1.5)
    seg = StageSegment("4K Stage", 50.0, 4.0, 0.25, "SS304", cold_plate_cooling=cooling)
    mat, area = get_material("SS304"), CoaxGeometry().metal_area_m2
    expected = brentq(
        lambda t: passive_conduction_integral(0.25, area, 50.0, t, mat.thermal_conductivity)
        - 5e-3 * (t**1.5 - 3.0**1.5) / (5.0**1.5 - 3.0**1.5),
        3.0, 5.0, xtol=1e-12,
    )
    out = simulate_cryo_line([seg], p_rf_in_w=0.0, n_nodes=401)[0]
    assert np.isclose(out.t_plate_k, expected, rtol=1e-5)
    assert out.t_cold_actual_k == out.t_plate_k


def test_background_load_alone_sets_plate_temperature() -> None:
    # The default MXC line load (~20 nW) is negligible next to a 250 uW background.
    line = _line_with({3: dict(cold_plate_cooling=_cooling(background_load_w=2.5e-4))})
    assert np.isclose(simulate_cryo_line(line, p_rf_in_w=0.0)[3].t_plate_k, 0.2, rtol=1e-3)


def test_plates_without_cooling_curve_stay_at_nominal_temperature() -> None:
    out = simulate_cryo_line(_line_with({3: dict(cold_plate_cooling=_cooling())}), n_lines=100)
    assert [s.t_plate_k for i, s in enumerate(out) if i != 3] == [50.0, 4.0, 0.8, 0.01]


@pytest.mark.parametrize("power", [0.0, 1e-3, 1e-2])
@pytest.mark.parametrize("n_lines", [1, 100])
def test_every_coupled_plate_balances_load_and_cooling(power: float, n_lines: int) -> None:
    line = _fully_coupled_line()
    out = simulate_cryo_line(line, p_rf_in_w=power, n_lines=n_lines)
    for seg, s in zip(line, out):
        cooling = seg.cold_plate_cooling.cooling_power_w(s.t_plate_k)
        assert np.isclose(n_lines * s.net_stage_load_w, cooling, rtol=1e-5), s.stage_name


def test_clamp_law_uses_the_warmed_plate() -> None:
    line = _fully_coupled_line()
    cp = simulate_cryo_line(line, p_rf_in_w=1e-2, n_lines=20)[3]
    assert cp.t_plate_k > 0.1
    assert np.isclose(cp.delta_t_clamp_k, cp.t_cold_actual_k - cp.t_plate_k, rtol=1e-12)
    assert np.isclose(2e-5 * cp.delta_t_clamp_k, cp.net_stage_load_w, rtol=1e-6)


def test_power_law_clamp_uses_the_warmed_plate() -> None:
    line = _fully_coupled_line()
    mxc = simulate_cryo_line(line, p_rf_in_w=1e-2, n_lines=100)[4]
    coeff = 1e-8 / (5.0 * 0.01**4)  # Q = coeff * (T^5 - T_plate^5), G_ref defined at nominal 10 mK
    assert mxc.t_plate_k > 0.011
    assert np.isclose(coeff * (mxc.t_cold_actual_k**5 - mxc.t_plate_k**5), mxc.net_stage_load_w, rtol=1e-6)


def test_coupled_line_closes_whole_line_energy_balance() -> None:
    out = simulate_cryo_line(_fully_coupled_line(), p_rf_in_w=1e-2, n_lines=20, n_nodes=401)
    energy_in = 1e-2 + out[0].pde_result.q_hot_in_w
    energy_out = sum(s.net_stage_load_w for s in out) + out[-1].p_rf_out_w
    assert np.isclose(energy_out, energy_in, rtol=1e-6)


def test_more_lines_warm_the_plate_and_raise_qubit_noise() -> None:
    line = _line_with({3: dict(cold_plate_cooling=_cooling())})
    few, many = simulate_cryo_line(line, n_lines=1), simulate_cryo_line(line, n_lines=200)
    assert many[3].t_plate_k > few[3].t_plate_k + 0.05
    assert many[4].n_photons_after_stage > few[4].n_photons_after_stage


@pytest.mark.parametrize("n_lines", [0, -1, 1.5])
def test_invalid_line_count_raises(n_lines: float) -> None:
    with pytest.raises(ValueError, match="n_lines"):
        simulate_cryo_line(default_dilution_fridge_line(), n_lines=n_lines)


def test_stiff_clamp_does_not_stall_the_other_stages(monkeypatch: pytest.MonkeyPatch) -> None:
    # Regression: one stiff power-law clamp used to throttle every stage's step (100+ PDE solves).
    import cryo_coax.analysis as analysis

    calls = []
    real = analysis.solve_1d_thermal_pde
    monkeypatch.setattr(analysis, "solve_1d_thermal_pde", lambda *a, **k: calls.append(1) or real(*a, **k))
    simulate_cryo_line(_fully_coupled_line(), p_rf_in_w=1e-2, n_lines=20)
    assert len(calls) < 80
