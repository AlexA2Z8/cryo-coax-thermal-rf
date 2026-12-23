"""Line-level tests: input validation, cable noise, and stage energy bookkeeping."""

import dataclasses
import functools
import warnings

import numpy as np
import pytest
from scipy.integrate import trapezoid

import cryo_coax.analysis as analysis
import cryo_coax.rf_noise as rf_noise
from cryo_coax.analysis import StageSegment, default_dilution_fridge_line, simulate_cryo_line
from cryo_coax.materials import get_material


# --- Validation -------------------------------------------------------------

@pytest.mark.parametrize("power", [-1e-3, float("nan"), float("inf")])
def test_invalid_rf_power_raises(power: float) -> None:
    with pytest.raises(ValueError, match="p_rf_in_w"):
        simulate_cryo_line(default_dilution_fridge_line(), p_rf_in_w=power)


def test_mismatched_adjacent_stage_temperatures_raise() -> None:
    line = default_dilution_fridge_line()
    line[1] = dataclasses.replace(line[1], t_hot_k=70.0)
    with pytest.raises(ValueError, match="4K Stage"):
        simulate_cryo_line(line)


def test_unconverged_solve_raises_and_names_stage(monkeypatch: pytest.MonkeyPatch) -> None:
    # The real solver, stopped after one Newton step.
    truncated = functools.partial(analysis.solve_1d_thermal_pde, max_iter=1)
    monkeypatch.setattr(analysis, "solve_1d_thermal_pde", truncated)
    with pytest.raises(RuntimeError, match="50K Stage"):
        simulate_cryo_line(default_dilution_fridge_line())


def test_temperature_outside_material_data_warns() -> None:
    # 1 W drive pushes the SS304 segment to ~590 K, beyond its 300 K data limit.
    with pytest.warns(UserWarning, match="50K Stage.*SS304"):
        simulate_cryo_line(default_dilution_fridge_line()[:1], p_rf_in_w=1.0)


def test_default_line_emits_no_warnings() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        simulate_cryo_line(default_dilution_fridge_line())


# --- Cable noise ------------------------------------------------------------

def test_isothermal_coax_matches_lumped_attenuator() -> None:
    f, t_phys, alpha, length = 5.0e9, 4.0, 0.9, 0.25
    x = np.linspace(0.0, length, 11)
    n_out = rf_noise.propagate_photons_through_coax(f, 1000.0, alpha, x, np.full_like(x, t_phys))
    lumped_db = rf_noise.DB_PER_NEPER * alpha * length
    a_lin = rf_noise.db_to_linear_power(lumped_db)
    expected = 1000.0 / a_lin + (1.0 - 1.0 / a_lin) * rf_noise.bose_einstein_occupation(f, t_phys)
    assert np.isclose(n_out, expected, rtol=1e-12)


def test_lossless_coax_adds_and_removes_no_photons() -> None:
    x = np.linspace(0.0, 0.25, 11)
    n_out = rf_noise.propagate_photons_through_coax(5.0e9, 12.5, 0.0, x, np.linspace(300.0, 50.0, 11))
    assert n_out == 12.5


def test_line_noise_includes_distributed_cable_loss_and_emission() -> None:
    f = 5.0e9
    seg = StageSegment("4K Stage", 50.0, 4.0, 0.25, "SS304", cold_stage_atten_db=0.0)
    out = simulate_cryo_line([seg], p_rf_in_w=1e-3, freq_hz=f, n_nodes=401)[0]

    # Independent quadrature of the transfer equation dn/dx = -2a (n - n_BE(T(x))).
    two_a = 2.0 * get_material("SS304").rf_atten_db_per_m_5ghz / rf_noise.DB_PER_NEPER
    x, temp = out.pde_result.x_m, out.pde_result.temp_k
    s = np.linspace(0.0, seg.length_m, 20001)
    n_local = [rf_noise.bose_einstein_occupation(f, float(t)) for t in np.interp(s, x, temp)]
    emitted = trapezoid(two_a * np.exp(-two_a * (seg.length_m - s)) * np.array(n_local), s)
    n_in = rf_noise.bose_einstein_occupation(f, seg.t_hot_k)
    expected = n_in * np.exp(-two_a * seg.length_m) + emitted
    assert np.isclose(out.n_photons_after_stage, expected, rtol=1e-5)


# --- Net stage loads --------------------------------------------------------

@pytest.mark.parametrize("power", [0.0, 1e-3, 5e-2])
def test_net_stage_loads_close_whole_line_energy_balance(power: float) -> None:
    out = simulate_cryo_line(default_dilution_fridge_line(), p_rf_in_w=power, n_nodes=401)
    energy_in = power + out[0].pde_result.q_hot_in_w
    energy_out = sum(s.net_stage_load_w for s in out) + out[-1].p_rf_out_w
    assert np.isclose(energy_out, energy_in, rtol=1e-6)


def test_heat_flowing_back_from_colder_segment_raises_net_load() -> None:
    out = simulate_cryo_line(default_dilution_fridge_line(), p_rf_in_w=5e-2)
    still, cp = out[2], out[3]
    assert cp.pde_result.q_hot_in_w < 0.0
    assert still.net_stage_load_w > still.total_cold_stage_load_w


def test_last_stage_net_load_equals_total_load() -> None:
    last = simulate_cryo_line(default_dilution_fridge_line())[-1]
    assert last.net_stage_load_w == last.total_cold_stage_load_w
