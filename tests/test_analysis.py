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


# --- Frequency- and Tc-dependent loss ---------------------------------------

def test_coax_dissipation_follows_frequency_scaled_loss() -> None:
    seg = StageSegment("4K Stage", 50.0, 4.0, 0.25, "SS304")
    out = simulate_cryo_line([seg], p_rf_in_w=1e-3, freq_hz=20.0e9)[0]
    loss_db = 15.0 * 0.25  # 7.5 dB/m at 5 GHz doubles at 20 GHz
    assert np.isclose(out.p_rf_out_w, 1e-3 * 10.0 ** (-loss_db / 10.0), rtol=1e-12)
    assert np.isclose(out.coax_rf_dissipated_w, 1e-3 - out.p_rf_out_w, rtol=1e-4)


def test_noise_frequency_does_not_change_heating_at_fixed_drive_frequency() -> None:
    line = default_dilution_fridge_line()
    low = simulate_cryo_line(line, freq_hz=1.0e9, drive_freq_hz=5.0e9)
    high = simulate_cryo_line(line, freq_hz=15.0e9, drive_freq_hz=5.0e9)
    assert [s.net_stage_load_w for s in low] == [s.net_stage_load_w for s in high]


def test_cable_noise_loss_uses_noise_frequency() -> None:
    # Undriven, so the temperature profile is identical and only the photon loss could differ.
    seg = StageSegment("4K Stage", 50.0, 4.0, 0.25, "SS304")
    ref = simulate_cryo_line([seg], p_rf_in_w=0.0, freq_hz=20.0e9)[0]
    out = simulate_cryo_line([seg], p_rf_in_w=0.0, freq_hz=20.0e9, drive_freq_hz=1.0e9)[0]
    assert out.n_photons_after_stage == ref.n_photons_after_stage


def test_superconducting_segment_above_tc_raises() -> None:
    seg = StageSegment("4K Stage", 50.0, 4.0, 0.25, "NbTi")
    with pytest.raises(ValueError, match="4K Stage.*NbTi.*9.2"):
        simulate_cryo_line([seg])


def test_superconducting_segment_heated_above_tc_raises() -> None:
    # Both plates are below Tc; an almost isolated clamp lets the attenuator heat past it.
    seg = StageSegment(
        "MXC", 4.0, 0.8, 0.15, "NbTi", cold_stage_atten_db=20.0, cold_clamp_conductance_w_per_k=1e-9
    )
    with pytest.raises(ValueError, match="MXC.*NbTi"):
        simulate_cryo_line([seg], p_rf_in_w=1e-3)
