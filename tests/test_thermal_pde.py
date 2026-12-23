import numpy as np
import pytest

from cryo_coax.analysis import StageSegment, default_dilution_fridge_line, simulate_cryo_line
from cryo_coax.materials import get_material
from cryo_coax.thermal_pde import (
    analytical_constant_k_exponential_q,
    analytical_constant_k_uniform_q,
    analytical_constant_k_uniform_q_robin,
    eph_linearized_conductance,
    kapitza_linearized_conductance,
    passive_conduction_integral,
    solve_1d_thermal_pde,
)


def test_constant_k_uniform_q_matches_analytical_exactly() -> None:
    length_m = 0.25
    area_m2 = 2.0e-6
    k_const = 5.0
    t_hot, t_cold = 50.0, 4.0
    q_const = 0.05  # W/m

    res = solve_1d_thermal_pde(
        length_m=length_m,
        area_m2=area_m2,
        t_hot_k=t_hot,
        t_cold_k=t_cold,
        k_func=lambda t: np.full_like(t, k_const, dtype=float),
        dk_dt_func=lambda t: np.zeros_like(t, dtype=float),
        q_prime_func=lambda x: np.full_like(x, q_const, dtype=float),
        n_nodes=51,
    )
    assert res.converged
    t_exact = analytical_constant_k_uniform_q(res.x_m, length_m, area_m2, k_const, t_hot, t_cold, q_const)
    assert np.allclose(res.temp_k, t_exact, rtol=1e-11, atol=1e-11)
    assert abs(res.energy_balance_residual_w) < 1e-13


def test_second_order_spatial_convergence_exponential_heating() -> None:
    length_m = 0.30
    area_m2 = 1.8e-6
    k_const = 2.0
    t_hot, t_cold = 50.0, 4.0
    p_in = 0.05
    alpha = 4.0  # Np/m

    errors = []
    grid_sizes = [21, 41, 81, 161]
    for n in grid_sizes:
        res = solve_1d_thermal_pde(
            length_m=length_m,
            area_m2=area_m2,
            t_hot_k=t_hot,
            t_cold_k=t_cold,
            k_func=lambda t: np.full_like(t, k_const, dtype=float),
            dk_dt_func=lambda t: np.zeros_like(t, dtype=float),
            q_prime_func=lambda x: 2.0 * alpha * p_in * np.exp(-2.0 * alpha * x),
            n_nodes=n,
        )
        assert res.converged
        t_exact = analytical_constant_k_exponential_q(
            res.x_m, length_m, area_m2, k_const, t_hot, t_cold, p_in, alpha
        )
        errors.append(float(np.max(np.abs(res.temp_k - t_exact))))

    rates = [np.log2(errors[i] / errors[i + 1]) for i in range(len(errors) - 1)]
    assert all(r > 1.95 for r in rates), f"Expected O(h^2) convergence, got rates {rates}"


def test_nonlinear_zero_drive_matches_conductivity_integral() -> None:
    mat = get_material("SS304")
    length_m = 0.25
    area_m2 = 1.8e-6
    t_hot, t_cold = 300.0, 50.0

    q_exact = passive_conduction_integral(length_m, area_m2, t_hot, t_cold, mat.thermal_conductivity)
    res = solve_1d_thermal_pde(
        length_m=length_m,
        area_m2=area_m2,
        t_hot_k=t_hot,
        t_cold_k=t_cold,
        k_func=mat.thermal_conductivity,
        dk_dt_func=mat.dk_dt,
        q_prime_func=None,
        n_nodes=201,
    )
    assert res.converged
    assert np.isclose(res.q_cold_out_w, q_exact, rtol=1e-4)
    assert np.isclose(res.q_hot_in_w, q_exact, rtol=1e-4)
    assert abs(res.energy_balance_residual_w) < 1e-13


def test_robin_bc_matches_analytical_exactly() -> None:
    length_m = 0.20
    area_m2 = 1.8e-6
    k_const = 2.5
    t_hot, t_cold = 0.10, 0.01
    q_const = 1.0e-7
    g_clamp = 5.0e-6
    q_atten = 2.0e-8

    res = solve_1d_thermal_pde(
        length_m=length_m,
        area_m2=area_m2,
        t_hot_k=t_hot,
        t_cold_k=t_cold,
        k_func=lambda t: np.full_like(t, k_const, dtype=float),
        dk_dt_func=lambda t: np.zeros_like(t, dtype=float),
        q_prime_func=lambda x: np.full_like(x, q_const, dtype=float),
        n_nodes=51,
        g_cold_w_per_k=g_clamp,
        cold_bc_exponent=1.0,
        cold_heat_input_w=q_atten,
    )
    assert res.converged
    t_exact = analytical_constant_k_uniform_q_robin(
        res.x_m, length_m, area_m2, k_const, t_hot, t_cold, q_const, g_clamp, q_atten
    )
    assert np.allclose(res.temp_k, t_exact, rtol=1e-11, atol=1e-11)
    assert np.isclose(res.delta_t_clamp_k, t_exact[-1] - t_cold, rtol=1e-11)
    assert abs(res.energy_balance_residual_w) < 1e-17


def test_robin_bc_recovers_dirichlet_limit() -> None:
    mat = get_material("SS304")
    length_m = 0.25
    area_m2 = 1.8e-6
    t_hot, t_cold = 50.0, 4.0
    q_rf = lambda x: 2.0 * 0.86 * 1e-2 * np.exp(-2.0 * 0.86 * x)

    res_dir = solve_1d_thermal_pde(
        length_m, area_m2, t_hot, t_cold,
        mat.thermal_conductivity, mat.dk_dt, q_rf, n_nodes=101,
    )
    res_rob = solve_1d_thermal_pde(
        length_m, area_m2, t_hot, t_cold,
        mat.thermal_conductivity, mat.dk_dt, q_rf, n_nodes=101,
        g_cold_w_per_k=1e5,
        cold_bc_exponent=1.0,
    )
    assert res_dir.converged and res_rob.converged
    assert np.allclose(res_rob.temp_k, res_dir.temp_k, rtol=1e-8, atol=1e-8)
    assert np.isclose(res_rob.q_cold_out_w, res_dir.q_cold_out_w, rtol=1e-8)
    assert res_rob.delta_t_clamp_k < 1e-7


def test_robin_bc_recovers_adiabatic_neumann_limit() -> None:
    length_m = 0.20
    area_m2 = 2.0e-6
    k_const = 4.0
    t_hot, t_cold = 4.0, 0.8
    q_const = 1.0e-4

    res = solve_1d_thermal_pde(
        length_m, area_m2, t_hot, t_cold,
        k_func=lambda t: np.full_like(t, k_const, dtype=float),
        dk_dt_func=lambda t: np.zeros_like(t, dtype=float),
        q_prime_func=lambda x: np.full_like(x, q_const, dtype=float),
        n_nodes=41,
        g_cold_w_per_k=0.0,
    )
    assert res.converged
    t_expected_end = t_hot + (q_const * length_m ** 2) / (2.0 * area_m2 * k_const)
    assert np.isclose(res.temp_k[-1], t_expected_end, rtol=1e-10)
    assert abs(res.q_cold_out_w) < 1e-16


@pytest.mark.parametrize("exponent,coeff", [(4.0, 2.0e-4), (5.0, 5.0e-3)])
def test_kapitza_and_eph_power_laws_conserve_energy(exponent: float, coeff: float) -> None:
    mat = get_material("NbTi")
    t_plate = 0.01
    q_atten = 20e-9
    g_ref = (
        kapitza_linearized_conductance(coeff, t_plate)
        if exponent == 4.0
        else eph_linearized_conductance(coeff, t_plate)
    )

    res = solve_1d_thermal_pde(
        length_m=0.15,
        area_m2=1.8e-6,
        t_hot_k=0.10,
        t_cold_k=t_plate,
        k_func=mat.thermal_conductivity,
        dk_dt_func=mat.dk_dt,
        q_prime_func=None,
        n_nodes=81,
        g_cold_w_per_k=g_ref,
        cold_bc_exponent=exponent,
        cold_heat_input_w=q_atten,
    )
    assert res.converged
    assert abs(res.energy_balance_residual_w) < 1e-15
    t_check = (t_plate ** exponent + res.q_cold_out_w / coeff) ** (1.0 / exponent)
    assert np.isclose(res.temp_k[-1], t_check, rtol=1e-10)


def test_imperfect_thermalization_raises_noise_floor() -> None:
    base_line = default_dilution_fridge_line()
    base = simulate_cryo_line(base_line, p_rf_in_w=1e-3, freq_hz=5.0e9)

    c_k = 2.0e-4
    g_mxc = kapitza_linearized_conductance(c_k, 0.01)
    imp_line = list(base_line)
    mxc = imp_line[-1]
    imp_line[-1] = StageSegment(
        mxc.name, mxc.t_hot_k, mxc.t_cold_k, mxc.length_m, mxc.material_key,
        mxc.cold_stage_atten_db, mxc.geometry,
        cold_clamp_conductance_w_per_k=g_mxc,
        cold_bc_exponent=4.0,
    )
    imp = simulate_cryo_line(imp_line, p_rf_in_w=1e-3, freq_hz=5.0e9)

    assert imp[-1].t_cold_actual_k > base[-1].t_cold_actual_k + 0.05
    assert imp[-1].n_photons_after_stage > base[-1].n_photons_after_stage
    assert imp[-1].t_eff_noise_k > base[-1].t_eff_noise_k
    assert np.isclose(imp[-1].total_cold_stage_load_w, base[-1].total_cold_stage_load_w, rtol=1e-2)
