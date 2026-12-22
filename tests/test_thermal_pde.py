import numpy as np
import pytest

from cryo_coax.materials import get_material
from cryo_coax.thermal_pde import (
    analytical_constant_k_exponential_q,
    analytical_constant_k_uniform_q,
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

    # Halving h should reduce max error by ~4x (O(h^2))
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
