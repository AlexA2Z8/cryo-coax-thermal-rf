"""Conservative 1D nonlinear steady-state heat conduction PDE solver.

Solves the boundary value problem:
    -d/dx [ A * k(T) * dT/dx ] = q_prime(x),   x in [0, L]
    T(0) = T_hot,   T(L) = T_cold

using a node-centered finite-volume discretization with midpoint thermal
conductivity evaluation and damped Newton-Raphson iteration on a sparse
tridiagonal Jacobian.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import numpy as np
from scipy.integrate import quad
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve


@dataclass(frozen=True)
class ThermalSolveResult:
    """Solution and energy-balance diagnostics for a 1D thermal segment."""

    x_m: np.ndarray
    temp_k: np.ndarray
    q_hot_in_w: float
    q_cold_out_w: float
    q_rf_total_w: float
    energy_balance_residual_w: float
    iterations: int
    converged: bool


def solve_1d_thermal_pde(
    length_m: float,
    area_m2: float,
    t_hot_k: float,
    t_cold_k: float,
    k_func: Callable[[np.ndarray], np.ndarray],
    dk_dt_func: Callable[[np.ndarray], np.ndarray] | None = None,
    q_prime_func: Callable[[np.ndarray], np.ndarray] | None = None,
    n_nodes: int = 101,
    tol: float = 1e-12,
    max_iter: int = 50,
) -> ThermalSolveResult:
    """Solve steady-state 1D nonlinear heat conduction with optional RF Joule heating.

    Parameters
    ----------
    length_m : float
        Segment length L [m].
    area_m2 : float
        Effective metallic cross-sectional area A [m^2].
    t_hot_k, t_cold_k : float
        Dirichlet boundary temperatures at x=0 and x=L [K].
    k_func : callable
        Thermal conductivity k(T) [W/(m*K)] accepting a 1D NumPy array.
    dk_dt_func : callable, optional
        Derivative dk/dT [W/(m*K^2)]. If omitted, central finite differences are used.
    q_prime_func : callable, optional
        Linear volumetric heat source q'(x) [W/m]. Defaults to zero.
    n_nodes : int
        Total number of grid points including boundaries (must be >= 3).
    tol : float
        Relative infinity-norm tolerance for Newton residual convergence.
    max_iter : int
        Maximum Newton iterations.
    """
    if length_m <= 0.0 or area_m2 <= 0.0:
        raise ValueError("length_m and area_m2 must be strictly positive.")
    if t_hot_k <= 0.0 or t_cold_k <= 0.0:
        raise ValueError("Boundary temperatures must be strictly positive (in Kelvin).")
    if n_nodes < 3:
        raise ValueError("n_nodes must be at least 3.")

    x = np.linspace(0.0, length_m, n_nodes)
    h = length_m / (n_nodes - 1)
    q_vec = np.zeros_like(x) if q_prime_func is None else np.asarray(q_prime_func(x), dtype=float)

    if dk_dt_func is None:
        def dk_dt_eval(t_arr: np.ndarray) -> np.ndarray:
            eps = 1e-6 * np.maximum(t_arr, 1e-6)
            return (k_func(t_arr + eps) - k_func(t_arr - eps)) / (2.0 * eps)
    else:
        dk_dt_eval = dk_dt_func

    # Linear initial guess
    t = np.linspace(t_hot_k, t_cold_k, n_nodes)
    n_int = n_nodes - 2
    scale = area_m2 / (h * h)

    converged = False
    it = 0

    for it in range(1, max_iter + 1):
        t_mid = 0.5 * (t[:-1] + t[1:])
        k_mid = np.asarray(k_func(t_mid), dtype=float)
        dk_mid = np.asarray(dk_dt_eval(t_mid), dtype=float)

        # Conservative residual at interior nodes i = 1 .. n_nodes - 2:
        # R_i = (A / h^2) * [ -k_{i+1/2} (T_{i+1} - T_i) + k_{i-1/2} (T_i - T_{i-1}) ] - q'_i = 0
        flux_right = -k_mid[1:] * (t[2:] - t[1:-1])
        flux_left = -k_mid[:-1] * (t[1:-1] - t[:-2])
        res = scale * (flux_right - flux_left) - q_vec[1:-1]

        res_scale = max(float(np.max(np.abs(q_vec))), float(scale * np.max(k_mid) * abs(t_hot_k - t_cold_k)), 1e-18)
        if np.max(np.abs(res)) / res_scale < tol:
            converged = True
            break

        # Exact sparse tridiagonal Jacobian dR/dT_int
        dt_right = t[2:] - t[1:-1]
        dt_left = t[1:-1] - t[:-2]

        main_diag = scale * (
            k_mid[1:] - 0.5 * dk_mid[1:] * dt_right
            + k_mid[:-1] + 0.5 * dk_mid[:-1] * dt_left
        )
        upper_diag = scale * (-k_mid[1:] - 0.5 * dk_mid[1:] * dt_right)[:-1]
        lower_diag = scale * (-k_mid[:-1] + 0.5 * dk_mid[:-1] * dt_left)[1:]

        jac = diags([lower_diag, main_diag, upper_diag], offsets=[-1, 0, 1], shape=(n_int, n_int), format="csc")
        delta = spsolve(jac, -res)

        # Backtracking line search to guarantee T > 0 and monotone residual decrease
        alpha = 1.0
        res_norm = float(np.linalg.norm(res))
        while alpha > 1e-6:
            t_cand = t.copy()
            t_cand[1:-1] += alpha * delta
            if np.all(t_cand > 0.0):
                t_mid_c = 0.5 * (t_cand[:-1] + t_cand[1:])
                k_mid_c = np.asarray(k_func(t_mid_c), dtype=float)
                res_c = scale * (
                    -k_mid_c[1:] * (t_cand[2:] - t_cand[1:-1])
                    + k_mid_c[:-1] * (t_cand[1:-1] - t_cand[:-2])
                ) - q_vec[1:-1]
                if float(np.linalg.norm(res_c)) < res_norm or alpha < 1e-4:
                    t = t_cand
                    break
            alpha *= 0.5
        else:
            t[1:-1] += alpha * delta

    # Post-process exact discrete boundary fluxes including half-cells
    t_mid = 0.5 * (t[:-1] + t[1:])
    k_mid = np.asarray(k_func(t_mid), dtype=float)
    f_first = -area_m2 * k_mid[0] * (t[1] - t[0]) / h
    f_last = -area_m2 * k_mid[-1] * (t[-1] - t[-2]) / h

    q_hot_in = float(f_first - 0.5 * h * q_vec[0])
    q_cold_out = float(f_last + 0.5 * h * q_vec[-1])
    trapz_fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    q_rf_total = float(trapz_fn(q_vec, x))
    energy_res = float((q_cold_out - q_hot_in) - q_rf_total)

    return ThermalSolveResult(
        x_m=x,
        temp_k=t,
        q_hot_in_w=q_hot_in,
        q_cold_out_w=q_cold_out,
        q_rf_total_w=q_rf_total,
        energy_balance_residual_w=energy_res,
        iterations=it,
        converged=converged,
    )


def analytical_constant_k_uniform_q(
    x_m: np.ndarray,
    length_m: float,
    area_m2: float,
    k_const: float,
    t_hot_k: float,
    t_cold_k: float,
    q_prime_const: float,
) -> np.ndarray:
    """Exact analytical solution for constant k and uniform linear heating q'."""
    return (
        t_hot_k
        + (t_cold_k - t_hot_k) * (x_m / length_m)
        + (q_prime_const / (2.0 * area_m2 * k_const)) * x_m * (length_m - x_m)
    )


def analytical_constant_k_exponential_q(
    x_m: np.ndarray,
    length_m: float,
    area_m2: float,
    k_const: float,
    t_hot_k: float,
    t_cold_k: float,
    p_in_w: float,
    alpha_np_per_m: float,
) -> np.ndarray:
    """Exact analytical solution for constant k and exponential RF heating q'(x) = 2*a*P*exp(-2*a*x)."""
    if alpha_np_per_m <= 0.0 or p_in_w == 0.0:
        return t_hot_k + (t_cold_k - t_hot_k) * (x_m / length_m)
    coeff = p_in_w / (2.0 * alpha_np_per_m * area_m2 * k_const)
    # Particular solution: T_p(x) = -coeff * exp(-2*alpha*x)
    tp_0 = -coeff
    tp_l = -coeff * np.exp(-2.0 * alpha_np_per_m * length_m)
    c2 = t_hot_k - tp_0
    c1 = (t_cold_k - tp_l - c2) / length_m
    return -coeff * np.exp(-2.0 * alpha_np_per_m * x_m) + c1 * x_m + c2


def passive_conduction_integral(
    length_m: float,
    area_m2: float,
    t_hot_k: float,
    t_cold_k: float,
    k_func: Callable[[float], float],
) -> float:
    """Exact passive heat load (A / L) * integral_{T_cold}^{T_hot} k(T) dT."""
    integral, _ = quad(lambda temp: float(k_func(temp)), t_cold_k, t_hot_k, epsrel=1e-11)
    return (area_m2 / length_m) * integral
