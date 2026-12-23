"""Conservative 1D nonlinear steady-state heat conduction PDE solver.

Solves the boundary value problem:
    -d/dx [ A * k(T) * dT/dx ] = q_prime(x),   x in [0, L]
    T(0) = T_hot

with either:
  * Ideal Dirichlet cold boundary: T(L) = T_cold  (``g_cold_w_per_k=None``), or
  * Finite thermal-clamp / Kapitza / electron-phonon boundary (Robin or power-law):
      -A * k(T) * dT/dx |_{x=L} + Q_cold_in = Q_clamp(T_L)
    where
      Q_clamp(T_L) = (G_ref * T_cold / p) * ((T_L / T_cold)^p - 1)
    with p = 1 (linear Robin / bolted joint), p = 4 (Kapitza phonon boundary),
    or p = 5 (normal-metal electron-phonon coupling).

Uses a node-centered finite-volume discretization with midpoint thermal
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
    cold_heat_input_w: float = 0.0
    delta_t_clamp_k: float = 0.0


def kapitza_linearized_conductance(c_kapitza_w_per_k4: float, t_stage_k: float) -> float:
    """Return linearized conductance G_ref = 4 * C_K * T^3 [W/K] for Q = C_K * (T_L^4 - T^4)."""
    if c_kapitza_w_per_k4 <= 0.0 or t_stage_k <= 0.0:
        raise ValueError("c_kapitza_w_per_k4 and t_stage_k must be strictly positive.")
    return float(4.0 * c_kapitza_w_per_k4 * (t_stage_k ** 3))


def eph_linearized_conductance(sigma_vol_w_per_k5: float, t_stage_k: float) -> float:
    """Return linearized conductance G_ref = 5 * (Sigma * V) * T^4 [W/K] for Q = Sigma*V*(T^5 - T_s^5)."""
    if sigma_vol_w_per_k5 <= 0.0 or t_stage_k <= 0.0:
        raise ValueError("sigma_vol_w_per_k5 and t_stage_k must be strictly positive.")
    return float(5.0 * sigma_vol_w_per_k5 * (t_stage_k ** 4))


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    """Integrate y(x) using NumPy 2.x ``trapezoid`` or NumPy 1.x ``trapz``."""
    fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return float(fn(y, x))


def _clamp_flux_and_deriv(
    t_node_k: float,
    t_stage_k: float,
    g_ref_w_per_k: float,
    exponent: float,
) -> tuple[float, float]:
    """Evaluate boundary flux Q_clamp(T_L) [W] and dQ_clamp/dT_L [W/K]."""
    u = t_node_k / t_stage_k
    if exponent == 1.0:
        return g_ref_w_per_k * (t_node_k - t_stage_k), g_ref_w_per_k
    q_val = (g_ref_w_per_k * t_stage_k / exponent) * (u ** exponent - 1.0)
    dq_dt = g_ref_w_per_k * (u ** (exponent - 1.0))
    return float(q_val), float(dq_dt)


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
    max_iter: int = 80,
    g_cold_w_per_k: float | None = None,
    cold_bc_exponent: float = 1.0,
    cold_heat_input_w: float = 0.0,
) -> ThermalSolveResult:
    """Solve steady-state 1D nonlinear heat conduction with optional RF Joule heating.

    Parameters
    ----------
    length_m : float
        Segment length L [m].
    area_m2 : float
        Effective metallic cross-sectional area A [m^2].
    t_hot_k, t_cold_k : float
        Hot boundary temperature T(0) and cold plate/bath temperature T_cold [K].
    k_func : callable
        Thermal conductivity k(T) [W/(m*K)] accepting a 1D NumPy array.
    dk_dt_func : callable, optional
        Derivative dk/dT [W/(m*K^2)]. If omitted, central finite differences are used.
    q_prime_func : callable, optional
        Linear volumetric heat source q'(x) [W/m]. Defaults to zero.
    n_nodes : int
        Total number of grid points including boundaries (must be >= 3).
    tol : float
        Relative infinity-norm tolerance for Newton residual / step convergence.
    max_iter : int
        Maximum Newton iterations.
    g_cold_w_per_k : float, optional
        Linearized cold-end thermal-clamp conductance G_ref [W/K] evaluated at ``t_cold_k``.
        If ``None`` (default), an ideal Dirichlet boundary T(L) = T_cold is imposed.
    cold_bc_exponent : float
        Power-law exponent p >= 1 for the cold boundary flux:
        p = 1 (linear Robin / metallic joint), p = 4 (Kapitza), p = 5 (electron-phonon).
    cold_heat_input_w : float
        Local heat load [W] (e.g., RF dissipation inside a cold-stage attenuator)
        injected directly at node x = L upstream of the clamp thermal resistance.
    """
    if length_m <= 0.0 or area_m2 <= 0.0:
        raise ValueError("length_m and area_m2 must be strictly positive.")
    if t_hot_k <= 0.0 or t_cold_k <= 0.0:
        raise ValueError("Boundary temperatures must be strictly positive (in Kelvin).")
    if n_nodes < 3:
        raise ValueError("n_nodes must be at least 3.")
    if g_cold_w_per_k is not None and g_cold_w_per_k < 0.0:
        raise ValueError("g_cold_w_per_k must be non-negative (or None for Dirichlet).")
    if cold_bc_exponent < 1.0:
        raise ValueError("cold_bc_exponent must be >= 1.0.")

    x = np.linspace(0.0, length_m, n_nodes)
    h = length_m / (n_nodes - 1)
    q_vec = np.zeros_like(x) if q_prime_func is None else np.asarray(q_prime_func(x), dtype=float)

    if dk_dt_func is None:
        def dk_dt_eval(t_arr: np.ndarray) -> np.ndarray:
            eps = 1e-6 * np.maximum(t_arr, 1e-6)
            return (k_func(t_arr + eps) - k_func(t_arr - eps)) / (2.0 * eps)
    else:
        dk_dt_eval = dk_dt_func

    use_robin = g_cold_w_per_k is not None
    scale = area_m2 / (h * h)

    # Smart initial guess for the cold boundary node avoids overshoot on p=4,5 power laws
    if use_robin and g_cold_w_per_k > 0.0 and cold_heat_input_w > 0.0:
        u_init = (1.0 + (cold_bc_exponent * cold_heat_input_w) / (g_cold_w_per_k * t_cold_k)) ** (
            1.0 / cold_bc_exponent
        )
        t_cold_init = max(t_cold_k, t_cold_k * u_init)
    else:
        t_cold_init = t_cold_k

    t = np.linspace(t_hot_k, t_cold_init, n_nodes)

    def _residual(t_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        t_mid_loc = 0.5 * (t_arr[:-1] + t_arr[1:])
        k_mid_loc = np.asarray(k_func(t_mid_loc), dtype=float)
        res_int = scale * (
            -k_mid_loc[1:] * (t_arr[2:] - t_arr[1:-1])
            + k_mid_loc[:-1] * (t_arr[1:-1] - t_arr[:-2])
        ) - q_vec[1:-1]
        if not use_robin:
            return res_int, k_mid_loc, t_mid_loc

        q_clamp_val, _ = _clamp_flux_and_deriv(float(t_arr[-1]), t_cold_k, g_cold_w_per_k, cold_bc_exponent)
        res_last = (
            q_clamp_val
            + (area_m2 / h) * k_mid_loc[-1] * (t_arr[-1] - t_arr[-2])
            - 0.5 * h * q_vec[-1]
            - cold_heat_input_w
        ) / h
        return np.append(res_int, res_last), k_mid_loc, t_mid_loc

    n_unknown = (n_nodes - 1) if use_robin else (n_nodes - 2)
    sl = slice(1, None) if use_robin else slice(1, -1)
    converged = False
    it = 0

    for it in range(1, max_iter + 1):
        res, k_mid, t_mid = _residual(t)
        dk_mid = np.asarray(dk_dt_eval(t_mid), dtype=float)

        q_scale = max(
            float(np.max(np.abs(q_vec))),
            abs(cold_heat_input_w) / h,
            float(scale * np.max(k_mid) * max(abs(t_hot_k - t_cold_k), abs(t[-1] - t_cold_k))),
            1e-18,
        )
        if np.max(np.abs(res)) / q_scale < tol:
            converged = True
            break

        dt_right = t[2:] - t[1:-1]
        dt_left = t[1:-1] - t[:-2]

        int_main = scale * (
            k_mid[1:] - 0.5 * dk_mid[1:] * dt_right
            + k_mid[:-1] + 0.5 * dk_mid[:-1] * dt_left
        )
        int_upper = scale * (-k_mid[1:] - 0.5 * dk_mid[1:] * dt_right)
        int_lower = scale * (-k_mid[:-1] + 0.5 * dk_mid[:-1] * dt_left)

        rhs = -res.copy()
        if not use_robin:
            main_diag = int_main
            upper_diag = int_upper[:-1]
            lower_diag = int_lower[1:]
        else:
            _, dq_clamp_dt = _clamp_flux_and_deriv(float(t[-1]), t_cold_k, g_cold_w_per_k, cold_bc_exponent)
            dt_last = t[-1] - t[-2]
            last_main = (dq_clamp_dt / h) + scale * (k_mid[-1] + 0.5 * dk_mid[-1] * dt_last)
            last_lower = scale * (-k_mid[-1] + 0.5 * dk_mid[-1] * dt_last)

            # Row-scale stiff Robin boundary row so Jacobian stays well-conditioned as G -> inf
            row_scale_last = max(1.0, abs(last_main) / max(float(np.max(np.abs(int_main))), 1e-18))
            main_diag = np.append(int_main, last_main / row_scale_last)
            upper_diag = int_upper
            lower_diag = np.append(int_lower[1:], last_lower / row_scale_last)
            rhs[-1] /= row_scale_last

        jac = diags(
            [lower_diag, main_diag, upper_diag],
            offsets=[-1, 0, 1],
            shape=(n_unknown, n_unknown),
            format="csc",
        )
        delta = spsolve(jac, rhs)

        step_rel = float(np.max(np.abs(delta) / np.maximum(np.abs(t[sl]), t_cold_k)))
        if step_rel < tol:
            t_cand = t.copy()
            t_cand[sl] += delta
            if np.all(t_cand > 0.0) and np.all(np.isfinite(t_cand)):
                t = t_cand
            converged = True
            break

        # Backtracking line search enforcing strict positivity T > 0 and decreasing residual norm
        alpha = 1.0
        res_norm = float(np.linalg.norm(res))
        while alpha > 1e-8:
            t_cand = t.copy()
            t_cand[sl] += alpha * delta
            if np.all(t_cand > 0.0) and np.all(np.isfinite(t_cand)):
                res_c, _, _ = _residual(t_cand)
                norm_c = float(np.linalg.norm(res_c))
                if np.isfinite(norm_c) and (norm_c < res_norm or alpha < 1e-6):
                    t = t_cand
                    break
            alpha *= 0.5
        else:
            t_cand = t.copy()
            t_cand[sl] += alpha * delta
            if np.all(t_cand > 0.0):
                t = t_cand

    t_mid = 0.5 * (t[:-1] + t[1:])
    k_mid = np.asarray(k_func(t_mid), dtype=float)
    f_first = -area_m2 * k_mid[0] * (t[1] - t[0]) / h
    f_last = -area_m2 * k_mid[-1] * (t[-1] - t[-2]) / h

    q_hot_in = float(f_first - 0.5 * h * q_vec[0])
    if use_robin:
        q_cold_out, _ = _clamp_flux_and_deriv(float(t[-1]), t_cold_k, g_cold_w_per_k, cold_bc_exponent)
    else:
        q_cold_out = float(f_last + 0.5 * h * q_vec[-1] + cold_heat_input_w)

    q_rf_total = _trapz(q_vec, x)
    energy_res = float((q_cold_out - q_hot_in) - (q_rf_total + cold_heat_input_w))

    return ThermalSolveResult(
        x_m=x,
        temp_k=t,
        q_hot_in_w=q_hot_in,
        q_cold_out_w=q_cold_out,
        q_rf_total_w=q_rf_total,
        energy_balance_residual_w=energy_res,
        iterations=it,
        converged=converged,
        cold_heat_input_w=float(cold_heat_input_w),
        delta_t_clamp_k=float(t[-1] - t_cold_k),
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
    """Exact analytical solution for constant k, uniform heating q', and Dirichlet BCs."""
    return (
        t_hot_k
        + (t_cold_k - t_hot_k) * (x_m / length_m)
        + (q_prime_const / (2.0 * area_m2 * k_const)) * x_m * (length_m - x_m)
    )


def analytical_constant_k_uniform_q_robin(
    x_m: np.ndarray,
    length_m: float,
    area_m2: float,
    k_const: float,
    t_hot_k: float,
    t_cold_k: float,
    q_prime_const: float,
    g_cold_w_per_k: float,
    cold_heat_input_w: float = 0.0,
) -> np.ndarray:
    """Exact analytical solution for constant k, uniform q', and cold-end linear Robin BC.

    Boundary condition at x = L:
        -A * k * T'(L) + Q_atten = G_cold * (T(L) - T_cold)
    """
    ak = area_m2 * k_const
    c1 = (
        q_prime_const * length_m
        + cold_heat_input_w
        - g_cold_w_per_k * (t_hot_k - t_cold_k - (q_prime_const * length_m ** 2) / (2.0 * ak))
    ) / (ak + g_cold_w_per_k * length_m)
    return t_hot_k + c1 * x_m - (q_prime_const / (2.0 * ak)) * (x_m ** 2)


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
