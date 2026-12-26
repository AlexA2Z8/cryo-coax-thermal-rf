"""Coupled steady-state solve for attenuator-body and plate temperatures along a line.

Each stage has up to two unknowns:
  * the junction (attenuator body / cable end), if its thermal clamp is finite, and
  * the plate, if it has a cooling curve.

They satisfy two heat balances, solved together by Newton iteration in log(T):
  junction:  Q_coax_in + Q_atten - Q_next = Q_clamp(T_junction, T_plate)
  plate:     n_lines * Q_into_plate + Q_background = Q_cooling(T_plate)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

# Maps (segment index, T_hot, T_cold) to
# (q_hot_in, q_cold_out, dq/dT_hot, dq/dT_cold) for that coax segment.
SegmentSolver = Callable[[int, float, float], tuple[float, float, float, float]]


@dataclass(frozen=True)
class PlateCooling:
    """Cooling curve of a stage plate: the plate warms until cooling matches the load.

    Q(T) = Q_ref * (T^p - T_base^p) / (T_ref^p - T_base^p)

    ``t_base_k`` is the unloaded temperature, ``cooling_power_at_ref_w`` the cooling power
    at ``t_ref_k``. Use p = 2 for a dilution-unit mixing chamber and p = 1 for the nearly
    linear response of pulse-tube stages. ``background_load_w`` is any load on the plate
    beyond the simulated lines.
    """

    t_base_k: float
    t_ref_k: float
    cooling_power_at_ref_w: float
    exponent: float
    background_load_w: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 < self.t_base_k < self.t_ref_k:
            raise ValueError("PlateCooling requires 0 < t_base_k < t_ref_k.")
        if self.cooling_power_at_ref_w <= 0.0 or self.exponent <= 0.0:
            raise ValueError("cooling_power_at_ref_w and exponent must be strictly positive.")
        if self.background_load_w < 0.0:
            raise ValueError("background_load_w must be non-negative.")

    @property
    def _coefficient(self) -> float:
        p = self.exponent
        return self.cooling_power_at_ref_w / (self.t_ref_k**p - self.t_base_k**p)

    def cooling_power_w(self, temp_k: float) -> float:
        """Return cooling power [W] at plate temperature ``temp_k``."""
        return float(self._coefficient * (temp_k**self.exponent - self.t_base_k**self.exponent))

    def slope_w_per_k(self, temp_k: float) -> float:
        """Return dQ/dT [W/K] at plate temperature ``temp_k``."""
        return float(self._coefficient * self.exponent * temp_k ** (self.exponent - 1.0))


@dataclass(frozen=True)
class StageNode:
    """Thermal description of one stage as seen by the coupled solve."""

    t_nominal_k: float
    atten_heat_w: float
    clamp_conductance_w_per_k: float | None = None
    clamp_exponent: float = 1.0
    cooling: PlateCooling | None = None

    def __post_init__(self) -> None:
        if self.clamp_conductance_w_per_k is not None and self.clamp_conductance_w_per_k < 0.0:
            raise ValueError("cold_clamp_conductance_w_per_k must be non-negative (or None).")
        if self.clamp_exponent < 1.0:
            raise ValueError("cold_bc_exponent must be >= 1.0.")

    def clamp_flux(self, t_junction_k: float, t_plate_k: float) -> tuple[float, float, float]:
        """Return clamp heat flow and its derivatives with respect to T_junction and T_plate.

        The conductance is specified at the nominal plate temperature, which fixes the
        coefficient C in Q = C * (T_junction^p - T_plate^p) as the plate warms.
        """
        p, t0 = self.clamp_exponent, self.t_nominal_k
        g = self.clamp_conductance_w_per_k
        u_j, u_p = t_junction_k / t0, t_plate_k / t0
        flux = g * t0 / p * (u_j**p - u_p**p)
        return flux, g * u_j ** (p - 1.0), -g * u_p ** (p - 1.0)


def solve_stage_temperatures(
    stages: list[StageNode],
    t_hot_k: float,
    solve_segment: SegmentSolver,
    n_lines: int = 1,
    propagate: bool = True,
    tol: float = 1e-9,
    max_iter: int = 60,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (junction temperatures, plate temperatures) for all stages.

    With ``propagate=False`` each segment's hot end is anchored to the plate above it
    instead of to the attenuator body.
    """
    n = len(stages)
    temps = np.array([[s.t_nominal_k, s.t_nominal_k] for s in stages])  # columns: junction, plate

    # Index of the unknown behind each temperature; None if fixed at its nominal value.
    unknown: list[list[int | None]] = []
    count = 0
    for s in stages:
        plate = junction = None
        if s.clamp_conductance_w_per_k is not None:
            junction, count = count, count + 1
        if s.cooling is not None:
            plate, count = count, count + 1
        if s.clamp_conductance_w_per_k is None:
            junction = plate
        unknown.append([junction, plate])
    if count == 0:
        return temps[:, 0], temps[:, 1]

    hot_side = 0 if propagate else 1
    cache: dict[tuple[int, float, float], tuple[float, float, float, float]] = {}

    def evaluate(t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return residuals [W], their magnitude scales [W], and d(residual)/d(log T)."""
        segs = []
        for i in range(n):
            key = (i, t_hot_k if i == 0 else float(t[i - 1, hot_side]), float(t[i, 0]))
            if key not in cache:
                cache[key] = solve_segment(*key)
            segs.append(cache[key])

        res, scale, jac = np.zeros(count), np.zeros(count), np.zeros((count, count))

        def add(row: int, sign: float, value: float, *partials: tuple[int, int, float]) -> None:
            """Add a heat flow to a balance; partials are (stage, side, dQ/dT)."""
            res[row] += sign * value
            scale[row] += abs(value)
            for stage, side, deriv in partials:
                col = unknown[stage][side] if stage >= 0 else None
                if col is not None:
                    jac[row, col] += sign * deriv * t[stage, side]

        for i, s in enumerate(stages):
            row_j, row_p = unknown[i]
            clamped = s.clamp_conductance_w_per_k is not None
            weight = 1.0 if clamped else float(n_lines)
            if row_j is not None:
                _, q_cold, d_hot, d_cold = segs[i]
                add(row_j, weight, q_cold, (i - 1, hot_side, d_hot), (i, 0, d_cold))
                add(row_j, weight, s.atten_heat_w)
            if i + 1 < n:
                q_next, _, d_hot, d_cold = segs[i + 1]
                row_next = row_j if propagate else row_p
                if row_next is not None:
                    w_next = weight if propagate else float(n_lines)
                    add(row_next, -w_next, q_next, (i, hot_side, d_hot), (i + 1, 0, d_cold))
            if clamped:
                flux, d_j, d_p = s.clamp_flux(float(t[i, 0]), float(t[i, 1]))
                add(row_j, -1.0, flux, (i, 0, d_j), (i, 1, d_p))
                if row_p is not None:
                    add(row_p, float(n_lines), flux, (i, 0, d_j), (i, 1, d_p))
            if s.cooling is not None:
                t_plate = float(t[i, 1])
                add(row_p, 1.0, s.cooling.background_load_w)
                add(row_p, -1.0, s.cooling.cooling_power_w(t_plate), (i, 1, s.cooling.slope_w_per_k(t_plate)))
        return res, np.maximum(scale, 1e-30), jac

    def apply_step(t: np.ndarray, delta: np.ndarray) -> np.ndarray:
        new = t.copy()
        for i in range(n):
            for side in (0, 1):
                col = unknown[i][side]
                if col is not None:
                    new[i, side] *= np.exp(delta[col])
        return new

    # Every heat flow rises with the temperature driving it, so plain Newton is reliable once
    # each unknown is limited to a factor e per step. Limiting them separately matters: one
    # stiff power-law clamp far from its solution must not hold back the other stages.
    for _ in range(max_iter):
        res, scale, jac = evaluate(temps)
        if np.max(np.abs(res) / scale) < tol:
            return temps[:, 0], temps[:, 1]
        row_norm = np.max(np.abs(jac), axis=1)
        delta = np.clip(np.linalg.solve(jac / row_norm[:, None], -res / row_norm), -1.0, 1.0)
        temps = apply_step(temps, delta)
        if np.max(np.abs(delta)) < 1e-11:  # temperatures resolved to solver precision
            return temps[:, 0], temps[:, 1]

    raise RuntimeError(f"Coupled stage temperatures did not converge in {max_iter} iterations.")
