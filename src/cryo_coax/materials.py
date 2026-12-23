"""Cryogenic material properties for semi-rigid coaxial cables.

Thermal conductivity curves k(T) [W/(m*K)] are constructed via monotone
log-log PCHIP interpolation over representative NIST / cryogenic literature
anchor points from 10 mK to 300 K.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
import numpy as np
from scipy.interpolate import PchipInterpolator

F_REF_HZ = 5.0e9  # Reference frequency of rf_atten_db_per_m_5ghz


@dataclass(frozen=True)
class CryoMaterial:
    """Cryogenic conductor material with temperature-dependent thermal conductivity."""

    name: str
    t_grid_k: tuple[float, ...]
    k_grid_w_mk: tuple[float, ...]
    rf_atten_db_per_m_5ghz: float
    is_superconducting: bool = False
    tc_k: float | None = None

    @cached_property
    def _interpolator(self) -> PchipInterpolator:
        return PchipInterpolator(
            np.log(np.asarray(self.t_grid_k, dtype=float)),
            np.log(np.asarray(self.k_grid_w_mk, dtype=float)),
            extrapolate=True,
        )

    @cached_property
    def _interpolator_derivative(self) -> PchipInterpolator:
        return self._interpolator.derivative()

    def thermal_conductivity(self, temp_k: float | np.ndarray) -> float | np.ndarray:
        """Return thermal conductivity k(T) in W/(m*K)."""
        t_arr = np.asarray(temp_k, dtype=float)
        if np.any(t_arr <= 0.0):
            raise ValueError("Temperature must be strictly positive (in Kelvin).")
        k_val = np.exp(self._interpolator(np.log(t_arr)))
        return float(k_val) if np.ndim(temp_k) == 0 else k_val

    def dk_dt(self, temp_k: float | np.ndarray) -> float | np.ndarray:
        """Return derivative dk/dT in W/(m*K^2) via exact chain rule on log-log spline."""
        t_arr = np.asarray(temp_k, dtype=float)
        if np.any(t_arr <= 0.0):
            raise ValueError("Temperature must be strictly positive (in Kelvin).")
        log_t = np.log(t_arr)
        k_val = np.exp(self._interpolator(log_t))
        dlogk_dlogt = self._interpolator_derivative(log_t)
        deriv = (k_val / t_arr) * dlogk_dlogt
        return float(deriv) if np.ndim(temp_k) == 0 else deriv

    def rf_attenuation_db_per_m(self, freq_hz: float) -> float:
        """Return RF attenuation [dB/m] at ``freq_hz``, scaled from the 5 GHz value.

        Normal metals follow the classical skin effect, alpha ~ sqrt(f). Superconductors
        keep their small 5 GHz value, which holds only below Tc. Temperature dependence,
        the anomalous skin effect, and dielectric loss (alpha ~ f) are not modeled.
        """
        if freq_hz <= 0.0:
            raise ValueError("Frequency must be strictly positive.")
        if self.is_superconducting:
            return self.rf_atten_db_per_m_5ghz
        return float(self.rf_atten_db_per_m_5ghz * np.sqrt(freq_hz / F_REF_HZ))


# Representative cryogenic thermal conductivity anchor points (T in K, k in W/(m*K)).
# Sources: NIST Cryogenic Material Properties Database & standard dilution-fridge references
# (e.g., Pobell, Matter and Methods at Low Temperatures; Krinner et al., EPJ Quantum Technol. 2019).
MATERIAL_LIBRARY: dict[str, CryoMaterial] = {
    "SS304": CryoMaterial(
        name="Stainless Steel 304",
        t_grid_k=(0.01, 0.1, 0.5, 1.0, 4.0, 10.0, 20.0, 50.0, 100.0, 200.0, 300.0),
        k_grid_w_mk=(0.0005, 0.0055, 0.032, 0.070, 0.28, 0.85, 2.0, 5.8, 9.4, 13.0, 15.0),
        rf_atten_db_per_m_5ghz=7.5,
    ),
    "CuNi": CryoMaterial(
        name="Cupronickel (70/30)",
        t_grid_k=(0.01, 0.1, 0.5, 1.0, 4.0, 10.0, 20.0, 50.0, 100.0, 200.0, 300.0),
        k_grid_w_mk=(0.0006, 0.0070, 0.045, 0.11, 0.65, 2.2, 5.5, 13.0, 19.0, 25.0, 29.0),
        rf_atten_db_per_m_5ghz=5.5,
    ),
    "BeCu": CryoMaterial(
        name="Beryllium Copper",
        t_grid_k=(0.01, 0.1, 0.5, 1.0, 4.0, 10.0, 20.0, 50.0, 100.0, 200.0, 300.0),
        k_grid_w_mk=(0.003, 0.035, 0.22, 0.50, 2.5, 7.5, 17.0, 42.0, 68.0, 95.0, 115.0),
        rf_atten_db_per_m_5ghz=2.5,
    ),
    "NbTi": CryoMaterial(
        name="Niobium-Titanium (Superconducting)",
        t_grid_k=(0.01, 0.1, 0.5, 1.0, 4.0, 9.2, 20.0, 50.0, 100.0, 200.0, 300.0),
        k_grid_w_mk=(1.5e-6, 1.8e-4, 4.5e-3, 0.018, 0.11, 0.35, 1.1, 3.2, 5.5, 7.8, 9.2),
        rf_atten_db_per_m_5ghz=0.05,
        is_superconducting=True,
        tc_k=9.2,
    ),
}


def get_material(key: str) -> CryoMaterial:
    """Fetch a material from the library by short name (e.g., 'SS304', 'NbTi')."""
    if key not in MATERIAL_LIBRARY:
        available = ", ".join(sorted(MATERIAL_LIBRARY))
        raise KeyError(f"Unknown material '{key}'. Available: {available}")
    return MATERIAL_LIBRARY[key]
