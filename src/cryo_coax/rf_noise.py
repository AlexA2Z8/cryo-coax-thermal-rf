"""RF attenuation and cascaded Bose-Einstein thermal-photon noise propagation."""

from __future__ import annotations

import numpy as np

H_PLANCK = 6.62607015e-34  # J*s
K_BOLTZMANN = 1.380649e-23  # J/K
DB_PER_NEPER = 8.685889638065035


def db_to_linear_power(atten_db: float) -> float:
    """Convert attenuation in dB (>= 0) to linear power ratio A >= 1."""
    if atten_db < 0.0:
        raise ValueError("Attenuation in dB must be non-negative.")
    return float(10.0 ** (atten_db / 10.0))


def atten_db_per_m_to_neper_per_m(atten_db_per_m: float) -> float:
    """Convert field attenuation constant from dB/m to Np/m (such that P(x) = P0 * exp(-2*alpha*x))."""
    if atten_db_per_m < 0.0:
        raise ValueError("Attenuation per meter must be non-negative.")
    return float(atten_db_per_m / DB_PER_NEPER)


def bose_einstein_occupation(freq_hz: float, temp_k: float) -> float:
    """Thermal photon occupation number n_BE(f, T) = 1 / (exp(h*f / (k_B*T)) - 1)."""
    if freq_hz <= 0.0:
        raise ValueError("Frequency must be strictly positive.")
    if temp_k <= 0.0:
        raise ValueError("Temperature must be strictly positive.")
    x = (H_PLANCK * freq_hz) / (K_BOLTZMANN * temp_k)
    if x > 700.0:
        return 0.0
    return float(1.0 / np.expm1(x))


def effective_noise_temperature(freq_hz: float, n_photons: float) -> float:
    """Invert Bose-Einstein occupation to find effective noise temperature T_eff [K]."""
    if freq_hz <= 0.0:
        raise ValueError("Frequency must be strictly positive.")
    if n_photons < 0.0:
        raise ValueError("Photon occupation number must be non-negative.")
    if n_photons == 0.0:
        return 0.0
    return float((H_PLANCK * freq_hz) / (K_BOLTZMANN * np.log1p(1.0 / n_photons)))


def propagate_photons_through_coax(
    freq_hz: float,
    n_in: float,
    alpha_np_per_m: float,
    x_m: np.ndarray,
    temp_k: np.ndarray,
) -> float:
    """Propagate thermal photons through a lossy coax with temperature profile T(x).

    Solves dn/dx = -2*alpha*(n - n_BE(f, T(x))), so the cable both attenuates incoming
    photons and emits its own. Each grid cell is treated exactly as an isothermal
    attenuator at its midpoint temperature.
    """
    decay = np.exp(-2.0 * alpha_np_per_m * np.diff(x_m))
    t_mid = 0.5 * (temp_k[:-1] + temp_k[1:])
    n_curr = float(n_in)
    for d, t in zip(decay, t_mid):
        n_curr = n_curr * d + (1.0 - d) * bose_einstein_occupation(freq_hz, t)
    return float(n_curr)


def cascaded_thermal_photons(
    freq_hz: float,
    t_input_k: float,
    stage_temps_k: list[float],
    stage_attens_db: list[float],
) -> list[float]:
    """Propagate thermal photon number through a chain of thermalized cryogenic attenuators.

    At each stage i with linear power attenuation A_i >= 1 and physical temperature T_i:
        n_i = n_{i-1} / A_i + (1 - 1 / A_i) * n_BE(f, T_i)

    Lumped attenuators only: loss and emission in the connecting coax are not included
    (see ``propagate_photons_through_coax`` and ``simulate_cryo_line``).

    Returns a list [n_in, n_stage_1, ..., n_stage_M].
    """
    if len(stage_temps_k) != len(stage_attens_db):
        raise ValueError("stage_temps_k and stage_attens_db must have equal length.")

    occupations = [bose_einstein_occupation(freq_hz, t_input_k)]
    n_curr = occupations[0]

    for t_stage, a_db in zip(stage_temps_k, stage_attens_db):
        a_lin = db_to_linear_power(a_db)
        n_stage_eq = bose_einstein_occupation(freq_hz, t_stage)
        n_curr = (n_curr / a_lin) + (1.0 - 1.0 / a_lin) * n_stage_eq
        occupations.append(float(n_curr))

    return occupations
