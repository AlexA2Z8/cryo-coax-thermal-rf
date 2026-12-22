import numpy as np

from cryo_coax.analysis import default_dilution_fridge_line, simulate_cryo_line
from cryo_coax.rf_noise import (
    bose_einstein_occupation,
    cascaded_thermal_photons,
    effective_noise_temperature,
)


def test_zero_attenuation_preserves_input_photons() -> None:
    f = 5.0e9
    chain = cascaded_thermal_photons(f, 300.0, [50.0, 4.0, 0.01], [0.0, 0.0, 0.0])
    assert np.allclose(chain, chain[0], rtol=1e-12)


def test_infinite_attenuation_reaches_local_thermal_equilibrium() -> None:
    f = 5.0e9
    t_stage = 0.05
    chain = cascaded_thermal_photons(f, 300.0, [t_stage], [120.0])
    n_eq = bose_einstein_occupation(f, t_stage)
    assert np.isclose(chain[-1], n_eq, rtol=1e-6)


def test_effective_noise_temperature_roundtrip() -> None:
    f = 6.0e9
    for temp in [0.02, 0.1, 4.0, 300.0]:
        n = bose_einstein_occupation(f, temp)
        t_rec = effective_noise_temperature(f, n)
        assert np.isclose(t_rec, temp, rtol=1e-10)


def test_default_dilution_line_physical_sanity() -> None:
    summaries = simulate_cryo_line(default_dilution_fridge_line(), p_rf_in_w=1e-3, freq_hz=5.0e9)
    # 50K passive load for a single UT-085 SS304 line should be on the order of tens of mW
    assert 1e-3 < summaries[0].total_cold_stage_load_w < 1e-1
    # MXC (10 mK) load for a single NbTi line with 20 dB at 4K + 20 dB at CP + 20 dB at MXC should be sub-uW
    assert summaries[-1].total_cold_stage_load_w < 1e-6
    # Effective thermal photon number at 5 GHz after 60 dB staged attenuation should be << 0.05
    assert summaries[-1].n_photons_after_stage < 0.01
