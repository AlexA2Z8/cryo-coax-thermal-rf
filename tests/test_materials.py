import numpy as np
import pytest

from cryo_coax.materials import MATERIAL_LIBRARY, get_material


@pytest.mark.parametrize("key", list(MATERIAL_LIBRARY.keys()))
def test_material_positive_and_monotonic(key: str) -> None:
    mat = get_material(key)
    temps = np.geomspace(0.01, 300.0, 200)
    k_vals = mat.thermal_conductivity(temps)
    assert np.all(k_vals > 0.0)
    assert np.all(np.diff(k_vals) > 0.0)


@pytest.mark.parametrize("key", list(MATERIAL_LIBRARY.keys()))
def test_dk_dt_matches_finite_difference(key: str) -> None:
    mat = get_material(key)
    temps = np.array([0.05, 0.5, 4.0, 35.0, 180.0])
    eps = 1e-6 * temps
    fd = (mat.thermal_conductivity(temps + eps) - mat.thermal_conductivity(temps - eps)) / (2.0 * eps)
    analytic = mat.dk_dt(temps)
    assert np.allclose(analytic, fd, rtol=1e-5)


def test_invalid_temperature_raises() -> None:
    mat = get_material("SS304")
    with pytest.raises(ValueError):
        mat.thermal_conductivity(0.0)
