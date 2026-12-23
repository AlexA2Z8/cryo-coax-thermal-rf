import dataclasses

import numpy as np
import pytest

import cryo_coax.materials as materials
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


def test_interpolator_is_built_once_per_material(monkeypatch: pytest.MonkeyPatch) -> None:
    builds = []
    real = materials.PchipInterpolator

    def counting(*args, **kwargs):
        builds.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(materials, "PchipInterpolator", counting)
    mat = dataclasses.replace(get_material("SS304"))  # fresh instance, empty cache
    for temp in (0.5, 4.0, 50.0):
        mat.thermal_conductivity(temp)
        mat.dk_dt(temp)
    assert len(builds) == 1


def test_normal_metal_loss_scales_as_sqrt_frequency() -> None:
    mat = get_material("SS304")
    assert np.isclose(mat.rf_attenuation_db_per_m(5.0e9), 7.5, rtol=1e-12)
    assert np.isclose(mat.rf_attenuation_db_per_m(20.0e9), 15.0, rtol=1e-12)


def test_superconductor_loss_is_not_skin_effect_scaled() -> None:
    mat = get_material("NbTi")
    assert mat.rf_attenuation_db_per_m(20.0e9) == mat.rf_attenuation_db_per_m(5.0e9)


def test_rf_attenuation_rejects_nonpositive_frequency() -> None:
    with pytest.raises(ValueError, match="[Ff]requency"):
        get_material("SS304").rf_attenuation_db_per_m(0.0)
