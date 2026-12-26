"""Logic behind the attenuation-split study in examples/attenuation_split.py."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import attenuation_split as study


def test_candidate_splits_all_share_the_total() -> None:
    splits = study.candidate_splits()
    assert len(set(splits)) == len(splits)
    assert all(sum(s) == study.TOTAL_DB and max(s) <= study.MAX_STAGE_DB for s in splits)
    assert study.STANDARD_SPLIT in splits


def test_self_heating_clamp_reproduces_the_yeh_anchor() -> None:
    """120 mK at 30 nW dissipated, for a plate at 10 mK."""
    clamp = study.attenuator_clamp(10e-3)
    g, p = clamp["cold_clamp_conductance_w_per_k"], clamp["cold_bc_exponent"]
    q = g * 10e-3 / p * ((0.120 / 10e-3) ** p - 1.0)
    assert q == pytest.approx(30e-9, rel=1e-4)


def test_clamp_law_is_the_same_whatever_nominal_temperature_it_is_written_for() -> None:
    def coefficient(t_nominal: float) -> float:
        clamp = study.attenuator_clamp(t_nominal)
        p = clamp["cold_bc_exponent"]
        return clamp["cold_clamp_conductance_w_per_k"] * t_nominal ** (1.0 - p) / p

    assert coefficient(0.1) == pytest.approx(coefficient(0.01), rel=1e-12)


def test_best_split_skips_quieter_splits_that_overload_a_plate() -> None:
    quiet = study.Result((0, 0, 20, 40), 1e-4, (4.0, 0.9, 0.2, 0.01), within_rating=False)
    legal = study.Result((20, 0, 20, 20), 2e-3, (4.0, 0.9, 0.1, 0.01), within_rating=True)
    assert study.best([quiet, legal]) is legal
    assert study.best([quiet]) is None


def test_rating_flag_follows_the_cold_plate_limit() -> None:
    case = study.Case(study.STANDARD_SPLIT, n_lines=1, p_in_w=1e-3)
    assert study.evaluate(case).within_rating
    assert not study.evaluate(study.Case(study.STANDARD_SPLIT, n_lines=200, p_in_w=1e-3)).within_rating
