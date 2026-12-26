"""Unit tests for edt_deorbit_sim.linter PMD compliance and length sizing."""

from copy import deepcopy

import pytest

from edt_deorbit_sim.config import MissionConfig
from edt_deorbit_sim.deorbit import simulate_deorbit
from edt_deorbit_sim.linter import (
    SCHEDULE_MARGIN_FRACTION,
    lint_mission,
    minimum_tether_length_m,
)

BASE_CONFIG = {
    "mission_name": "test",
    "spacecraft": {
        "name": "sc",
        "mass_kg": 1200,
        "ballistic_coeff_kg_m2": 100,
        "max_tether_mass_fraction": 0.05,
    },
    "tether": {
        "geometry": "bare_tape",
        "material": "al_1350",
        "length_m": 2000,
        "width_mm": 20,
        "thickness_um": 50,
        "anode_efficiency": 1.0,
        "cathode_voltage_drop_v": 25,
        "ballast_resistance_ohm": 0.0,
        "min_tension_safety_factor": 2.0,
    },
    "orbit": {
        "initial_altitude_km": 1000,
        "target_altitude_km": 250,
        "inclination_deg": 74,
        "ionosphere_profile": "solar_mean_avg",
        "density_multiplier": 1.0,
    },
    "compliance": {
        "max_deorbit_years": 5,
        "legacy_limit_years": 25,
        "max_collision_area_time_m2_yr": 200,
        "min_lorentz_drag_fraction": 0.5,
        "max_simulation_years": 30,
        "time_step_days": 5,
    },
}


def _load_config(overrides: dict | None = None) -> MissionConfig:
    d = deepcopy(BASE_CONFIG)
    if overrides:
        for section, kv in overrides.items():
            d[section].update(kv)
    return MissionConfig(**d)


def test_schedule_margin_fraction():
    assert SCHEDULE_MARGIN_FRACTION == 0.85


def test_minimum_tether_length_baseline():
    cfg = _load_config()
    l_min = minimum_tether_length_m(cfg)
    assert l_min is not None
    assert 700.0 < l_min < 2000.0

    # Roundtrip: at L_min, reaches target within 5 years (>= 4.9).
    d = cfg.model_dump()
    d["tether"]["length_m"] = l_min
    c_at = MissionConfig(**d)
    r_at = simulate_deorbit(c_at, include_lorentz=True, max_history_points=2)
    assert r_at.reached_target is True
    assert 4.9 <= r_at.deorbit_time_years <= 5.0

    # At 0.95 * L_min, exceeds 5 years or fails to reach target.
    d2 = cfg.model_dump()
    d2["tether"]["length_m"] = 0.95 * l_min
    c_below = MissionConfig(**d2)
    r_below = simulate_deorbit(c_below, include_lorentz=True, max_history_points=2)
    assert (r_below.reached_target is False) or (r_below.deorbit_time_years > 5.0)


def test_minimum_tether_length_polar_returns_none():
    cfg = _load_config({"orbit": {"inclination_deg": 90.0}})
    assert minimum_tether_length_m(cfg) is None


def test_minimum_tether_length_validation():
    cfg = _load_config()
    with pytest.raises(ValueError):
        minimum_tether_length_m(cfg, min_length_m=0.0)
    with pytest.raises(ValueError):
        minimum_tether_length_m(cfg, min_length_m=-1.0)
    with pytest.raises(ValueError):
        minimum_tether_length_m(cfg, max_length_m=100.0, min_length_m=100.0)
    with pytest.raises(ValueError):
        minimum_tether_length_m(cfg, max_length_m=50.0, min_length_m=100.0)
    with pytest.raises(ValueError):
        minimum_tether_length_m(cfg, target_years=0.0)
    with pytest.raises(ValueError):
        minimum_tether_length_m(cfg, target_years=-1.0)
    with pytest.raises(ValueError):
        minimum_tether_length_m(cfg, tol_m=0.0)
    with pytest.raises(ValueError):
        minimum_tether_length_m(cfg, tol_m=-1.0)
    with pytest.raises(ValueError):
        minimum_tether_length_m(cfg, max_iterations=0)


def test_lint_mission_baseline_compliant():
    cfg = _load_config()
    result = lint_mission(cfg)

    assert result.status == "COMPLIANT"
    assert result.active_flags == ()
    assert result.deorbit_limit_ok is True
    assert result.legacy_limit_ok is True
    assert result.area_time_ok is True
    assert result.mass_fraction_ok is True
    assert result.tension_sf_ok is True
    assert result.lorentz_fraction_ok is True
    assert result.tight_deorbit_margin is False
    assert result.tight_area_time_margin is False

    assert result.deorbit_margin_years > 3.5
    assert result.area_time_margin_m2_yr > 140.0
    assert result.mass_fraction_margin > 0.04
    assert result.tension_sf_margin > 3000.0

    assert result.recommended_min_length_m is not None
    assert result.recommended_min_length_m < 2000.0
    assert "All PMD gates pass" in result.recommendation


def test_lint_mission_marginal_tight_deorbit():
    cfg = _load_config({"compliance": {"max_deorbit_years": 1.4}})
    result = lint_mission(cfg)

    assert result.status == "MARGINAL"
    assert result.tight_deorbit_margin is True
    assert "tight_deorbit_margin" in result.active_flags


def test_lint_mission_marginal_tight_area_time():
    cfg = _load_config({"compliance": {"max_collision_area_time_m2_yr": 55.0}})
    result = lint_mission(cfg)

    assert result.status == "MARGINAL"
    assert result.tight_area_time_margin is True
    assert "tight_area_time_margin" in result.active_flags


def test_lint_noncompliant_short_tether():
    cfg = _load_config({"tether": {"length_m": 500.0}})
    result = lint_mission(cfg)

    assert result.status == "NON_COMPLIANT"
    assert "deorbit_timeout" in result.active_flags
    assert "legacy_limit_exceeded" in result.active_flags
    assert "lorentz_fraction_low" in result.active_flags


def test_lint_noncompliant_fcc_limit_exceeded():
    cfg = _load_config({"compliance": {"max_deorbit_years": 1.0}})
    result = lint_mission(cfg)

    assert result.status == "NON_COMPLIANT"
    assert "fcc_limit_exceeded" in result.active_flags
    assert result.deorbit_limit_ok is False
    assert result.legacy_limit_ok is True


def test_lint_noncompliant_mass_fraction_exceeded():
    cfg = _load_config({"spacecraft": {"max_tether_mass_fraction": 0.002}})
    result = lint_mission(cfg)

    assert result.status == "NON_COMPLIANT"
    assert "mass_fraction_exceeded" in result.active_flags
    assert result.mass_fraction_ok is False


def test_lint_noncompliant_tension_sf_violation():
    cfg = _load_config({"tether": {"min_tension_safety_factor": 10000.0}})
    result = lint_mission(cfg)

    assert result.status == "NON_COMPLIANT"
    assert "tension_sf_violation" in result.active_flags
    assert result.tension_sf_ok is False


def test_lint_noncompliant_area_time_exceeded():
    cfg = _load_config({"compliance": {"max_collision_area_time_m2_yr": 30.0}})
    result = lint_mission(cfg)

    assert result.status == "NON_COMPLIANT"
    assert "area_time_exceeded" in result.active_flags
    assert result.area_time_ok is False


def test_lint_noncompliant_lorentz_fraction_low():
    cfg = _load_config({"compliance": {"min_lorentz_drag_fraction": 0.98}})
    result = lint_mission(cfg)

    assert result.status == "NON_COMPLIANT"
    assert "lorentz_fraction_low" in result.active_flags
    assert result.lorentz_fraction_ok is False


def test_lint_passive_mode_noncompliant():
    cfg = _load_config()
    result = lint_mission(cfg, include_lorentz=False)

    assert result.status == "NON_COMPLIANT"
    assert "deorbit_timeout" in result.active_flags
    assert result.recommended_min_length_m is None
    assert "cannot size a Lorentz tether" in result.recommendation
