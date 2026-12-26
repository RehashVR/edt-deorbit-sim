"""Unit tests for edt_deorbit_sim.deorbit decay integrator."""

import math
from copy import deepcopy

import pytest

from edt_deorbit_sim.config import MissionConfig
from edt_deorbit_sim.deorbit import (
    circular_decay_rate_m_s,
    simulate_deorbit,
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


def test_circular_decay_rate_m_s():
    # Exact formula: -2 * F / (m * n)
    F, m, n = 10.0, 100.0, 1.0
    assert circular_decay_rate_m_s(F, m, n) == pytest.approx(-2.0 * F / (m * n))

    # Zero drag -> zero rate.
    assert circular_decay_rate_m_s(0.0, 100.0, 1.0) == 0.0

    # Invalid inputs.
    with pytest.raises(ValueError):
        circular_decay_rate_m_s(-1.0, 100.0, 1.0)
    with pytest.raises(ValueError):
        circular_decay_rate_m_s(10.0, 0.0, 1.0)
    with pytest.raises(ValueError):
        circular_decay_rate_m_s(10.0, 100.0, -1.0)
    with pytest.raises(ValueError):
        circular_decay_rate_m_s(10.0, 100.0, 0.0)


def test_baseline_deorbit():
    cfg = _load_config()
    result = simulate_deorbit(cfg, include_lorentz=True)

    assert result.reached_target is True
    assert 1.0 < result.deorbit_time_years < 1.6
    assert result.final_altitude_km == pytest.approx(250.0)
    assert 40.0 < result.collision_area_time_m2_yr < 65.0
    assert 0.90 < result.lorentz_impulse_fraction < 0.99
    assert result.total_lorentz_impulse_n_s > 0.0
    assert result.total_atm_impulse_n_s > 0.0
    assert 0.025 < result.peak_tension_n < 0.045
    assert result.min_tension_safety_factor > 2000.0
    assert 0.55 < result.peak_avg_current_a < 1.4
    assert 0.95 < result.peak_anode_current_a < 2.2

    assert len(result.history) <= 121
    assert result.history[0].time_days == 0.0
    assert result.history[0].altitude_km == pytest.approx(1000.0)
    assert result.history[-1].altitude_km == pytest.approx(250.0)
    alts = [s.altitude_km for s in result.history]
    assert all(alts[i] > alts[i + 1] for i in range(len(alts) - 1))


def test_passive_atmospheric_only():
    cfg = _load_config()
    result = simulate_deorbit(cfg, include_lorentz=False)

    assert result.reached_target is False
    assert math.isinf(result.deorbit_time_years)
    assert result.final_altitude_km > 999.0
    assert result.total_lorentz_impulse_n_s == 0.0
    assert result.lorentz_impulse_fraction == 0.0
    assert result.peak_avg_current_a == 0.0
    assert result.peak_anode_current_a == 0.0
    assert result.collision_area_time_m2_yr == pytest.approx(40.0 * 30.0)


def test_low_leos_atmospheric_only():
    cfg = _load_config({"orbit": {"initial_altitude_km": 400.0, "target_altitude_km": 250.0}})
    result = simulate_deorbit(cfg, include_lorentz=False)

    assert result.reached_target is True
    assert 0.7 < result.deorbit_time_years < 1.2
    assert result.lorentz_impulse_fraction == 0.0
    alts = [s.altitude_km for s in result.history]
    assert all(alts[i] > alts[i + 1] for i in range(len(alts) - 1))


def test_polar_orbit_edge_case():
    cfg = _load_config({"orbit": {"inclination_deg": 90.0}})
    result = simulate_deorbit(cfg, include_lorentz=True)

    assert result.reached_target is False
    assert math.isinf(result.deorbit_time_years)
    assert result.total_lorentz_impulse_n_s == 0.0
    assert result.final_altitude_km > 999.0


def test_solar_activity_ordering():
    times = {}
    for prof in ("solar_min_avg", "solar_mean_avg", "solar_max_avg"):
        cfg = _load_config({"orbit": {"ionosphere_profile": prof}})
        result = simulate_deorbit(cfg, include_lorentz=True)
        assert result.reached_target is True
        times[prof] = result.deorbit_time_years

    assert times["solar_max_avg"] < times["solar_mean_avg"] < times["solar_min_avg"]


def test_max_history_points_validation():
    cfg = _load_config()
    with pytest.raises(ValueError):
        simulate_deorbit(cfg, include_lorentz=True, max_history_points=1)
    with pytest.raises(ValueError):
        simulate_deorbit(cfg, include_lorentz=True, max_history_points=0)


def test_max_history_points_keeps_endpoints():
    cfg = _load_config()
    result = simulate_deorbit(cfg, include_lorentz=True, max_history_points=5)
    assert len(result.history) <= 5
    assert result.history[0].altitude_km == pytest.approx(1000.0)
    assert result.history[-1].altitude_km == pytest.approx(250.0)
