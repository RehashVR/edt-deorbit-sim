"""Tests for edt_deorbit_sim.config and constants screening defaults."""

from copy import deepcopy

import pytest
from pydantic import ValidationError

from edt_deorbit_sim.config import MissionConfig
from edt_deorbit_sim.constants import IONOSPHERE_PROFILES, TETHER_MATERIALS

BASE = {
    "mission_name": "test mission",
    "spacecraft": {
        "name": "test_sc",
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


def test_default_yaml_loads():
    cfg = MissionConfig.from_yaml("configs/default_bare_edt_leo.yaml")
    assert cfg.mission_name == "1200 kg High-LEO Bare-Tape EDT Deorbit Baseline"
    assert cfg.spacecraft.mass_kg == 1200.0
    assert cfg.tether.length_m == 2000.0
    assert cfg.orbit.initial_altitude_km == 1000.0
    assert cfg.orbit.target_altitude_km == 250.0
    assert cfg.compliance.max_deorbit_years == 5.0


def test_tether_materials():
    expected = {"al_1350", "al_6061_t6", "copper_c101", "silver_clad_al", "titanium_grade5"}
    assert set(TETHER_MATERIALS) == expected
    for key, mat in TETHER_MATERIALS.items():
        assert mat.electrical_conductivity_s_m > 0.0, key
        assert mat.density_kg_m3 > 0.0, key
        assert mat.tensile_strength_pa > 0.0, key
    cond = {k: TETHER_MATERIALS[k].electrical_conductivity_s_m for k in expected}
    assert cond["copper_c101"] > cond["al_1350"] > cond["al_6061_t6"] > cond["titanium_grade5"]
    assert TETHER_MATERIALS["titanium_grade5"].tensile_strength_pa == max(
        m.tensile_strength_pa for m in TETHER_MATERIALS.values()
    )


def test_ionosphere_profiles():
    expected = {"solar_min_avg", "solar_mean_avg", "solar_max_avg"}
    assert set(IONOSPHERE_PROFILES) == expected
    dens = {k: IONOSPHERE_PROFILES[k].peak_density_m3 for k in expected}
    assert dens["solar_min_avg"] < dens["solar_mean_avg"] < dens["solar_max_avg"]


def test_integer_yaml_coerces_to_float():
    cfg = MissionConfig(**deepcopy(BASE))
    assert isinstance(cfg.spacecraft.mass_kg, float) and cfg.spacecraft.mass_kg == 1200.0
    assert isinstance(cfg.tether.length_m, float) and cfg.tether.length_m == 2000.0
    assert isinstance(cfg.orbit.initial_altitude_km, float) and cfg.orbit.initial_altitude_km == 1000.0
    assert isinstance(cfg.orbit.target_altitude_km, float) and cfg.orbit.target_altitude_km == 250.0
    assert isinstance(cfg.compliance.max_deorbit_years, float) and cfg.compliance.max_deorbit_years == 5.0


@pytest.mark.parametrize(
    "bad",
    [
        ("tether.material", "not_a_material", "unknown material"),
        ("orbit.ionosphere_profile", "not_a_profile", "unknown profile"),
        ("orbit.target_altitude_km", 1000, "target >= initial"),
        ("orbit.target_altitude_km", 2000, "target > initial"),
        ("orbit.inclination_deg", 181.0, "inclination > 180"),
        ("orbit.inclination_deg", -1.0, "inclination < 0"),
        ("tether.anode_efficiency", 1.5, "anode_efficiency > 1"),
        ("tether.anode_efficiency", 0.0, "anode_efficiency <= 0"),
        ("compliance.max_simulation_years", 4.0, "sim < deorbit"),
        ("spacecraft.max_tether_mass_fraction", 0.6, "tether mass fraction > 0.5"),
    ],
)
def test_invalid_values_raise(bad):
    section, value, _reason = bad
    cfg = deepcopy(BASE)
    top, key = section.split(".")
    cfg[top][key] = value
    with pytest.raises(ValidationError):
        MissionConfig(**cfg)


def test_extra_unknown_keys_raise():
    cfg = deepcopy(BASE)
    cfg["spacecraft"]["unknown_key"] = 1
    with pytest.raises(ValidationError):
        MissionConfig(**cfg)


def test_bare_wire_validates_cleanly():
    cfg = deepcopy(BASE)
    cfg["tether"]["geometry"] = "bare_wire"
    cfg["tether"]["width_mm"] = 2.0  # wire diameter
    MissionConfig(**cfg)
