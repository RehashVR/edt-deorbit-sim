"""Unit tests for edt_deorbit_sim.environment screening model."""

import math

import pytest

from edt_deorbit_sim.config import MissionConfig
from edt_deorbit_sim.constants import IONOSPHERE_PROFILES, TETHER_MATERIALS
from edt_deorbit_sim.environment import (
    OML_CURRENT_PROFILE_FACTOR,
    chapman_electron_density_m3,
    compute_tether_properties,
    equatorial_dipole_field_t,
    evaluate_environment_point,
    exponential_atm_density_kg_m3,
    solve_self_consistent_oml_current_a,
)

BASE_CONFIG_PATH = "configs/default_bare_edt_leo.yaml"


def _load_config():
    return MissionConfig.from_yaml(BASE_CONFIG_PATH)


def _baseline_dict(cfg: MissionConfig):
    return {
        "mission_name": cfg.mission_name,
        "spacecraft": {
            "name": cfg.spacecraft.name,
            "mass_kg": cfg.spacecraft.mass_kg,
            "ballistic_coeff_kg_m2": cfg.spacecraft.ballistic_coeff_kg_m2,
            "max_tether_mass_fraction": cfg.spacecraft.max_tether_mass_fraction,
        },
        "tether": {
            "geometry": cfg.tether.geometry,
            "material": cfg.tether.material,
            "length_m": cfg.tether.length_m,
            "width_mm": cfg.tether.width_mm,
            "thickness_um": cfg.tether.thickness_um,
            "anode_efficiency": cfg.tether.anode_efficiency,
            "cathode_voltage_drop_v": cfg.tether.cathode_voltage_drop_v,
            "ballast_resistance_ohm": cfg.tether.ballast_resistance_ohm,
            "min_tension_safety_factor": cfg.tether.min_tension_safety_factor,
        },
        "orbit": {
            "initial_altitude_km": cfg.orbit.initial_altitude_km,
            "target_altitude_km": cfg.orbit.target_altitude_km,
            "inclination_deg": cfg.orbit.inclination_deg,
            "ionosphere_profile": cfg.orbit.ionosphere_profile,
            "density_multiplier": cfg.orbit.density_multiplier,
        },
        "compliance": {
            "max_deorbit_years": cfg.compliance.max_deorbit_years,
            "legacy_limit_years": cfg.compliance.legacy_limit_years,
            "max_collision_area_time_m2_yr": cfg.compliance.max_collision_area_time_m2_yr,
            "min_lorentz_drag_fraction": cfg.compliance.min_lorentz_drag_fraction,
            "max_simulation_years": cfg.compliance.max_simulation_years,
            "time_step_days": cfg.compliance.time_step_days,
        },
    }


def test_compute_tether_properties_baseline():
    cfg = _load_config()
    material = TETHER_MATERIALS[cfg.tether.material]
    props = compute_tether_properties(cfg.tether, cfg.spacecraft, material)

    assert props.cross_section_area_m2 == pytest.approx(1.0e-6)
    assert props.perimeter_m == pytest.approx(0.0401)
    assert props.swept_area_m2 == pytest.approx(40.0)
    assert props.mass_kg == pytest.approx(5.41, rel=1e-4)
    assert 0.0045 < props.mass_fraction < 0.00452
    assert 56.0 < props.tether_resistance_ohm < 56.7
    assert props.breaking_load_n == pytest.approx(110.0)
    assert props.total_resistance_ohm == pytest.approx(props.tether_resistance_ohm)


def test_compute_tether_properties_bare_wire():
    cfg = _load_config()
    material = TETHER_MATERIALS[cfg.tether.material]
    d = _baseline_dict(cfg)
    d["tether"]["geometry"] = "bare_wire"
    d["tether"]["width_mm"] = 2.0
    d["tether"]["thickness_um"] = 999.0
    wire_cfg = MissionConfig(**d)
    props = compute_tether_properties(wire_cfg.tether, wire_cfg.spacecraft, material)

    assert props.thickness_m == 0.0
    assert props.cross_section_area_m2 == pytest.approx(math.pi * 1e-6)
    assert props.perimeter_m == pytest.approx(math.pi * 0.002)
    assert props.projected_width_m == pytest.approx(0.002)


def test_equatorial_dipole_field_t():
    assert equatorial_dipole_field_t(0.0) == pytest.approx(3.12e-5)
    assert 2.0e-5 < equatorial_dipole_field_t(1000.0) < 2.03e-5

    # Strictly decreases with altitude.
    fields = [equatorial_dipole_field_t(h) for h in (0.0, 400.0, 1000.0, 2000.0)]
    assert all(fields[i] > fields[i + 1] for i in range(len(fields) - 1))

    with pytest.raises(ValueError):
        equatorial_dipole_field_t(-1.0)


def test_chapman_electron_density_m3():
    profile = IONOSPHERE_PROFILES["solar_mean_avg"]

    # Exactly peak density at the peak altitude.
    at_peak = chapman_electron_density_m3(profile.peak_altitude_km, profile)
    assert at_peak == pytest.approx(profile.peak_density_m3)

    # Strictly lower both above and below the peak.
    above = chapman_electron_density_m3(profile.peak_altitude_km + 100.0, profile)
    below = chapman_electron_density_m3(profile.peak_altitude_km - 100.0, profile)
    assert above < at_peak
    assert below < at_peak

    # At 1000 km on solar mean avg.
    n_e_1000 = chapman_electron_density_m3(1000.0, profile)
    assert 1.75e11 < n_e_1000 < 1.80e11

    # Linear scaling with multiplier.
    assert chapman_electron_density_m3(1000.0, profile, multiplier=2.0) == pytest.approx(
        2.0 * n_e_1000
    )

    # Deep low altitude: clean, finite, effectively zero (no overflow).
    deep = chapman_electron_density_m3(0.0, profile)
    assert math.isfinite(deep)
    assert deep >= 0.0
    assert deep == pytest.approx(0.0, abs=1e-9)

    with pytest.raises(ValueError):
        chapman_electron_density_m3(-1.0, profile)
    with pytest.raises(ValueError):
        chapman_electron_density_m3(1000.0, profile, multiplier=0.0)
    with pytest.raises(ValueError):
        chapman_electron_density_m3(1000.0, profile, multiplier=-0.5)


def test_exponential_atm_density_kg_m3():
    rho_400 = exponential_atm_density_kg_m3(400.0)
    assert rho_400 == pytest.approx(3.5e-12)

    # Decreases with altitude.
    assert exponential_atm_density_kg_m3(1000.0) < rho_400

    # Linear multiplier scaling.
    assert exponential_atm_density_kg_m3(400.0, multiplier=2.0) == pytest.approx(
        2.0 * 3.5e-12
    )

    with pytest.raises(ValueError):
        exponential_atm_density_kg_m3(-1.0)
    with pytest.raises(ValueError):
        exponential_atm_density_kg_m3(400.0, multiplier=0.0)


def test_solve_self_consistent_oml_current_a():
    # Zero voltage or zero coefficient -> zero current.
    assert solve_self_consistent_oml_current_a(0.0, 1.0, 1.0) == 0.0
    assert solve_self_consistent_oml_current_a(10.0, 0.0, 1.0) == 0.0

    # Zero resistance matches exact short-tether OML formula.
    V = 45.0
    coeff = 0.287
    assert solve_self_consistent_oml_current_a(V, coeff, 0.0) == pytest.approx(
        coeff * math.sqrt(V)
    )

    # Positive resistance root satisfies the governing equation and is lower.
    R = 33.8
    I = solve_self_consistent_oml_current_a(V, coeff, R)
    I_zero_r = solve_self_consistent_oml_current_a(V, coeff, 0.0)
    assert 0.0 < I < I_zero_r
    assert I == pytest.approx(
        coeff * math.sqrt(max(0.0, V - I * R)), rel=1e-9
    )

    # Rejects negative inputs.
    with pytest.raises(ValueError):
        solve_self_consistent_oml_current_a(-1.0, 1.0, 1.0)
    with pytest.raises(ValueError):
        solve_self_consistent_oml_current_a(1.0, -1.0, 1.0)
    with pytest.raises(ValueError):
        solve_self_consistent_oml_current_a(1.0, 1.0, -1.0)


def test_evaluate_environment_point_baseline():
    cfg = _load_config()
    point = evaluate_environment_point(1000.0, cfg)

    assert 7350.0 < point.orbital_velocity_m_s < 7358.0
    assert 9.95e-4 < point.mean_motion_rad_s < 1.00e-3
    assert point.orbital_radius_m == pytest.approx(6371000.0 + 1000.0 * 1000.0)

    assert 0.0345 < point.motional_e_field_v_m < 0.0355
    assert 69.0 < point.emf_voltage_v < 71.0
    assert 44.0 < point.net_driving_voltage_v < 46.0

    assert 0.95 < point.peak_current_a < 1.02
    assert 0.57 < point.avg_current_a < 0.62
    assert point.avg_current_a == pytest.approx(
        OML_CURRENT_PROFILE_FACTOR * point.peak_current_a
    )

    assert 0.0063 < point.lorentz_drag_n < 0.0068
    assert point.lorentz_drag_fraction > 0.9999

    assert 0.0155 < point.gravity_gradient_tension_n < 0.0168
    assert point.tension_safety_factor > 5000.0


def test_evaluate_environment_point_polar_orbit_edge():
    cfg = _load_config()
    d = _baseline_dict(cfg)
    d["orbit"]["inclination_deg"] = 90.0
    polar_cfg = MissionConfig(**d)
    point = evaluate_environment_point(1000.0, polar_cfg)

    assert point.emf_voltage_v < 25.0
    assert point.net_driving_voltage_v == 0.0
    assert point.peak_current_a == 0.0
    assert point.avg_current_a == 0.0
    assert point.lorentz_drag_n == 0.0


def test_evaluate_environment_point_invalid_altitude():
    cfg = _load_config()
    with pytest.raises(ValueError):
        evaluate_environment_point(-1.0, cfg)
