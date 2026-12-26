"""Screening-level space environment and bare-tether electrodynamics.

Implements a lumped, self-consistent orbital-motion-limited (OML) bare-tether
model coupled to:

* an aligned centered-dipole geomagnetic field (no ~11 deg dipole tilt),
* a diurnal-averaged Chapman-layer ionosphere (not IRI-2020 / no local time),
* a single-scale-height exponential LEO atmospheric density
  (not NRLMSISE-00 / no solar-cycle tables),
* circular-orbit kinematics including Earth co-rotation.

Quantities omitted: tether libration/bowing, finite ion collection on the
cathodic segment, sheath expansion beyond OML, gravity-gradient equilibrium
shape, radiation and micrometeoroid (MMoD) cutting, atomic-oxygen erosion,
and temperature-dependent resistivity.

All units are SI unless noted in a field docstring.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .config import MissionConfig, SpacecraftConfig, TetherConfig
from .constants import (
    DEG_TO_RAD,
    EARTH_B0_T,
    EARTH_MU_M3_S2,
    EARTH_RADIUS_M,
    EARTH_ROTATION_RAD_S,
    ELECTRON_MASS_KG,
    ELEMENTARY_CHARGE_C,
    IONOSPHERE_PROFILES,
    REF_ATM_ALTITUDE_M,
    REF_ATM_DENSITY_KG_M3,
    REF_SCALE_HEIGHT_M,
    TETHER_MATERIALS,
    IonosphereProfile,
    TetherMaterial,
)

# Exact short-tether anodic integral:
#   (1/L) * integral_0^L (1 - (s/L)^(3/2)) ds = 3/5 = 0.6
# Used as the conservative average-current ratio  I_avg = 0.6 * I_peak
# and the effective tether Ohmic resistance factor  R_eff = R_ballast + 0.6 * R_tether.
OML_CURRENT_PROFILE_FACTOR: float = 0.6


@dataclass(frozen=True)
class TetherProperties:
    """Derived physical properties of a tether from its configuration."""

    geometry: str  # "bare_tape" or "bare_wire"
    material: str
    length_m: float  # m
    width_m: float  # tape width or wire diameter, m
    thickness_m: float  # tape thickness, m; 0.0 for bare_wire
    cross_section_area_m2: float  # m^2
    perimeter_m: float  # exposed electron-collecting perimeter, m
    projected_width_m: float  # conservative projected width for swept area, m
    swept_area_m2: float  # length_m * projected_width_m, m^2
    mass_kg: float  # tether mass only, kg
    mass_fraction: float  # mass_kg / spacecraft.mass_kg, dimensionless
    line_resistance_ohm_m: float  # Ohm/m
    tether_resistance_ohm: float  # Ohm
    total_resistance_ohm: float  # tether_resistance_ohm + ballast_resistance_ohm, Ohm
    breaking_load_n: float  # tensile_strength_pa * cross_section_area_m2, N


@dataclass(frozen=True)
class EdtEnvironmentPoint:
    """Single-point screening environment and tether electrodynamics at an altitude."""

    altitude_km: float  # km
    orbital_radius_m: float  # m
    orbital_velocity_m_s: float  # m/s
    mean_motion_rad_s: float  # rad/s
    orbital_period_s: float  # s
    b_eq_t: float  # equatorial dipole field magnitude at altitude, T
    v_rel_eff_m_s: float  # orbit-averaged relative eastward velocity incl. co-rotation, m/s
    motional_e_field_v_m: float  # b_eq_t * abs(v_rel_eff_m_s), V/m
    emf_voltage_v: float  # motional_e_field_v_m * tether.length_m, V
    net_driving_voltage_v: float  # max(0.0, emf_voltage_v - cathode_voltage_drop_v), V
    electron_density_m3: float  # m^-3
    oml_collection_coeff_a_v05: float  # (2/3) * eta_a * (e * n_e * p / pi) * L * sqrt(2*e/m_e), A/V^0.5
    peak_current_a: float  # self-consistent anodic peak current at cathode end, A
    avg_current_a: float  # OML_CURRENT_PROFILE_FACTOR * peak_current_a, A
    lorentz_drag_n: float  # avg_current_a * length_m * b_eq_t * abs(cos(inclination)), N
    atm_density_kg_m3: float  # kg/m^3
    atm_drag_n: float  # 0.5 * rho * v^2 * (mass / ballistic_coeff), N
    total_drag_n: float  # lorentz_drag_n + atm_drag_n, N
    lorentz_drag_fraction: float  # lorentz_drag_n / total_drag_n (0.0 if total_drag_n == 0)
    gravity_gradient_tension_n: float  # 1.5 * tether.mass * n^2 * length_m, N
    lorentz_tension_estimate_n: float  # 0.5 * lorentz_drag_n, N
    peak_tension_n: float  # gravity_gradient_tension_n + lorentz_tension_estimate_n, N
    tension_safety_factor: float  # breaking_load_n / peak_tension_n (inf if peak_tension_n == 0)


def circular_orbital_velocity_m_s(altitude_km: float) -> float:
    """Circular-orbit speed at altitude (m/s)."""
    if altitude_km < 0.0:
        raise ValueError("altitude_km must be >= 0.0")
    r = EARTH_RADIUS_M + altitude_km * 1000.0
    return math.sqrt(EARTH_MU_M3_S2 / r)


def orbital_mean_motion_rad_s(altitude_km: float) -> float:
    """Circular-orbit mean motion at altitude (rad/s)."""
    if altitude_km < 0.0:
        raise ValueError("altitude_km must be >= 0.0")
    r = EARTH_RADIUS_M + altitude_km * 1000.0
    return math.sqrt(EARTH_MU_M3_S2 / r**3)


def equatorial_dipole_field_t(altitude_km: float) -> float:
    """Aligned centered-dipole equatorial field magnitude at altitude (T)."""
    if altitude_km < 0.0:
        raise ValueError("altitude_km must be >= 0.0")
    r = EARTH_RADIUS_M + altitude_km * 1000.0
    return EARTH_B0_T * (EARTH_RADIUS_M / r) ** 3


def chapman_electron_density_m3(
    altitude_km: float, profile: IonosphereProfile, multiplier: float = 1.0
) -> float:
    """Diurnal-averaged Chapman F2-layer electron density (m^-3).

    Uses topside scale height above the peak and bottomside below it.
    Returns 0.0 deep below the peak (``-z > 700``) to avoid ``exp`` overflow.
    """
    if altitude_km < 0.0:
        raise ValueError("altitude_km must be >= 0.0")
    if multiplier <= 0.0:
        raise ValueError("multiplier must be > 0.0")
    if altitude_km >= profile.peak_altitude_km:
        scale_km = profile.topside_scale_height_km
    else:
        scale_km = profile.bottomside_scale_height_km
    z = (altitude_km - profile.peak_altitude_km) / scale_km
    if -z > 700.0:
        return 0.0
    return (
        profile.peak_density_m3
        * math.exp(0.5 * (1.0 - z - math.exp(-z)))
        * multiplier
    )


def exponential_atm_density_kg_m3(altitude_km: float, multiplier: float = 1.0) -> float:
    """Single-scale-height exponential LEO atmospheric density (kg/m^3)."""
    if altitude_km < 0.0:
        raise ValueError("altitude_km must be >= 0.0")
    if multiplier <= 0.0:
        raise ValueError("multiplier must be > 0.0")
    return (
        REF_ATM_DENSITY_KG_M3
        * math.exp(-(altitude_km * 1000.0 - REF_ATM_ALTITUDE_M) / REF_SCALE_HEIGHT_M)
        * multiplier
    )


def solve_self_consistent_oml_current_a(
    net_driving_voltage_v: float,
    oml_coeff_a_v05: float,
    effective_resistance_ohm: float,
) -> float:
    """Solve the self-consistent bare-tether OML current (A).

    Governing equation:
        I = oml_coeff * sqrt(max(0.0, net_driving_voltage - I * effective_resistance))
    Solved by 80 bisection iterations on [0, V / R].
    """
    if net_driving_voltage_v < 0.0:
        raise ValueError("net_driving_voltage_v must be >= 0.0")
    if oml_coeff_a_v05 < 0.0:
        raise ValueError("oml_coeff_a_v05 must be >= 0.0")
    if effective_resistance_ohm < 0.0:
        raise ValueError("effective_resistance_ohm must be >= 0.0")
    if net_driving_voltage_v == 0.0 or oml_coeff_a_v05 == 0.0:
        return 0.0
    if effective_resistance_ohm == 0.0:
        return oml_coeff_a_v05 * math.sqrt(net_driving_voltage_v)

    lo = 0.0
    hi = net_driving_voltage_v / effective_resistance_ohm
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        available = max(0.0, net_driving_voltage_v - mid * effective_resistance_ohm)
        rhs = oml_coeff_a_v05 * math.sqrt(available)
        if mid < rhs:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def compute_tether_properties(
    tether: TetherConfig,
    spacecraft: SpacecraftConfig,
    material: TetherMaterial,
) -> TetherProperties:
    """Derive physical tether properties from a tether config + material."""
    width_m = tether.width_mm * 1e-3  # mm -> m
    if tether.geometry == "bare_wire":
        thickness_m = 0.0
        radius_m = 0.5 * width_m
        cross_section_area_m2 = math.pi * radius_m * radius_m
        perimeter_m = math.pi * width_m
        projected_width_m = width_m
    else:  # "bare_tape"
        thickness_m = tether.thickness_um * 1e-6  # um -> m
        cross_section_area_m2 = width_m * thickness_m
        perimeter_m = 2.0 * (width_m + thickness_m)
        projected_width_m = width_m

    length_m = tether.length_m
    swept_area_m2 = length_m * projected_width_m
    mass_kg = cross_section_area_m2 * length_m * material.density_kg_m3
    mass_fraction = mass_kg / spacecraft.mass_kg
    line_resistance_ohm_m = 1.0 / (material.electrical_conductivity_s_m * cross_section_area_m2)
    tether_resistance_ohm = line_resistance_ohm_m * length_m
    total_resistance_ohm = tether_resistance_ohm + tether.ballast_resistance_ohm
    breaking_load_n = material.tensile_strength_pa * cross_section_area_m2

    return TetherProperties(
        geometry=tether.geometry,
        material=tether.material,
        length_m=length_m,
        width_m=width_m,
        thickness_m=thickness_m,
        cross_section_area_m2=cross_section_area_m2,
        perimeter_m=perimeter_m,
        projected_width_m=projected_width_m,
        swept_area_m2=swept_area_m2,
        mass_kg=mass_kg,
        mass_fraction=mass_fraction,
        line_resistance_ohm_m=line_resistance_ohm_m,
        tether_resistance_ohm=tether_resistance_ohm,
        total_resistance_ohm=total_resistance_ohm,
        breaking_load_n=breaking_load_n,
    )


def evaluate_environment_point(
    altitude_km: float,
    config: MissionConfig,
    tether_props: TetherProperties | None = None,
) -> EdtEnvironmentPoint:
    """Evaluate the full screening environment at one altitude (km)."""
    if altitude_km < 0.0:
        raise ValueError("altitude_km must be >= 0.0")

    material = TETHER_MATERIALS[config.tether.material]
    profile = IONOSPHERE_PROFILES[config.orbit.ionosphere_profile]

    if tether_props is None:
        tether_props = compute_tether_properties(
            config.tether, config.spacecraft, material
        )

    r = EARTH_RADIUS_M + altitude_km * 1000.0
    v = circular_orbital_velocity_m_s(altitude_km)
    n = orbital_mean_motion_rad_s(altitude_km)
    orbital_period_s = 2.0 * math.pi / n

    b_eq_t = equatorial_dipole_field_t(altitude_km)

    cos_i = math.cos(config.orbit.inclination_deg * DEG_TO_RAD)
    sin_i = math.sin(config.orbit.inclination_deg * DEG_TO_RAD)
    v_corot_avg = EARTH_ROTATION_RAD_S * r * (1.0 - 0.5 * sin_i * sin_i)
    v_rel_eff = v * cos_i - v_corot_avg

    motional_e_field_v_m = b_eq_t * abs(v_rel_eff)
    emf_voltage_v = motional_e_field_v_m * tether_props.length_m
    net_driving_voltage_v = max(0.0, emf_voltage_v - config.tether.cathode_voltage_drop_v)

    n_e = chapman_electron_density_m3(
        altitude_km, profile, config.orbit.density_multiplier
    )
    oml_coeff = (
        (2.0 / 3.0)
        * config.tether.anode_efficiency
        * (ELEMENTARY_CHARGE_C * n_e * tether_props.perimeter_m / math.pi)
        * tether_props.length_m
        * math.sqrt(2.0 * ELEMENTARY_CHARGE_C / ELECTRON_MASS_KG)
    )

    effective_resistance_ohm = (
        config.tether.ballast_resistance_ohm
        + OML_CURRENT_PROFILE_FACTOR * tether_props.tether_resistance_ohm
    )
    peak_current_a = solve_self_consistent_oml_current_a(
        net_driving_voltage_v, oml_coeff, effective_resistance_ohm
    )
    avg_current_a = OML_CURRENT_PROFILE_FACTOR * peak_current_a

    lorentz_drag_n = avg_current_a * tether_props.length_m * b_eq_t * abs(cos_i)

    rho = exponential_atm_density_kg_m3(
        altitude_km, config.orbit.density_multiplier
    )
    ref_area_m2 = config.spacecraft.mass_kg / config.spacecraft.ballistic_coeff_kg_m2
    atm_drag_n = 0.5 * rho * v * v * ref_area_m2

    total_drag_n = lorentz_drag_n + atm_drag_n
    lorentz_drag_fraction = (
        lorentz_drag_n / total_drag_n if total_drag_n > 0.0 else 0.0
    )

    gravity_gradient_tension_n = (
        1.5 * tether_props.mass_kg * n * n * tether_props.length_m
    )
    lorentz_tension_estimate_n = 0.5 * lorentz_drag_n
    peak_tension_n = gravity_gradient_tension_n + lorentz_tension_estimate_n
    tension_safety_factor = (
        tether_props.breaking_load_n / peak_tension_n
        if peak_tension_n > 0.0
        else float("inf")
    )

    return EdtEnvironmentPoint(
        altitude_km=altitude_km,
        orbital_radius_m=r,
        orbital_velocity_m_s=v,
        mean_motion_rad_s=n,
        orbital_period_s=orbital_period_s,
        b_eq_t=b_eq_t,
        v_rel_eff_m_s=v_rel_eff,
        motional_e_field_v_m=motional_e_field_v_m,
        emf_voltage_v=emf_voltage_v,
        net_driving_voltage_v=net_driving_voltage_v,
        electron_density_m3=n_e,
        oml_collection_coeff_a_v05=oml_coeff,
        peak_current_a=peak_current_a,
        avg_current_a=avg_current_a,
        lorentz_drag_n=lorentz_drag_n,
        atm_density_kg_m3=rho,
        atm_drag_n=atm_drag_n,
        total_drag_n=total_drag_n,
        lorentz_drag_fraction=lorentz_drag_fraction,
        gravity_gradient_tension_n=gravity_gradient_tension_n,
        lorentz_tension_estimate_n=lorentz_tension_estimate_n,
        peak_tension_n=peak_tension_n,
        tension_safety_factor=tension_safety_factor,
    )
