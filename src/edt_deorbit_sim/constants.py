"""Physical and regulatory constants for edt-deorbit-sim screening.

All values are SI units unless noted. These are order-of-magnitude
screening defaults for early mission analysis, not high-fidelity models
(e.g. not NRLMSISE-00, not IRI-2020).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# --- Physical constants ---

G0_M_S2: float = 9.80665  # m/s^2, standard gravity
EARTH_MU_M3_S2: float = 3.986004418e14  # m^3/s^2, Earth gravitational parameter
EARTH_RADIUS_M: float = 6_371_000.0  # m, mean Earth radius
EARTH_B0_T: float = 3.12e-5  # T, equatorial reference geomagnetic field at surface
EARTH_ROTATION_RAD_S: float = 7.2921159e-5  # rad/s, Earth sidereal rotation rate
ELEMENTARY_CHARGE_C: float = 1.602176634e-19  # C, elementary charge
ELECTRON_MASS_KG: float = 9.1093837015e-31  # kg, electron rest mass
BOLTZMANN_J_K: float = 1.380649e-23  # J/K, Boltzmann constant

# --- Atmosphere screening (single-scale-height exponential at LEO ref) ---
REF_ATM_ALTITUDE_M: float = 400_000.0  # m, LEO reference altitude for drag screening
REF_ATM_DENSITY_KG_M3: float = 3.5e-12  # kg/m^3, nominal mean-solar density at 400 km
REF_SCALE_HEIGHT_M: float = 58_000.0  # m, effective thermospheric scale height floor

# --- Time conversions ---
SECONDS_PER_DAY: float = 86_400.0  # s/day
DAYS_PER_YEAR: float = 365.25  # days/yr
SECONDS_PER_YEAR: float = DAYS_PER_YEAR * SECONDS_PER_DAY  # s/yr

# --- Angle conversions ---
DEG_TO_RAD: float = math.pi / 180.0  # rad/deg
RAD_TO_DEG: float = 180.0 / math.pi  # deg/rad

# --- Regulatory disposal limits ---
FCC_PMD_LIMIT_YEARS: float = 5.0  # yr, FCC 5-year LEO post-mission disposal guideline
IADC_LEGACY_LIMIT_YEARS: float = 25.0  # yr, legacy IADC 25-year disposal reference


@dataclass(frozen=True)
class TetherMaterial:
    """Room-temperature screening defaults for a tether material.

    Temperature-dependent resistivity, atomic-oxygen erosion, and
    micrometeoroid cutting are omitted.
    """

    name: str
    description: str
    electrical_conductivity_s_m: float  # S/m, room-temperature screening conductivity
    density_kg_m3: float  # kg/m^3
    tensile_strength_pa: float  # Pa, screening tensile strength

    def __post_init__(self) -> None:
        if not self.electrical_conductivity_s_m > 0.0:
            raise ValueError("electrical_conductivity_s_m must be strictly positive")
        if not self.density_kg_m3 > 0.0:
            raise ValueError("density_kg_m3 must be strictly positive")
        if not self.tensile_strength_pa > 0.0:
            raise ValueError("tensile_strength_pa must be strictly positive")


# Literature-order screening defaults (room temperature only).
TETHER_MATERIALS: dict[str, TetherMaterial] = {
    "al_1350": TetherMaterial(
        name="al_1350",
        description="Aluminum 1350 (electrical grade), annealed",
        electrical_conductivity_s_m=3.55e7,
        density_kg_m3=2705.0,
        tensile_strength_pa=1.10e8,
    ),
    "al_6061_t6": TetherMaterial(
        name="al_6061_t6",
        description="Aluminum 6061-T6",
        electrical_conductivity_s_m=2.50e7,
        density_kg_m3=2700.0,
        tensile_strength_pa=2.76e8,
    ),
    "copper_c101": TetherMaterial(
        name="copper_c101",
        description="Copper C101 (oxygen-free electronic)",
        electrical_conductivity_s_m=5.80e7,
        density_kg_m3=8960.0,
        tensile_strength_pa=2.20e8,
    ),
    "silver_clad_al": TetherMaterial(
        name="silver_clad_al",
        description="Silver-clad aluminum",
        electrical_conductivity_s_m=3.80e7,
        density_kg_m3=2850.0,
        tensile_strength_pa=1.35e8,
    ),
    "titanium_grade5": TetherMaterial(
        name="titanium_grade5",
        description="Titanium Grade 5 (Ti-6Al-4V)",
        electrical_conductivity_s_m=5.80e5,
        density_kg_m3=4430.0,
        tensile_strength_pa=8.80e8,
    ),
}


@dataclass(frozen=True)
class IonosphereProfile:
    """Representative diurnal-averaged Chapman-layer screening defaults.

    Not IRI-2020 and not local-time day/night profiles.
    """

    name: str
    description: str
    peak_density_m3: float  # m^-3, F2-layer peak electron density
    peak_altitude_km: float  # km, F2 peak altitude
    topside_scale_height_km: float  # km, topside scale height
    bottomside_scale_height_km: float  # km, bottomside scale height
    electron_temp_k: float  # K, representative electron temperature

    def __post_init__(self) -> None:
        if not self.peak_density_m3 > 0.0:
            raise ValueError("peak_density_m3 must be strictly positive")
        if not self.peak_altitude_km > 0.0:
            raise ValueError("peak_altitude_km must be strictly positive")
        if not self.topside_scale_height_km > 0.0:
            raise ValueError("topside_scale_height_km must be strictly positive")
        if not self.bottomside_scale_height_km > 0.0:
            raise ValueError("bottomside_scale_height_km must be strictly positive")
        if not self.electron_temp_k > 0.0:
            raise ValueError("electron_temp_k must be strictly positive")


# Representative diurnal-averaged screening defaults (solar activity average).
IONOSPHERE_PROFILES: dict[str, IonosphereProfile] = {
    "solar_min_avg": IonosphereProfile(
        name="solar_min_avg",
        description="Solar minimum diurnal average",
        peak_density_m3=2.5e11,
        peak_altitude_km=280.0,
        topside_scale_height_km=160.0,
        bottomside_scale_height_km=55.0,
        electron_temp_k=1800.0,
    ),
    "solar_mean_avg": IonosphereProfile(
        name="solar_mean_avg",
        description="Solar mean diurnal average",
        peak_density_m3=6.0e11,
        peak_altitude_km=320.0,
        topside_scale_height_km=200.0,
        bottomside_scale_height_km=65.0,
        electron_temp_k=2200.0,
    ),
    "solar_max_avg": IonosphereProfile(
        name="solar_max_avg",
        description="Solar maximum diurnal average",
        peak_density_m3=1.5e12,
        peak_altitude_km=360.0,
        topside_scale_height_km=250.0,
        bottomside_scale_height_km=75.0,
        electron_temp_k=2600.0,
    ),
}
