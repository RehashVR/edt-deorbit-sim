"""Mission, spacecraft, tether, orbit, and compliance configuration.

Pydantic v2 models. Integer YAML values coerce cleanly to floats because
``strict=True`` is not set, and unknown keys are forbidden via
``ConfigDict(extra="forbid")``.

Units: mass kg, length m/mm/um/km, area m^2, density kg/m^2 and kg/m^3,
conductivity S/m, resistance Ohm, voltage V, pressure Pa, angle deg.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic_core import ValidationError

from .constants import IONOSPHERE_PROFILES, TETHER_MATERIALS

__all__ = [
    "ComplianceConfig",
    "MissionConfig",
    "OrbitConfig",
    "SpacecraftConfig",
    "TetherConfig",
    "ValidationError",
]


class SpacecraftConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    mass_kg: float = Field(gt=0.0, description="dry bus mass excluding tether, kg")
    ballistic_coeff_kg_m2: float = Field(default=100.0, gt=0.0)
    max_tether_mass_fraction: float = Field(default=0.05, gt=0.0, le=0.5)


class TetherConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    geometry: Literal["bare_tape", "bare_wire"] = "bare_tape"
    material: str
    length_m: float = Field(default=2000.0, gt=0.0)
    width_mm: float = Field(default=20.0, gt=0.0, description="tape width or wire diameter, mm")
    thickness_um: float = Field(
        default=50.0,
        gt=0.0,
        description="tape thickness, um; unused for bare_wire circular cross-section",
    )
    anode_efficiency: float = Field(default=1.0, gt=0.0, le=1.0)
    cathode_voltage_drop_v: float = Field(default=25.0, ge=0.0)
    ballast_resistance_ohm: float = Field(default=0.0, ge=0.0)
    min_tension_safety_factor: float = Field(default=2.0, gt=0.0)

    @field_validator("material")
    @classmethod
    def _validate_material(cls, value: str) -> str:
        if value not in TETHER_MATERIALS:
            raise ValueError(
                f"unknown tether material {value!r}; expected one of {sorted(TETHER_MATERIALS)}"
            )
        return value


class OrbitConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    initial_altitude_km: float = Field(default=1000.0, ge=200.0, le=2000.0)
    target_altitude_km: float = Field(default=250.0, ge=100.0, le=1500.0)
    inclination_deg: float = Field(default=74.0, ge=0.0, le=180.0)
    ionosphere_profile: str = Field(default="solar_mean_avg")
    density_multiplier: float = Field(default=1.0, gt=0.0)

    @field_validator("ionosphere_profile")
    @classmethod
    def _validate_ionosphere_profile(cls, value: str) -> str:
        if value not in IONOSPHERE_PROFILES:
            raise ValueError(
                f"unknown ionosphere profile {value!r}; expected one of {sorted(IONOSPHERE_PROFILES)}"
            )
        return value

    @model_validator(mode="after")
    def _target_below_initial(self) -> OrbitConfig:
        if self.target_altitude_km >= self.initial_altitude_km:
            raise ValueError("target_altitude_km must be strictly less than initial_altitude_km")
        return self


class ComplianceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_deorbit_years: float = Field(default=5.0, gt=0.0)
    legacy_limit_years: float = Field(default=25.0, gt=0.0)
    max_collision_area_time_m2_yr: float = Field(default=200.0, gt=0.0)
    min_lorentz_drag_fraction: float = Field(default=0.5, ge=0.0, le=1.0)
    max_simulation_years: float = Field(default=30.0, gt=0.0)
    time_step_days: float = Field(default=5.0, gt=0.0)

    @model_validator(mode="after")
    def _simulation_covers_deorbit(self) -> ComplianceConfig:
        if self.max_simulation_years < self.max_deorbit_years:
            raise ValueError("max_simulation_years must be >= max_deorbit_years")
        return self


class MissionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mission_name: str
    spacecraft: SpacecraftConfig
    tether: TetherConfig
    orbit: OrbitConfig
    compliance: ComplianceConfig

    @classmethod
    def from_yaml(cls, path: str | Path) -> MissionConfig:
        with open(path, "r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
        return cls(**data)
