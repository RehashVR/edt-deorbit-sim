"""Post-mission disposal (PMD) compliance linter and tether-length sizing.

Screens a mission configuration against FCC 5-year / legacy IADC 25-year
deorbit rules, broadside swept area-time (no tumbling credit), tether mass
fraction, root tension safety factor, and Lorentz-drag share. Computes the
minimum tether length meeting the deorbit-time gate via bisection.

These are screening-level regulatory gates only and are NOT flight-certified
ODAR/PDM filings. They omit eccentricity, J2/SRP, tether libration/bowing,
MMoD severing, and reentry breakup heating.

All units are SI unless noted in a field docstring.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .config import MissionConfig
from .deorbit import DeorbitResult, simulate_deorbit

PmdStatus = Literal["COMPLIANT", "MARGINAL", "NON_COMPLIANT"]

# Values strictly above 85% of max_deorbit_years or max_collision_area_time_m2_yr
# trigger a tight-margin MARGINAL flag.
SCHEDULE_MARGIN_FRACTION: float = 0.85

# Ordered machine-readable driver tags.
_ACTIVE_FLAG_ORDER: tuple[str, ...] = (
    "deorbit_timeout",
    "fcc_limit_exceeded",
    "legacy_limit_exceeded",
    "area_time_exceeded",
    "mass_fraction_exceeded",
    "tension_sf_violation",
    "lorentz_fraction_low",
    "tight_deorbit_margin",
    "tight_area_time_margin",
)


@dataclass(frozen=True)
class EdtComplianceResult:
    """Outcome of the PMD compliance lint for one mission configuration."""

    mission_name: str
    status: PmdStatus
    deorbit: DeorbitResult
    max_deorbit_years: float  # yr
    legacy_limit_years: float  # yr
    deorbit_margin_years: float  # max_deorbit_years - deorbit_time_years (-inf if not reached), yr
    area_time_margin_m2_yr: float  # max_collision_area_time - deorbit area-time, m^2*yr
    mass_fraction_margin: float  # max_tether_mass_fraction - tether.mass_fraction
    tension_sf_margin: float  # deorbit.min_tension_safety_factor - min_tension_safety_factor
    deorbit_limit_ok: bool  # reached_target and deorbit_time_years <= max_deorbit_years
    legacy_limit_ok: bool  # reached_target and deorbit_time_years <= legacy_limit_years
    area_time_ok: bool  # collision_area_time_m2_yr <= max_collision_area_time_m2_yr
    mass_fraction_ok: bool  # tether.mass_fraction <= max_tether_mass_fraction
    tension_sf_ok: bool  # min_tension_safety_factor >= min_tension_safety_factor
    lorentz_fraction_ok: bool  # lorentz_impulse_fraction >= min_lorentz_drag_fraction
    tight_deorbit_margin: bool  # deorbit_limit_ok and deorbit_time_years > 0.85 * max_deorbit_years
    tight_area_time_margin: bool  # area_time_ok and area-time > 0.85 * max_area_time
    recommended_min_length_m: float | None  # shortest feasible length for deorbit gate, m
    active_flags: tuple[str, ...]  # ordered machine-readable driver tags
    recommendation: str  # concise actionable note


def minimum_tether_length_m(
    config: MissionConfig,
    target_years: float | None = None,
    min_length_m: float = 100.0,
    max_length_m: float = 20_000.0,
    tol_m: float = 1.0,
    max_iterations: int = 24,
) -> float | None:
    """Bisection-size the shortest tether meeting the deorbit-time gate.

    Holds width, thickness, material, orbit, and inclination fixed. Sizes
    strictly for the deorbit-time gate; mass fraction, tension, and area-time
    gates must still be verified at the returned length.

    Returns the conservative feasible upper bound ``hi``, or ``None`` if
    ``max_length_m`` cannot reach ``target`` within ``target`` years.
    """
    if min_length_m <= 0.0:
        raise ValueError("min_length_m must be > 0.0")
    if max_length_m <= min_length_m:
        raise ValueError("max_length_m must be > min_length_m")
    if tol_m <= 0.0:
        raise ValueError("tol_m must be > 0.0")
    if max_iterations < 1:
        raise ValueError("max_iterations must be >= 1")

    target = config.compliance.max_deorbit_years if target_years is None else target_years
    if target <= 0.0:
        raise ValueError("target_years must be > 0.0")

    def build_trial(length_m: float) -> MissionConfig:
        d = config.model_dump()
        d["tether"]["length_m"] = length_m
        d["compliance"]["max_simulation_years"] = target
        return MissionConfig(**d)

    def reaches_target(length_m: float) -> bool:
        trial = build_trial(length_m)
        result = simulate_deorbit(
            trial,
            include_lorentz=True,
            max_history_points=2,
        )
        return result.reached_target and result.deorbit_time_years <= target

    lo = min_length_m
    hi = max_length_m

    if reaches_target(lo):
        return lo
    if not reaches_target(hi):
        return None

    for _ in range(max_iterations):
        if hi - lo <= tol_m:
            break
        mid = 0.5 * (lo + hi)
        if reaches_target(mid):
            hi = mid
        else:
            lo = mid

    return hi


def _build_trial_config(config: MissionConfig, max_sim_years: float) -> MissionConfig:
    compliance = config.compliance.model_copy(update={"max_simulation_years": max_sim_years})
    return config.model_copy(update={"compliance": compliance})


def lint_mission(
    config: MissionConfig,
    deorbit: DeorbitResult | None = None,
    include_lorentz: bool = True,
) -> EdtComplianceResult:
    """Lint a mission configuration against PMD compliance gates.

    Runs ``simulate_deorbit`` when ``deorbit`` is not supplied, evaluates the
    six hard gates, both tight-margin flags, all margins, ``active_flags``,
    ``status``, and ``recommended_min_length_m``.
    """
    if deorbit is None:
        deorbit = simulate_deorbit(config, include_lorentz=include_lorentz)

    compliance = config.compliance
    spacecraft = config.spacecraft
    tether = deorbit.tether

    reached = deorbit.reached_target
    deorbit_time_years = deorbit.deorbit_time_years

    deorbit_limit_ok = reached and deorbit_time_years <= compliance.max_deorbit_years
    legacy_limit_ok = reached and deorbit_time_years <= compliance.legacy_limit_years
    area_time_ok = deorbit.collision_area_time_m2_yr <= compliance.max_collision_area_time_m2_yr
    mass_fraction_ok = tether.mass_fraction <= spacecraft.max_tether_mass_fraction
    tension_sf_ok = deorbit.min_tension_safety_factor >= config.tether.min_tension_safety_factor
    lorentz_fraction_ok = deorbit.lorentz_impulse_fraction >= compliance.min_lorentz_drag_fraction

    deorbit_margin_years = (
        compliance.max_deorbit_years - deorbit_time_years
        if reached
        else float("-inf")
    )
    area_time_margin_m2_yr = (
        compliance.max_collision_area_time_m2_yr - deorbit.collision_area_time_m2_yr
    )
    mass_fraction_margin = spacecraft.max_tether_mass_fraction - tether.mass_fraction
    tension_sf_margin = deorbit.min_tension_safety_factor - config.tether.min_tension_safety_factor

    tight_deorbit_margin = deorbit_limit_ok and deorbit_time_years > (
        SCHEDULE_MARGIN_FRACTION * compliance.max_deorbit_years
    )
    tight_area_time_margin = area_time_ok and deorbit.collision_area_time_m2_yr > (
        SCHEDULE_MARGIN_FRACTION * compliance.max_collision_area_time_m2_yr
    )

    # Ordered active flags.
    flags: list[str] = []
    if not reached:
        flags.append("deorbit_timeout")
    elif deorbit_time_years > compliance.max_deorbit_years:
        flags.append("fcc_limit_exceeded")
    if not legacy_limit_ok:
        flags.append("legacy_limit_exceeded")
    if not area_time_ok:
        flags.append("area_time_exceeded")
    if not mass_fraction_ok:
        flags.append("mass_fraction_exceeded")
    if not tension_sf_ok:
        flags.append("tension_sf_violation")
    if not lorentz_fraction_ok:
        flags.append("lorentz_fraction_low")
    if tight_deorbit_margin:
        flags.append("tight_deorbit_margin")
    if tight_area_time_margin:
        flags.append("tight_area_time_margin")
    active_flags = tuple(flags)

    # Status precedence.
    hard_ok = all(
        [
            deorbit_limit_ok,
            legacy_limit_ok,
            area_time_ok,
            mass_fraction_ok,
            tension_sf_ok,
            lorentz_fraction_ok,
        ]
    )
    if not hard_ok:
        status: PmdStatus = "NON_COMPLIANT"
    elif tight_deorbit_margin or tight_area_time_margin:
        status = "MARGINAL"
    else:
        status = "COMPLIANT"

    # Minimum tether length sizing (Lorentz mode only).
    recommended_min_length_m: float | None = None
    if include_lorentz and deorbit.include_lorentz:
        recommended_min_length_m = minimum_tether_length_m(config)

    # Recommendation text.
    if status == "COMPLIANT":
        rec_len = recommended_min_length_m
        rec = (
            f"All PMD gates pass. Deorbit margin {deorbit_margin_years:.2f} yr "
            f"(<= {compliance.max_deorbit_years} yr FCC / "
            f"{compliance.legacy_limit_years} yr legacy); area-time margin "
            f"{area_time_margin_m2_yr:.1f} m^2*yr. "
        )
        if rec_len is not None:
            rec += (
                f"Recommended minimum tether length for the deorbit-time gate: "
                f"{rec_len:.1f} m (current {tether.length_m:.1f} m); shortening "
                "saves mass but re-verify mass fraction, tension, and area-time."
            )
        else:
            rec += "No minimum-length sizing available in this mode."
    else:
        flag_descriptions = {
            "deorbit_timeout": "did not reach target altitude within max_simulation_years",
            "fcc_limit_exceeded": f"deorbit time {deorbit_time_years:.2f} yr exceeds "
            f"{compliance.max_deorbit_years} yr FCC limit",
            "legacy_limit_exceeded": f"deorbit time {deorbit_time_years:.2f} yr exceeds "
            f"{compliance.legacy_limit_years} yr legacy limit",
            "area_time_exceeded": f"collision area-time "
            f"{deorbit.collision_area_time_m2_yr:.1f} m^2*yr exceeds "
            f"{compliance.max_collision_area_time_m2_yr:.1f} m^2*yr",
            "mass_fraction_exceeded": f"tether mass fraction {tether.mass_fraction:.4f} exceeds "
            f"{spacecraft.max_tether_mass_fraction:.4f}",
            "tension_sf_violation": f"min tension safety factor "
            f"{deorbit.min_tension_safety_factor:.1f} below "
            f"{config.tether.min_tension_safety_factor:.1f}",
            "lorentz_fraction_low": f"Lorentz impulse fraction "
            f"{deorbit.lorentz_impulse_fraction:.3f} below "
            f"{compliance.min_lorentz_drag_fraction:.3f}",
            "tight_deorbit_margin": f"deorbit time within 85% of "
            f"{compliance.max_deorbit_years} yr limit",
            "tight_area_time_margin": f"collision area-time within 85% of "
            f"{compliance.max_collision_area_time_m2_yr:.1f} m^2*yr limit",
        }
        cited = "; ".join(flag_descriptions[f] for f in active_flags)
        rec = f"NON-COMPLIANT/MARGINAL: {cited}. "
        if not deorbit.include_lorentz:
            rec += (
                "Passive atmospheric mode cannot size a Lorentz tether; "
                "lengthening/widening the tape, switching material (e.g. "
                "al_6061_t6 or titanium_grade5 for tension), lowering "
                "inclination, or raising altitude may be required."
            )
        elif recommended_min_length_m is None:
            rec += (
                "No feasible tether length up to the sizing bound can meet the "
                "deorbit-time gate with Lorentz drag alone; adjust orbit, "
                "inclination, width/thickness, or material instead."
            )
        else:
            rec += (
                f"Lengthen the tape to at least {recommended_min_length_m:.1f} m "
                f"(current {tether.length_m:.1f} m), or widen it / switch to a "
                "higher-conductivity material; re-verify mass fraction and "
                "tension at the new length."
            )

    return EdtComplianceResult(
        mission_name=config.mission_name,
        status=status,
        deorbit=deorbit,
        max_deorbit_years=compliance.max_deorbit_years,
        legacy_limit_years=compliance.legacy_limit_years,
        deorbit_margin_years=deorbit_margin_years,
        area_time_margin_m2_yr=area_time_margin_m2_yr,
        mass_fraction_margin=mass_fraction_margin,
        tension_sf_margin=tension_sf_margin,
        deorbit_limit_ok=deorbit_limit_ok,
        legacy_limit_ok=legacy_limit_ok,
        area_time_ok=area_time_ok,
        mass_fraction_ok=mass_fraction_ok,
        tension_sf_ok=tension_sf_ok,
        lorentz_fraction_ok=lorentz_fraction_ok,
        tight_deorbit_margin=tight_deorbit_margin,
        tight_area_time_margin=tight_area_time_margin,
        recommended_min_length_m=recommended_min_length_m,
        active_flags=active_flags,
        recommendation=rec,
    )
