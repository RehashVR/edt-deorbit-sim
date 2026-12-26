"""Report generation for EDT deorbit compliance screening.

Produces a JSON-serializable dict, a Markdown report, and an ASCII-safe
plain-text summary from an :class:`EdtComplianceResult`. Designed to be
dependency-light: standard library only (no NumPy), matching Days 2-4.

All units are SI unless noted in a field docstring.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, is_dataclass
from typing import Any

from pydantic import BaseModel

from .config import MissionConfig
from .linter import EdtComplianceResult, lint_mission


def _to_jsonable(value: Any) -> Any:
    """Recursively convert a value to a JSON-serializable form.

    - Pydantic BaseModel -> model_dump()
    - dataclass -> asdict() (recursively applied)
    - tuple -> list
    - dict -> dict with recursively converted values
    - list -> list with recursively converted values
    - non-finite float (inf/-inf/nan) -> None so json.dumps(allow_nan=False) succeeds
    - other scalars pass through unchanged
    """
    if isinstance(value, BaseModel):
        return _to_jsonable(value.model_dump())
    if is_dataclass(value):
        return _to_jsonable(asdict(value))
    if isinstance(value, dict):
        return {k: _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        return None
    return value


def _fmt(value: Any, nan_repr: str = "N/A") -> str:
    """Format a value for Markdown: None -> nan_repr, non-finite -> inf/-inf."""
    if value is None:
        return nan_repr
    if isinstance(value, float):
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        if math.isnan(value):
            return nan_repr
        return f"{value:g}"
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


@dataclass(frozen=True)
class EdtComplianceReport:
    """A full compliance report: source config plus lint result."""

    config: MissionConfig
    lint: EdtComplianceResult

    def to_dict(self) -> dict[str, Any]:
        """Convert the report to a JSON-serializable dict.

        Nested Pydantic models and dataclasses are flattened via
        ``model_dump()`` / ``asdict()``; tuples become lists and non-finite
        floats become ``None`` so ``json.dumps(..., allow_nan=False)``
        succeeds.
        """
        return _to_jsonable(
            {
                "config": self.config,
                "lint": self.lint,
            }
        )

    def to_markdown(self) -> str:
        """Render a Markdown compliance report."""
        cfg = self.config
        sc = cfg.spacecraft
        tc = cfg.tether
        oc = cfg.orbit
        lint = self.lint
        de = lint.deorbit
        tp = de.tether
        status = lint.status

        lines: list[str] = []
        lines.append(f"# EDT Deorbit Compliance Report: {cfg.mission_name}")
        lines.append("")
        lines.append(
            "| Field | Value |"
        )
        lines.append("| --- | --- |")
        header_rows = [
            ("mission_name", cfg.mission_name),
            ("spacecraft.name", sc.name),
            ("tether.geometry", tc.geometry),
            ("tether.material", tc.material),
            ("orbit.initial_altitude_km", oc.initial_altitude_km),
            ("orbit.target_altitude_km", oc.target_altitude_km),
            ("orbit.inclination_deg", oc.inclination_deg),
            ("orbit.ionosphere_profile", oc.ionosphere_profile),
            ("include_lorentz", de.include_lorentz),
            ("status", status),
            ("deorbit_time_years", de.deorbit_time_years),
            ("deorbit_margin_years", lint.deorbit_margin_years),
            ("active_flags", ", ".join(lint.active_flags) if lint.active_flags else "none"),
        ]
        for name, val in header_rows:
            lines.append(f"| {name} | {_fmt(val)} |")
        lines.append("")

        lines.append("## Tether & Spacecraft Properties")
        lines.append("")
        lines.append("| Field | Value |")
        lines.append("| --- | --- |")
        prop_rows = [
            ("geometry", tp.geometry),
            ("material", tp.material),
            ("length_m", tp.length_m),
            ("width_m", tp.width_m),
            ("thickness_m", tp.thickness_m),
            ("cross_section_area_m2", tp.cross_section_area_m2),
            ("perimeter_m", tp.perimeter_m),
            ("swept_area_m2", tp.swept_area_m2),
            ("mass_kg", tp.mass_kg),
            ("mass_fraction", tp.mass_fraction),
            ("total_mass_kg", de.total_mass_kg),
            ("tether_resistance_ohm", tp.tether_resistance_ohm),
            ("total_resistance_ohm", tp.total_resistance_ohm),
            ("breaking_load_n", tp.breaking_load_n),
        ]
        for name, val in prop_rows:
            lines.append(f"| {name} | {_fmt(val)} |")
        lines.append("")

        lines.append("## Deorbit Performance & Dynamics")
        lines.append("")
        lines.append("| Field | Value |")
        lines.append("| --- | --- |")
        perf_rows = [
            ("include_lorentz", de.include_lorentz),
            ("initial_altitude_km", de.initial_altitude_km),
            ("target_altitude_km", de.target_altitude_km),
            ("final_altitude_km", de.final_altitude_km),
            ("reached_target", de.reached_target),
            ("elapsed_days", de.elapsed_days),
            ("elapsed_years", de.elapsed_years),
            ("deorbit_time_days", de.deorbit_time_days),
            ("deorbit_time_years", de.deorbit_time_years),
            ("total_lorentz_impulse_n_s", de.total_lorentz_impulse_n_s),
            ("total_atm_impulse_n_s", de.total_atm_impulse_n_s),
            ("lorentz_impulse_fraction", de.lorentz_impulse_fraction),
            ("peak_avg_current_a", de.peak_avg_current_a),
            ("peak_anode_current_a", de.peak_anode_current_a),
            ("peak_tension_n", de.peak_tension_n),
            ("min_tension_safety_factor", de.min_tension_safety_factor),
            ("collision_area_time_m2_yr", de.collision_area_time_m2_yr),
        ]
        for name, val in perf_rows:
            lines.append(f"| {name} | {_fmt(val)} |")
        lines.append("")

        lines.append("## Compliance Gates, Sizing & Recommendations")
        lines.append("")
        lines.append("| Field | Value |")
        lines.append("| --- | --- |")
        gate_rows = [
            ("deorbit_limit_ok", lint.deorbit_limit_ok),
            ("legacy_limit_ok", lint.legacy_limit_ok),
            ("area_time_ok", lint.area_time_ok),
            ("mass_fraction_ok", lint.mass_fraction_ok),
            ("tension_sf_ok", lint.tension_sf_ok),
            ("lorentz_fraction_ok", lint.lorentz_fraction_ok),
            ("tight_deorbit_margin", lint.tight_deorbit_margin),
            ("tight_area_time_margin", lint.tight_area_time_margin),
            ("deorbit_margin_years", lint.deorbit_margin_years),
            ("area_time_margin_m2_yr", lint.area_time_margin_m2_yr),
            ("mass_fraction_margin", lint.mass_fraction_margin),
            ("tension_sf_margin", lint.tension_sf_margin),
            ("recommended_min_length_m", lint.recommended_min_length_m),
        ]
        for name, val in gate_rows:
            lines.append(f"| {name} | {_fmt(val)} |")
        lines.append("")
        lines.append("active_flags: " + (", ".join(lint.active_flags) if lint.active_flags else "none"))
        lines.append("")
        lines.append("recommendation: " + lint.recommendation)
        lines.append("")

        # Altitude-decay sample: at most 11 evenly spaced rows, keeping first & last.
        lines.append("## Altitude-Decay Sample")
        lines.append("")
        lines.append(
            "| time_days | time_years | altitude_km | avg_current_a | lorentz_drag_n | "
            "atm_drag_n | lorentz_drag_fraction | peak_tension_n | decay_rate_km_day |"
        )
        lines.append(
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"
        )
        history = list(de.history)
        n = len(history)
        if n <= 11:
            sample = history
        else:
            indices = sorted(
                {round(i * (n - 1) / 10) for i in range(11)}
            )
            sample = [history[i] for i in indices]
        for s in sample:
            lines.append(
                f"| {_fmt(s.time_days)} | {_fmt(s.time_years)} | {_fmt(s.altitude_km)} | "
                f"{_fmt(s.avg_current_a)} | {_fmt(s.lorentz_drag_n)} | {_fmt(s.atm_drag_n)} | "
                f"{_fmt(s.lorentz_drag_fraction)} | {_fmt(s.peak_tension_n)} | {_fmt(s.decay_rate_km_day)} |"
            )
        lines.append("")

        return "\n".join(lines)


def run_lint(config: MissionConfig, include_lorentz: bool = True) -> EdtComplianceReport:
    """Run the compliance lint and wrap it in an :class:`EdtComplianceReport`."""
    lint = lint_mission(config, include_lorentz=include_lorentz)
    return EdtComplianceReport(config=config, lint=lint)


def format_summary(report: EdtComplianceReport) -> str:
    """Concise ASCII-safe plain-text summary for stdout.

    Windows cp1252 safe: uses m, mm, um, km, kg, A, V, N, N*s, Ohm,
    m^2*yr, km/day, days, yr only -- no Unicode symbols.
    """
    cfg = report.config
    tc = cfg.tether
    oc = cfg.orbit
    lint = report.lint
    de = lint.deorbit
    tp = de.tether

    lines: list[str] = []
    lines.append(f"edt-deorbit-sim compliance report: {cfg.mission_name}")
    lines.append("-" * 60)
    lines.append(
        f"Orbit: {oc.initial_altitude_km} km -> {oc.target_altitude_km} km, "
        f"inclination {oc.inclination_deg} deg, profile {oc.ionosphere_profile}"
    )
    lines.append(
        f"Tether: {tc.geometry}, {tc.material}, {tc.length_m} m x {tc.width_mm} mm x "
        f"{tc.thickness_um} um, mass {tp.mass_kg:.4f} kg "
        f"(mass fraction {tp.mass_fraction:.4f})"
    )
    lines.append(
        f"Include Lorentz: {de.include_lorentz}, total resistance {tp.total_resistance_ohm:.4f} Ohm"
    )
    lines.append("")
    lines.append("Deorbit / impulse / tension / area-time:")
    lines.append(
        f"  deorbit_time_years = {de.deorbit_time_years}, final_altitude_km = {de.final_altitude_km}"
    )
    lines.append(
        f"  lorentz_impulse_fraction = {de.lorentz_impulse_fraction:.4f}, "
        f"peak_avg_current_a = {de.peak_avg_current_a:.4f} A"
    )
    lines.append(
        f"  peak_tension_n = {de.peak_tension_n:.4f} N, "
        f"min_tension_safety_factor = {de.min_tension_safety_factor:.1f}"
    )
    lines.append(
        f"  collision_area_time_m2_yr = {de.collision_area_time_m2_yr:.2f} m^2*yr"
    )
    lines.append("")
    lines.append("Compliance gates:")
    lines.append(f"  deorbit_limit_ok = {lint.deorbit_limit_ok}")
    lines.append(f"  legacy_limit_ok = {lint.legacy_limit_ok}")
    lines.append(f"  area_time_ok = {lint.area_time_ok}")
    lines.append(f"  mass_fraction_ok = {lint.mass_fraction_ok}")
    lines.append(f"  tension_sf_ok = {lint.tension_sf_ok}")
    lines.append(f"  lorentz_fraction_ok = {lint.lorentz_fraction_ok}")
    lines.append(
        f"  tight_deorbit_margin = {lint.tight_deorbit_margin}, "
        f"tight_area_time_margin = {lint.tight_area_time_margin}"
    )
    lines.append("")
    lines.append("active_flags: " + (", ".join(lint.active_flags) if lint.active_flags else "none"))
    lines.append(f"recommended_min_length_m = {lint.recommended_min_length_m}")
    lines.append(f"recommendation: {lint.recommendation}")
    lines.append("")
    lines.append(f"Overall status: {lint.status}")
    return "\n".join(lines) + "\n"


def write_json(report: EdtComplianceReport, path: str) -> None:
    """Write ``report.to_dict()`` as formatted JSON with ``allow_nan=False``."""
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(report.to_dict(), handle, indent=2, allow_nan=False)
        handle.write("\n")


def write_markdown(report: EdtComplianceReport, path: str) -> None:
    """Write ``report.to_markdown()`` as UTF-8 Markdown."""
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(report.to_markdown())
