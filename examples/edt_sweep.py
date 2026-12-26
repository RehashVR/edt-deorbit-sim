#!/usr/bin/env python3
"""EDT trade-study sweep script.

Generates three comparison figures in ``outputs/`` using only stdlib
(``math``, ``pathlib``) + ``matplotlib`` + ``edt_deorbit_sim`` (no NumPy,
which is not a direct dependency).

Runs cleanly from any working directory: repo-root-relative paths are
resolved via ``Path(__file__).resolve().parent.parent``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from edt_deorbit_sim.config import MissionConfig
from edt_deorbit_sim.constants import TETHER_MATERIALS
from edt_deorbit_sim.deorbit import simulate_deorbit
from edt_deorbit_sim.linter import lint_mission

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "configs" / "default_bare_edt_leo.yaml"
OUTPUTS_DIR = REPO_ROOT / "outputs"

FCC_LIMIT_YEARS = 5.0
MAX_SIM_YEARS = 30.0

LENGTH_SWEEP_M = [
    750, 850, 950, 1050, 1200, 1400, 1600, 1800, 2000, 2400, 2800, 3200, 3600, 4000,
]
INCLINATION_SWEEP_DEG = [0, 15, 30, 45, 55, 65, 70, 74, 78, 82, 85]


def _orbit_with_profile(config: MissionConfig, profile: str) -> MissionConfig:
    return config.model_copy(
        update={"orbit": config.orbit.model_copy(update={"ionosphere_profile": profile})}
    )


def _config_with_length(config: MissionConfig, length_m: float) -> MissionConfig:
    return config.model_copy(
        update={"tether": config.tether.model_copy(update={"length_m": length_m})}
    )


def _config_with_inclination(config: MissionConfig, inclination_deg: float) -> MissionConfig:
    return config.model_copy(
        update={"orbit": config.orbit.model_copy(update={"inclination_deg": inclination_deg})}
    )


def _config_with_material(config: MissionConfig, material: str) -> MissionConfig:
    return config.model_copy(
        update={"tether": config.tether.model_copy(update={"material": material})}
    )


def _time_label(res) -> str:
    if not res.reached_target:
        return ">30 yr"
    return f"{res.deorbit_time_years:.2f} yr"


def _save(fig, name: str) -> None:
    out = OUTPUTS_DIR / name
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    size_kb = out.stat().st_size / 1024.0
    print(f"  wrote {out} ({size_kb:.1f} kB)")


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    baseline = MissionConfig.from_yaml(CONFIG_PATH)

    # =====================================================================
    # Figure 1: altitude decay comparison
    # =====================================================================
    fig1, ax1 = plt.subplots(figsize=(8, 5))

    traj_defs = [
        ("Baseline EDT (solar_mean_avg)", baseline, True),
        ("Solar min EDT", _orbit_with_profile(baseline, "solar_min_avg"), True),
        ("Solar max EDT", _orbit_with_profile(baseline, "solar_max_avg"), True),
        ("Passive atmospheric-only (no Lorentz)", baseline, False),
    ]

    edt_times: list[float] = []
    for label, cfg, include_lorentz in traj_defs:
        res = simulate_deorbit(cfg, include_lorentz=include_lorentz)
        hist = list(res.history)
        times_yr = [s.time_days / 365.25 for s in hist]
        alts_km = [s.altitude_km for s in hist]
        ax1.plot(
            times_yr,
            alts_km,
            label=f"{label} ({_time_label(res)})",
            linewidth=1.8,
        )
        if res.reached_target:
            edt_times.append(res.deorbit_time_years)

    ax1.axhline(
        250.0, color="k", linestyle="--", linewidth=1, label="Target disposal altitude (250 km)"
    )
    ax1.axvline(
        FCC_LIMIT_YEARS, color="r", linestyle="--", linewidth=1, label="FCC 5-yr PMD limit"
    )

    ax1.set_xlabel("Time (yr)")
    ax1.set_ylabel("Altitude (km)")
    ax1.set_ylim(200, 1060)
    xmax = min(30.0, max(5.5, 1.15 * max(edt_times))) if edt_times else 5.5
    ax1.set_xlim(0.0, xmax)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="best", fontsize=8)
    ax1.set_title(
        "Altitude decay comparison — baseline 2000 m bare-tape EDT, 1000 km -> 250 km"
    )

    _save(fig1, "altitude_decay_comparison.png")

    # =====================================================================
    # Figure 2: tether length vs deorbit time & collision area-time
    # =====================================================================
    lint_res = lint_mission(baseline)
    rec_min_len = lint_res.recommended_min_length_m or 0.0

    length_results: dict[float, object] = {}
    for L in LENGTH_SWEEP_M:
        cfg_L = _config_with_length(baseline, float(L))
        length_results[L] = simulate_deorbit(cfg_L, include_lorentz=True, max_history_points=2)

    reached_lengths: list[float] = []
    deorbit_times: list[float] = []
    area_times: list[float] = []
    unreached: list[tuple[float, object]] = []
    for L in LENGTH_SWEEP_M:
        res = length_results[L]
        if res.reached_target:
            reached_lengths.append(float(L))
            deorbit_times.append(res.deorbit_time_years)
            area_times.append(res.collision_area_time_m2_yr)
        else:
            unreached.append((float(L), res))

    res_2000 = length_results[2000]

    fig2, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(8, 7), sharex=True)

    # Top: Deorbit Time vs Tether Length
    ax_top.plot(
        reached_lengths,
        deorbit_times,
        "o-",
        color="tab:blue",
        linewidth=1.6,
        markersize=5,
        label="Reached target",
    )
    ax_top.axhline(
        FCC_LIMIT_YEARS,
        color="r",
        linestyle="--",
        linewidth=1,
        label=f"FCC 5-yr limit ({FCC_LIMIT_YEARS} yr)",
    )
    ax_top.axhline(
        0.85 * FCC_LIMIT_YEARS,
        color="orange",
        linestyle=":",
        linewidth=1,
        label="85% margin threshold",
    )
    ax_top.axvline(
        rec_min_len,
        color="g",
        linestyle=":",
        linewidth=1,
        label=f"Recommended min length ({rec_min_len:.0f} m)",
    )
    if res_2000.reached_target:
        ax_top.plot(
            2000.0,
            res_2000.deorbit_time_years,
            "o",
            color="red",
            markersize=9,
            label="Baseline 2000 m",
            zorder=5,
        )
    for L, res in unreached:
        ax_top.annotate(
            "timeout",
            (L, 0.0),
            textcoords="offset points",
            xytext=(0, 14),
            ha="center",
            fontsize=7,
            color="red",
        )
    ax_top.set_ylabel("Deorbit Time (yr)")
    ax_top.grid(True, alpha=0.3)
    ax_top.legend(loc="best", fontsize=7)

    # Bottom: Collision Area-Time vs Tether Length
    ax_bot.plot(
        reached_lengths,
        area_times,
        "o-",
        color="tab:green",
        linewidth=1.6,
        markersize=5,
    )
    ax_bot.axhline(
        baseline.compliance.max_collision_area_time_m2_yr,
        color="r",
        linestyle="--",
        linewidth=1,
        label=f"Limit ({baseline.compliance.max_collision_area_time_m2_yr:.0f} m^2*yr)",
    )
    ax_bot.axvline(
        rec_min_len,
        color="g",
        linestyle=":",
        linewidth=1,
        label=f"Recommended min length ({rec_min_len:.0f} m)",
    )
    if res_2000.reached_target:
        ax_bot.plot(
            2000.0,
            res_2000.collision_area_time_m2_yr,
            "o",
            color="red",
            markersize=9,
            label="Baseline 2000 m",
            zorder=5,
        )
    ax_bot.set_xlabel("Tether Length (m)")
    ax_bot.set_ylabel("Collision Area-Time (m^2*yr)")
    ax_bot.grid(True, alpha=0.3)
    ax_bot.legend(loc="best", fontsize=7)

    fig2.suptitle(
        "Tether length vs deorbit time and collision area-time — "
        "baseline solar_mean_avg / 74 deg"
    )
    fig2.tight_layout(rect=[0, 0, 1, 0.96])

    _save(fig2, "tether_length_vs_deorbit.png")

    # =====================================================================
    # Figure 3: inclination & material trade
    # =====================================================================
    fig3, (ax_inc, ax_mat) = plt.subplots(1, 2, figsize=(11, 5))

    # Left: Deorbit Time vs Orbit Inclination
    inc_degs: list[float] = []
    inc_times: list[float] = []
    for inc in INCLINATION_SWEEP_DEG:
        cfg_inc = _config_with_inclination(baseline, float(inc))
        res_inc = simulate_deorbit(cfg_inc, include_lorentz=True, max_history_points=2)
        if res_inc.reached_target:
            inc_degs.append(float(inc))
            inc_times.append(res_inc.deorbit_time_years)

    ax_inc.plot(
        inc_degs,
        inc_times,
        "o-",
        color="tab:purple",
        linewidth=1.6,
        markersize=5,
    )
    ax_inc.axhline(
        FCC_LIMIT_YEARS,
        color="r",
        linestyle="--",
        linewidth=1,
        label=f"FCC 5-yr limit ({FCC_LIMIT_YEARS} yr)",
    )
    ax_inc.axvline(
        74.0, color="g", linestyle=":", linewidth=1, label="Baseline 74 deg"
    )
    ax_inc.set_xlabel("Orbit Inclination (deg)")
    ax_inc.set_ylabel("Deorbit Time (yr)")
    ax_inc.grid(True, alpha=0.3)
    ax_inc.legend(loc="best", fontsize=7)
    if inc_times:
        ax_inc.annotate(
            "Polar/near-polar inclinations exceed the\n30 yr simulation window "
            "(v_rel and B*cos(i) collapse)",
            xy=(82.0, max(inc_times)),
            xytext=(50.0, max(inc_times)),
            fontsize=7,
            ha="right",
            arrowprops={"arrowstyle": "->", "lw": 0.8},
        )
    ax_inc.set_title("Deorbit time vs orbit inclination")

    # Right: Material trade horizontal bar chart
    mat_names: list[str] = []
    mat_reached: list[bool] = []
    mat_times: list[float | None] = []
    mat_mass: list[float] = []
    mat_frac: list[float] = []
    for name in TETHER_MATERIALS:
        cfg_mat = _config_with_material(baseline, name)
        res_mat = simulate_deorbit(cfg_mat, include_lorentz=True, max_history_points=2)
        mat_names.append(name)
        mat_reached.append(res_mat.reached_target)
        mat_times.append(res_mat.deorbit_time_years if res_mat.reached_target else None)
        mat_mass.append(res_mat.tether.mass_kg)
        mat_frac.append(res_mat.tether.mass_fraction * 100.0)

    finite_times = [t for t in mat_times if t is not None]
    xlim_right = max(5.5, (max(finite_times) * 1.6) if finite_times else 5.5)

    y_pos = list(range(len(mat_names)))[::-1]
    for i, (name, reached, time_val, mass, frac) in enumerate(
        zip(mat_names, mat_reached, mat_times, mat_mass, mat_frac)
    ):
        y = y_pos[i]
        if reached:
            color = "#2ca02c" if time_val <= FCC_LIMIT_YEARS else "#ff7f0e"
            ax_mat.barh(y, time_val, color=color, alpha=0.85, height=0.6)
            ax_mat.text(
                time_val + xlim_right * 0.02,
                y,
                f"{time_val:.1f} yr, {mass:.2f} kg ({frac:.1f}%)",
                va="center",
                fontsize=7,
            )
        else:
            ax_mat.barh(
                y,
                xlim_right,
                color="#d3d3d3",
                alpha=0.5,
                hatch="//",
                height=0.6,
                edgecolor="k",
            )
            ax_mat.text(
                xlim_right * 0.98,
                y,
                f">30 yr timeout, {mass:.2f} kg ({frac:.1f}%)",
                va="center",
                ha="right",
                fontsize=7,
                color="#666666",
            )

    ax_mat.axvline(
        FCC_LIMIT_YEARS,
        color="r",
        linestyle="--",
        linewidth=1,
        label=f"FCC 5-yr limit ({FCC_LIMIT_YEARS} yr)",
    )
    ax_mat.set_yticks(y_pos)
    ax_mat.set_yticklabels(mat_names)
    ax_mat.set_xlabel("Deorbit Time (yr)")
    ax_mat.set_xlim(0, xlim_right)
    ax_mat.grid(True, axis="x", alpha=0.3)
    ax_mat.legend(loc="best", fontsize=7)
    ax_mat.set_title("Material trade — deorbit time & tether mass")

    fig3.tight_layout()

    _save(fig3, "inclination_and_material_trade.png")

    print(f"\nAll 3 figures written to {OUTPUTS_DIR}/")


if __name__ == "__main__":
    main()
