# edt-deorbit-sim

![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)
[![CI](https://github.com/RehashVR/edt-deorbit-sim/actions/workflows/ci.yml/badge.svg)](https://github.com/RehashVR/edt-deorbit-sim/actions)

An open-source Python **electrodynamic tether (EDT) bare-tape deorbiting simulator & post-mission disposal (PMD) compliance linter**—featuring centered-dipole geomagnetic fields, Chapman ionosphere profiles, self-consistent OML bare-tether current collection, pure-Python RK4 orbital decay, tension and collision area-time checks, FCC 5-year vs. legacy IADC 25-year compliance linting, minimum tether-length sizing, and CI-friendly exit codes.

## What It Models

Every stage runs deterministically in pure Python (zero NumPy dependency) from a single spacecraft, tether, orbit, and compliance YAML config:

1. **Geomagnetic Field, Ionosphere & OML Current (`environment.py`)** — Circular LEO kinematics, aligned centered-dipole magnetic field, orbit-averaged co-rotation relative velocity and motional EMF, diurnal-averaged Chapman F2-layer electron density (`solar_min_avg`, `solar_mean_avg`, `solar_max_avg`), single-scale-height exponential drag, bare-tape and bare-wire tether geometry across five materials (`al_1350`, `al_6061_t6`, `copper_c101`, `silver_clad_al`, `titanium_grade5`), bisection-solved self-consistent OML anodic current with cathode voltage drop and Ohmic resistance (`OML_CURRENT_PROFILE_FACTOR = 0.6`), Lorentz drag, and linear gravity-gradient + Lorentz root tension.
2. **RK4 Altitude Decay & Area-Time (`deorbit.py`)** — Classical 4th-order Runge-Kutta integration of circular altitude decay with automatic substepping (`<= 25 km` drop per step), linearly interpolated target-altitude crossings, RK4-integrated Lorentz and atmospheric drag impulses, trajectory peak-current/tension/safety-factor envelopes, and broadside swept collision area-time product (supporting both Lorentz-active and `--passive` atmospheric-only modes).
3. **PMD Compliance Linter & Length Sizing (`linter.py`)** — Evaluates six hard gates (FCC deorbit limit, legacy 25-year limit, collision area-time, tether mass fraction, tension safety factor, Lorentz drag fraction) plus `85%` tight-margin flags into `COMPLIANT` / `MARGINAL` / `NON_COMPLIANT` verdicts, alongside a bisection solver (`minimum_tether_length_m`) reporting the shortest feasible tether length meeting `max_deorbit_years`.
4. **Report Generator & CLI (`report.py`, `cli.py`)** — `edt-deorbit-sim` CLI with ASCII-safe stdout summaries, JSON (`allow_nan=False`, mapping non-finite floats to `null`) and Markdown exports (tether properties, dynamics, compliance gates, and `<= 11`-row altitude-decay sample), `--passive` baseline comparison, `--strict` mode, and CI-friendly exit codes (`0` compliant or non-strict marginal, `1` non-compliant or strict marginal, `2` config/argument error).

## Quickstart

```bash
git clone [https://github.com/RehashVR/edt-deorbit-sim.git](https://github.com/RehashVR/edt-deorbit-sim.git)
cd edt-deorbit-sim
uv sync --dev

# Run against the baseline 1200 kg LEO bare-tape EDT config (exits with code 0, COMPLIANT)
uv run edt-deorbit-sim --config configs/default_bare_edt_leo.yaml

# Compare against passive atmospheric drag only (exits with code 1, NON_COMPLIANT)
uv run edt-deorbit-sim --config configs/default_bare_edt_leo.yaml --passive

# Export full results to JSON and Markdown
uv run edt-deorbit-sim --config configs/default_bare_edt_leo.yaml --json-out report.json --md-out report.md

# Fail on MARGINAL status in CI
uv run edt-deorbit-sim --config configs/default_bare_edt_leo.yaml --strict

# Generate EDT trade-study plots (saved to outputs/)
uv run python examples/edt_sweep.py

# Run tests and linter
uv run pytest
uv run ruff check .
```

## Baseline Screening Result (1200 kg High-LEO Bare-Tape EDT)

Running `configs/default_bare_edt_leo.yaml` (`1200 kg` dry bus, `100 kg/m^2` ballistic coefficient, `1000 km -> 250 km` at `74 deg` inclination, `solar_mean_avg` ionosphere, `al_1350` bare tape `2000 m x 20 mm x 50 um`, `5.41 kg` tether / `0.45%` mass fraction, `40.0 m^2` swept area, `25 V` cathode drop):
* **Deorbit performance:** Reaches `250.0 km` in **`1.28 yr`** (`1.2752 yr`), vs. `> 30 yr` timeout (`final altitude > 999 km`, `1200.0 m²·yr` lower-bound area-time) under passive atmospheric drag alone (`--passive`).
* **Electrodynamics & drag:** **`94.62%`** Lorentz impulse fraction (`0.9462`) with **`1.2731 A`** peak orbit-averaged current.
* **Loads & collision risk:** **`0.0317 N`** peak tension (**`3469.1`** minimum tension safety factor vs. `2.0` required; `110 N` breaking load) and **`51.01 m²·yr`** collision area-time product (vs. `200 m²·yr` limit).
* **Margins & sizing:** All 6 hard gates pass with no tight margins (`active_flags: none`); `3.72 yr` deorbit margin, `148.99 m²·yr` area-time margin, `~0.0455` mass-fraction margin, and **`1057.71 m`** minimum feasible tether length for the `5 yr` FCC limit (`< 2000 m` baseline).
* **Overall verdict:** **`COMPLIANT`** (exit code `0`; `--passive` exits `1` / **`NON_COMPLIANT`**).

> **Note:** All modules use fast analytical screening models (aligned centered geomagnetic dipole without ~11° tilt, diurnal-averaged Chapman F2 ionosphere, single-scale-height exponential drag, short-tether OML anodic collection without cathodic ion current, constant mass circular decay, broadside swept area without tumbling credit, and linear root tension) rather than IRI-2020/NRLMSISE-00 tables, 6-DOF tether libration/bowing simulations, micrometeoroid severing probability, or flight-certified ODAR/PDM filings.

## Sample Figures

![Altitude Decay Comparison Across Solar Activity and Passive Drag](docs/images/altitude_decay_comparison.png)

![Deorbit Time and Collision Area-Time vs Tether Length](docs/images/tether_length_vs_deorbit.png)

![Inclination Sensitivity and Tether Material Trade Study](docs/images/inclination_and_material_trade.png)

## Limitations & Roadmap

* **Higher-fidelity environment:** Add tilted IGRF geomagnetic field modeling, IRI-2020 diurnal/seasonal electron densities, NRLMSISE-00 solar-cycle drag, and eclipse/nightside current modulation.
* **Tether dynamics & survivability:** Incorporate tether libration/bowing angles, finite cathodic ion collection, atomic-oxygen tape erosion, and micrometeoroid severing survival probabilities.
* **Reentry & mission extensions:** Couple terminal decay states into debris-survival / breakup heating checks and support powered thruster-boost / reboost EDT modes.

## License

MIT License — see [LICENSE](LICENSE).