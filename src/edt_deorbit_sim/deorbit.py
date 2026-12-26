"""Circular-orbit RK4 altitude-decay integrator for bare-tether deorbit screening.

Combines Lorentz drag and single-scale-height atmospheric drag to propagate
circular-orbit altitude decay using classical 4th-order Runge-Kutta (RK4).
Uses linearly interpolated deorbit-time crossing at the target altitude,
tracks the peak-tension / safety-factor envelope, impulse-weighted Lorentz
drag fraction, and swept collision area-time product.

This is a circular quasi-steady orbit-decay screening model using constant
bus + tether mass, full broadside tether swept area (L * width_m) without
tumbling reduction, and linear gravity-gradient + Lorentz root tension. It
omits eccentricity, J2 / SRP perturbations, tether libration / bowing,
MMoD severing probability, and reentry breakup heating.

All units are SI unless noted in a field docstring.
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import MissionConfig
from .constants import (
    DAYS_PER_YEAR,
    SECONDS_PER_DAY,
    TETHER_MATERIALS,
)
from .environment import (
    TetherProperties,
    compute_tether_properties,
    evaluate_environment_point,
)

# Maximum altitude drop allowed in a single RK4 step before automatic
# substepping is triggered.
MAX_ALT_DROP_KM_PER_STEP: float = 25.0


@dataclass(frozen=True)
class DeorbitState:
    """Single time-step state of the deorbit trajectory."""

    time_days: float  # days since simulation start
    time_years: float  # years since simulation start
    altitude_km: float  # km
    lorentz_drag_n: float  # N
    atm_drag_n: float  # N
    total_drag_n: float  # N
    lorentz_drag_fraction: float  # dimensionless
    avg_current_a: float  # A (orbit-averaged tether current)
    emf_voltage_v: float  # V (motional EMF)
    peak_tension_n: float  # N (tether root tension at this state)
    tension_safety_factor: float  # dimensionless (inf if peak_tension_n == 0)
    decay_rate_km_day: float  # dh/dt, km/day (negative for decay)


@dataclass(frozen=True)
class DeorbitResult:
    """Result of a deorbit simulation."""

    initial_altitude_km: float  # km
    target_altitude_km: float  # km
    final_altitude_km: float  # km
    include_lorentz: bool  # whether Lorentz drag was active
    tether: TetherProperties
    total_mass_kg: float  # spacecraft.mass_kg + tether.mass_kg, kg
    reached_target: bool  # True if altitude crossed target within max_sim
    elapsed_days: float  # total simulated duration, days
    elapsed_years: float  # yr
    deorbit_time_days: float  # interpolated crossing time, days (inf if not reached)
    deorbit_time_years: float  # yr (inf if not reached)
    total_lorentz_impulse_n_s: float  # RK4 integral of F_L dt, N*s
    total_atm_impulse_n_s: float  # RK4 integral of F_atm dt, N*s
    lorentz_impulse_fraction: float  # J_L / (J_L + J_atm), dimensionless
    peak_avg_current_a: float  # max avg_current_a over trajectory, A
    peak_anode_current_a: float  # max peak (anode) current over trajectory, A
    peak_tension_n: float  # max tension over trajectory, N
    min_tension_safety_factor: float  # min safety factor over trajectory
    collision_area_time_m2_yr: float  # swept_area * elapsed_years, m^2*yr
    history: tuple[DeorbitState, ...]  # downsampled trajectory


def circular_decay_rate_m_s(
    total_drag_n: float, total_mass_kg: float, mean_motion_rad_s: float
) -> float:
    """Circular-orbit altitude decay rate dh/dt (m/s) from total drag.

    Derived from dE/dt = -F_drag * v with E = -mu/(2r) and v = n * r:
        dh/dt = -2 * F_drag / (m * n)
    """
    if total_drag_n < 0.0:
        raise ValueError("total_drag_n must be >= 0.0")
    if total_mass_kg <= 0.0:
        raise ValueError("total_mass_kg must be > 0.0")
    if mean_motion_rad_s <= 0.0:
        raise ValueError("mean_motion_rad_s must be > 0.0")
    return -2.0 * total_drag_n / (total_mass_kg * mean_motion_rad_s)


def _step_rhs(
    altitude_km: float,
    config: MissionConfig,
    tether_props: TetherProperties,
    total_mass_kg: float,
    include_lorentz: bool,
) -> tuple[float, float, float]:
    """Right-hand side for (altitude, J_lorentz, J_atm).

    Returns (dh_dt_km_day, f_lorentz_N, f_atm_N).
    """
    pt = evaluate_environment_point(max(0.0, altitude_km), config, tether_props=tether_props)
    f_lorentz = pt.lorentz_drag_n if include_lorentz else 0.0
    f_total = f_lorentz + pt.atm_drag_n
    dh_dt_km_day = (
        circular_decay_rate_m_s(f_total, total_mass_kg, pt.mean_motion_rad_s)
        * SECONDS_PER_DAY
        / 1000.0
    )
    return dh_dt_km_day, f_lorentz, pt.atm_drag_n


def _rk4_step(
    h: float,
    j_lorentz: float,
    j_atm: float,
    dt_days: float,
    config: MissionConfig,
    tether_props: TetherProperties,
    total_mass_kg: float,
    include_lorentz: bool,
) -> tuple[float, float, float]:
    """One classical RK4 step on state (h, J_L, J_atm) with time in days."""

    def derivs(h_val: float) -> tuple[float, float, float]:
        dh_dt, f_l, f_a = _step_rhs(
            h_val, config, tether_props, total_mass_kg, include_lorentz
        )
        return dh_dt, f_l * SECONDS_PER_DAY, f_a * SECONDS_PER_DAY

    k1 = derivs(h)
    k2 = derivs(h + 0.5 * dt_days * k1[0])
    k3 = derivs(h + 0.5 * dt_days * k2[0])
    k4 = derivs(h + dt_days * k3[0])

    h_new = h + dt_days / 6.0 * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
    j_l_new = j_lorentz + dt_days / 6.0 * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
    j_a_new = j_atm + dt_days / 6.0 * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])
    return h_new, j_l_new, j_a_new


def simulate_deorbit(
    config: MissionConfig,
    tether_props: TetherProperties | None = None,
    include_lorentz: bool = True,
    max_history_points: int = 121,
) -> DeorbitResult:
    """Simulate circular-orbit altitude decay from initial to target altitude.

    Integrates (altitude, J_lorentz, J_atm) from t = 0 to max_simulation_years
    using RK4 with step size time_step_days. Automatically substeps if a
    single step would drop altitude by more than MAX_ALT_DROP_KM_PER_STEP.
    Linearly interpolates the first crossing of target_altitude_km and stops.
    """
    if max_history_points < 2:
        raise ValueError("max_history_points must be >= 2")

    material = TETHER_MATERIALS[config.tether.material]
    if tether_props is None:
        tether_props = compute_tether_properties(
            config.tether, config.spacecraft, material
        )

    total_mass_kg = config.spacecraft.mass_kg + tether_props.mass_kg
    initial_altitude_km = config.orbit.initial_altitude_km
    target_altitude_km = config.orbit.target_altitude_km
    max_days = config.compliance.max_simulation_years * DAYS_PER_YEAR
    dt_days = config.compliance.time_step_days

    def make_state(t_days: float, h_km: float, j_l: float, j_a: float) -> DeorbitState:
        pt = evaluate_environment_point(h_km, config, tether_props=tether_props)
        if include_lorentz:
            lorentz_drag = pt.lorentz_drag_n
            avg_current = pt.avg_current_a
            lorentz_fraction = pt.lorentz_drag_fraction
            peak_tension = pt.peak_tension_n
        else:
            lorentz_drag = 0.0
            avg_current = 0.0
            lorentz_fraction = 0.0
            peak_tension = pt.gravity_gradient_tension_n

        atm_drag = pt.atm_drag_n
        total_drag = lorentz_drag + atm_drag

        dh_dt, _, _ = _step_rhs(
            h_km, config, tether_props, total_mass_kg, include_lorentz
        )

        sf = (
            tether_props.breaking_load_n / peak_tension
            if peak_tension > 0.0
            else float("inf")
        )

        return DeorbitState(
            time_days=t_days,
            time_years=t_days / DAYS_PER_YEAR,
            altitude_km=h_km,
            lorentz_drag_n=lorentz_drag,
            atm_drag_n=atm_drag,
            total_drag_n=total_drag,
            lorentz_drag_fraction=lorentz_fraction,
            avg_current_a=avg_current,
            emf_voltage_v=pt.emf_voltage_v,
            peak_tension_n=peak_tension,
            tension_safety_factor=sf,
            decay_rate_km_day=dh_dt,
        )

    t = 0.0
    h = initial_altitude_km
    j_l = 0.0
    j_a = 0.0

    states: list[DeorbitState] = []
    states.append(make_state(t, h, j_l, j_a))

    peak_avg_current = 0.0
    peak_anode_current = 0.0
    peak_tension = 0.0
    min_safety = float("inf")

    def update_peaks(state: DeorbitState, pt_peak_current: float) -> None:
        nonlocal peak_avg_current, peak_anode_current, peak_tension, min_safety
        peak_avg_current = max(peak_avg_current, state.avg_current_a)
        if include_lorentz and pt_peak_current > peak_anode_current:
            peak_anode_current = pt_peak_current
        peak_tension = max(peak_tension, state.peak_tension_n)
        min_safety = min(min_safety, state.tension_safety_factor)

    # Initial peaks
    pt0 = evaluate_environment_point(h, config, tether_props=tether_props)
    update_peaks(states[0], pt0.peak_current_a)

    reached = False
    t_cross = 0.0
    j_l_cross = 0.0
    j_a_cross = 0.0

    while t < max_days and h > target_altitude_km:
        prev_t, prev_h = t, h
        prev_j_l, prev_j_a = j_l, j_a

        # Estimate decay rate to limit step size.
        pt_est = evaluate_environment_point(h, config, tether_props=tether_props)
        f_est = (
            (pt_est.lorentz_drag_n if include_lorentz else 0.0) + pt_est.atm_drag_n
        )
        dh_dt_est = circular_decay_rate_m_s(
            f_est, total_mass_kg, pt_est.mean_motion_rad_s
        ) * SECONDS_PER_DAY / 1000.0

        dt_actual = min(dt_days, max_days - t)
        if dt_actual <= 0.0:
            break

        # Substep if a full step would drop more than MAX_ALT_DROP_KM_PER_STEP.
        if dh_dt_est < 0.0:
            dt_by_drop = MAX_ALT_DROP_KM_PER_STEP / abs(dh_dt_est)
            dt_actual = min(dt_actual, dt_by_drop)

        h_new, j_l_new, j_a_new = _rk4_step(
            h, j_l, j_a, dt_actual, config, tether_props, total_mass_kg, include_lorentz
        )

        t += dt_actual
        h, j_l, j_a = h_new, j_l_new, j_a_new

        if h <= target_altitude_km:
            # Linearly interpolate the crossing between prev and curr.
            alpha = (prev_h - target_altitude_km) / (prev_h - h)
            alpha = min(max(alpha, 0.0), 1.0)
            t_cross = prev_t + alpha * (t - prev_t)
            j_l_cross = prev_j_l + alpha * (j_l - prev_j_l)
            j_a_cross = prev_j_a + alpha * (j_a - prev_j_a)

            t = t_cross
            h = target_altitude_km
            j_l = j_l_cross
            j_a = j_a_cross
            reached = True

            pt_terminal = evaluate_environment_point(h, config, tether_props=tether_props)
            state = make_state(t, h, j_l, j_a)
            states.append(state)
            update_peaks(state, pt_terminal.peak_current_a)
            break

        pt = evaluate_environment_point(h, config, tether_props=tether_props)
        state = make_state(t, h, j_l, j_a)
        states.append(state)
        update_peaks(state, pt.peak_current_a)

    elapsed_days = t
    elapsed_years = elapsed_days / DAYS_PER_YEAR

    if reached:
        final_altitude_km = target_altitude_km
        deorbit_time_days = elapsed_days
        deorbit_time_years = elapsed_years
        total_j_l = j_l_cross
        total_j_a = j_a_cross
    else:
        final_altitude_km = h
        deorbit_time_days = float("inf")
        deorbit_time_years = float("inf")
        total_j_l = j_l
        total_j_a = j_a

    total_impulse = total_j_l + total_j_a
    lorentz_impulse_fraction = (
        total_j_l / total_impulse if total_impulse > 0.0 else 0.0
    )

    collision_area_time = (
        tether_props.swept_area_m2 * elapsed_years
    )

    # Downsample history evenly, retaining exact first and last states.
    history = _downsample_history(states, max_history_points)

    return DeorbitResult(
        initial_altitude_km=initial_altitude_km,
        target_altitude_km=target_altitude_km,
        final_altitude_km=final_altitude_km,
        include_lorentz=include_lorentz,
        tether=tether_props,
        total_mass_kg=total_mass_kg,
        reached_target=reached,
        elapsed_days=elapsed_days,
        elapsed_years=elapsed_years,
        deorbit_time_days=deorbit_time_days,
        deorbit_time_years=deorbit_time_years,
        total_lorentz_impulse_n_s=total_j_l,
        total_atm_impulse_n_s=total_j_a,
        lorentz_impulse_fraction=lorentz_impulse_fraction,
        peak_avg_current_a=peak_avg_current,
        peak_anode_current_a=peak_anode_current,
        peak_tension_n=peak_tension,
        min_tension_safety_factor=min_safety,
        collision_area_time_m2_yr=collision_area_time,
        history=history,
    )


def _downsample_history(
    states: list[DeorbitState], max_points: int
) -> tuple[DeorbitState, ...]:
    """Downsample ``states`` to at most ``max_points`` entries.

    Always retains the first and last states; evenly spaces the rest.
    """
    if len(states) <= max_points:
        return tuple(states)

    indices = [
        round(i * (len(states) - 1) / (max_points - 1))
        for i in range(max_points)
    ]
    seen: set[int] = set()
    result: list[DeorbitState] = []
    for idx in indices:
        if idx not in seen:
            seen.add(idx)
            result.append(states[idx])
    # Guarantee the last state is present.
    if not result or result[-1] is not states[-1]:
        result.append(states[-1])
    return tuple(result)
