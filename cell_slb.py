# Author: Kaifeng ZHU
# This file contains the main functions for battery cell model generation.
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
import os, re
import hashlib
import pickle
import json
from pathlib import Path
from scipy.optimize import curve_fit, minimize
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.interpolate import RegularGridInterpolator

class LUT2D:
    def __init__(self, df: pd.DataFrame):
        df = df.copy()
        df.index = df.index.astype(float)
        df.columns = df.columns.astype(float)
        df = df.sort_index()  # RegularGridInterpolator requires increasing coordinates
        self.soh_grid = df.index.values
        self.soc_grid = df.columns.values
        self.interp = RegularGridInterpolator(
            (self.soh_grid, self.soc_grid),
            df.values,
            bounds_error=False,
            fill_value=None,   # allow extrapolation; fill_value=... could be used instead
        )
        self.soh_min, self.soh_max = self.soh_grid[0], self.soh_grid[-1]
        self.soc_min, self.soc_max = self.soc_grid[0], self.soc_grid[-1]

    def __call__(self, soh: float, soc: float) -> float:
        # Clipping is recommended so extrapolation cannot produce unreasonable values
        soh_c = float(np.clip(soh, self.soh_min, self.soh_max))
        soc_c = float(np.clip(soc, self.soc_min, self.soc_max))
        return float(self.interp((soh_c, soc_c)))

# ---------- 2) 5-min inner simulation: check feasibility for a constant power P ----------
def feasible_constant_power(
    P_w: float,                     # discharge power, W (discharge is positive; for charging pass a negative value or use a separate function)
    soc0: float,
    soh: float,
    Qn_Ah: float,                   # nominal capacity in Ah (per cell)
    Vmin: float,
    Vmax: float,
    I_rated: float,                 # current limit per cell, A
    dt_inner: float,                # inner sub-step in s (1~10 s recommended)
    T: float,                       # outer duration, 300 s
    lut_voc: LUT2D,
    lut_rint: LUT2D,
    lut_r1: LUT2D,
    lut_c1: LUT2D,
    lut_r2: LUT2D,
    lut_c2: LUT2D,
    soc_min: float = 0.0,
    soc_max: float = 1.0,
    mode: str = "discharge",
):

    # The initial SoC must also lie inside the range, otherwise no power is feasible
    soc = float(np.clip(soc0, soc_min, soc_max))

    # Convention: discharge power P_w >= 0
    if P_w < 0:
        return False

    Qa_Ah = soh * Qn_Ah  # usable capacity (Ah)
    if Qa_Ah <= 0:
        return False

    soc = float(np.clip(soc0, 0.0, 1.0))

    # Initial polarisation voltage (0 is acceptable; it can also be inherited from the previous step)
    V1 = 0.0
    V2 = 0.0

    # Initial voltage approximated by Voc
    Voc = lut_voc(soh, soc)
    V = Voc

    n_steps = int(np.ceil(T / dt_inner))
    dt = T / n_steps  # covers the 300 s exactly

    for _ in range(n_steps):
        # Parameter interpolation
        Voc = lut_voc(soh, soc)
        Rint = max(lut_rint(soh, soc), 1e-6)
        R1   = max(lut_r1(soh, soc),   1e-8)
        C1   = max(lut_c1(soh, soc),   1e-8)
        R2   = max(lut_r2(soh, soc),   1e-8)
        C2   = max(lut_c2(soh, soc),   1e-8)

        tau1 = R1 * C1
        tau2 = R2 * C2

        # Constant power -> current (avoiding V=0)
        V_safe = max(V, 0.1)
        if mode == "discharge":
            I = P_w / V_safe  # discharge current (A)
        else:
            I = -P_w / V_safe  # charge current (A)

        # Current limit
        if abs(I) > I_rated:
            return False

        # Exact 2RC discretisation (exponential form)
        a1 = np.exp(-dt / tau1) if tau1 > 1e-9 else 0.0
        a2 = np.exp(-dt / tau2) if tau2 > 1e-9 else 0.0

        V1 = a1 * V1 + (1 - a1) * R1 * I
        V2 = a2 * V2 + (1 - a2) * R2 * I

        # Terminal voltage
        V = Voc - I * Rint - V1 - V2

        # Voltage constraint: discharge mainly checks V >= Vmin, while V > Vmax is also prevented (anomaly)
        if (V < Vmin) or (V > Vmax):
            return False

        # SoC update (coulomb counting)
        # Discharge: SoC decreases
        soc = soc - (I * dt) / (Qa_Ah * 3600.0)
        # Adjust the allowed SoC operating window here
        if (soc < soc_min) or (soc > soc_max):
            return False

    return True

# ---------- 3) Bisection to obtain Pmax(5 min) ----------
def compute_pmax(
    soc0: float,
    soh: float,
    P_upper_w: float,               # upper search bound (W), e.g. a rough bound derived from I_rated*Voc
    Qn_Ah: float,
    Vmin: float,
    Vmax: float,
    I_rated: float,
    dt_inner: float,
    T: float,
    luts: dict,
    tol_w: float = 5.0,             # power tolerance (W)
    max_iter: int = 40,
    soc_min: float = 0.0,
    soc_max: float = 1.0,
    mode: str = "discharge",
):
    lo, hi = 0.0, float(P_upper_w)

    # If even the upper bound is feasible, return it directly
    if feasible_constant_power(
        hi, soc0, soh, Qn_Ah, Vmin, Vmax, I_rated, dt_inner, T,
        luts["Voc"], luts["Rint"], luts["R1"], luts["C1"], luts["R2"], luts["C2"],
        soc_min=soc_min, soc_max=soc_max, mode=mode
    ):
        return hi

    # Bisection
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        ok = feasible_constant_power(
            mid, soc0, soh, Qn_Ah, Vmin, Vmax, I_rated, dt_inner, T,
            luts["Voc"], luts["Rint"], luts["R1"], luts["C1"], luts["R2"], luts["C2"],
            soc_min=soc_min, soc_max=soc_max, mode=mode
        )
        if ok:
            lo = mid
        else:
            hi = mid

        if (hi - lo) < tol_w:
            break

    return lo

# ---------- 2.5) Alternative method: maximum power via time-averaged integration ----------
def feasible_variable_power(
    power_profile: np.ndarray,  # power profile [P1, P2, ..., Pn]
    soc0: float,
    soh: float,
    Qn_Ah: float,
    Vmin: float,
    Vmax: float,
    I_rated: float,
    dt_inner: float,
    T: float,
    lut_voc: LUT2D,
    lut_rint: LUT2D,
    lut_r1: LUT2D,
    lut_c1: LUT2D,
    lut_r2: LUT2D,
    lut_c2: LUT2D,
    soc_min: float = 0.0,
    soc_max: float = 1.0,
    mode: str = "discharge",
):
    """
    Check whether a varying power profile is feasible.
    The power profile may vary within the time window as long as all constraints are satisfied.
    
    Args:
        power_profile: power profile array of length n_steps
        the other arguments are the same as in feasible_constant_power
    
    Returns:
        (is_feasible, average_power, details_dict)
    """
    soc = float(np.clip(soc0, soc_min, soc_max))
    Qa_Ah = soh * Qn_Ah
    if Qa_Ah <= 0:
        return False, 0.0, {}
    
    # Initialisation
    V1 = 0.0
    V2 = 0.0
    Voc = lut_voc(soh, soc)
    V = Voc
    
    n_segments = len(power_profile)
    # Duration of each segment
    dt_segment = T / n_segments
    # Number of inner steps per segment
    n_inner_per_segment = max(1, int(np.ceil(dt_segment / dt_inner)))
    dt = dt_segment / n_inner_per_segment
    
    # Bookkeeping
    voltages = []
    currents = []
    socs = []
    powers = []
    
    # Simulate each power segment
    for seg_idx, P_w in enumerate(power_profile):
        # Sign convention: discharge power is positive and charge power is positive too (handled in build_pmax_lut)
        # Here it is enough to keep the power non-negative
        if mode == "discharge" and P_w < 0:
            P_w = 0.0
        elif mode == "charge" and P_w < 0:
            P_w = 0.0
        
        # Simulate several inner steps inside this segment
        for inner_step in range(n_inner_per_segment):
            # Interpolate the parameters
            Voc = lut_voc(soh, soc)
            Rint = max(lut_rint(soh, soc), 1e-6)
            R1 = max(lut_r1(soh, soc), 1e-8)
            C1 = max(lut_c1(soh, soc), 1e-8)
            R2 = max(lut_r2(soh, soc), 1e-8)
            C2 = max(lut_c2(soh, soc), 1e-8)
            
            tau1 = R1 * C1
            tau2 = R2 * C2
            
            # Compute the current
            V_safe = max(V, 0.1)
            if mode == "discharge":
                I = P_w / V_safe if P_w > 0.01 else 0.0
            else:
                I = -P_w / V_safe if P_w > 0.01 else 0.0
            
            # Check the current constraint
            if abs(I) > I_rated:
                return False, 0.0, {}
            
            # Update the RC circuit
            a1 = np.exp(-dt / tau1) if tau1 > 1e-9 else 0.0
            a2 = np.exp(-dt / tau2) if tau2 > 1e-9 else 0.0
            V1 = a1 * V1 + (1 - a1) * R1 * I
            V2 = a2 * V2 + (1 - a2) * R2 * I
            
            # Compute the terminal voltage
            V = Voc - I * Rint - V1 - V2
            
            # Check the voltage constraint
            if (V < Vmin) or (V > Vmax):
                return False, 0.0, {}
            
            # Update the SOC
            soc = soc - (I * dt) / (Qa_Ah * 3600.0)
            if (soc < soc_min) or (soc > soc_max):
                return False, 0.0, {}
            
            # Record (either only at the last inner step of each segment, or every step)
            if inner_step == n_inner_per_segment - 1:  # last step of the segment
                voltages.append(V)
                currents.append(I)
                socs.append(soc)
                powers.append(P_w)
    
    # Compute the average power (time integral)
    # P_avg = (1/T) * ∫P(t)dt ≈ (1/T) * Σ(P_i * dt_segment_i)
    # Each segment lasts dt_segment and carries power P_i
    average_power = np.sum(power_profile) * dt_segment / T
    
    details = {
        'voltages': np.array(voltages),
        'currents': np.array(currents),
        'socs': np.array(socs),
        'powers': np.array(powers),
    }
    
    return True, average_power, details


def compute_pmax_average(
    soc0: float,
    soh: float,
    P_upper_w: float,
    Qn_Ah: float,
    Vmin: float,
    Vmax: float,
    I_rated: float,
    dt_inner: float,
    T: float,
    luts: dict,
    n_segments: int = 5,  # split the time window into n_segments (reduced to 5 for speed)
    soc_min: float = 0.0,
    soc_max: float = 1.0,
    mode: str = "discharge",
    max_opt_iter: int = 30,  # reduced number of optimisation iterations
    opt_tol: float = 0.01,  # relaxed optimisation tolerance (relative, e.g. 1%)
    initial_power_profile: np.ndarray = None,  # previous result used as the initial guess
    cache: dict = None,  # cache dict holding already computed results
):
    """
    Compute the maximum average power by optimising the power profile.
    Time-averaged: P_avg = (1/T) * ∫P(t)dt
    
    Args:
        n_segments: number of segments the window T is split into; the power may differ in each
        max_opt_iter: maximum number of optimisation iterations (reduced for speed)
        opt_tol: optimisation tolerance (relative, e.g. 0.01 means 1%)
        initial_power_profile: initial power profile (speeds up the optimisation when given)
        cache: cache dict of the form {(soh, soc): (power, profile)}
        the other arguments are the same as in compute_pmax
    
    Returns:
        the maximum feasible average power
    """
    from scipy.optimize import minimize, Bounds
    
    # Check the cache
    cache_key = (soh, soc0)
    if cache is not None and cache_key in cache:
        cached_power, cached_profile = cache[cache_key]
        # Return a cached result directly when it lies in a reasonable range
        if cached_power > 0:
            return cached_power
    
    # Independent of the constant-power method: optimise for the maximum average power directly
    # Objective: maximise the average power (i.e. minimise its negative)
    best_power = 0.0  # start from 0, independent of the constant-power result
    best_profile = None
    n_eval = 0
    
    def objective(power_array):
        nonlocal best_power, best_profile, n_eval
        n_eval += 1
        
        # power_array: [P1, P2, ..., Pn_segments]
        is_feasible, avg_power, _ = feasible_variable_power(
            power_array, soc0, soh, Qn_Ah, Vmin, Vmax, I_rated,
            dt_inner, T, luts["Voc"], luts["Rint"], luts["R1"],
            luts["C1"], luts["R2"], luts["C2"],
            soc_min=soc_min, soc_max=soc_max, mode=mode
        )
        
        # Infeasible profiles return a large penalty
        if not is_feasible:
            return 1e6
        
        # Update the best result
        if avg_power > best_power:
            best_power = avg_power
            best_profile = power_array.copy()
        
        # Return the negative average power (because we minimise)
        return -avg_power
    
    # Initial guess: prefer the provided value, otherwise estimate it from I_rated and Voc
    if initial_power_profile is not None and len(initial_power_profile) == n_segments:
        # Use the previous result as the initial guess (possibly from a neighbouring SOC point)
        initial_power = initial_power_profile.copy()
        # Keep it within a reasonable range
        initial_power = np.clip(initial_power, 0.0, P_upper_w)
    else:
        # Fall back to an estimate based on I_rated and Voc (independent of the constant-power method)
        Voc0 = luts["Voc"](soh, soc0)
        # Rough initial power estimate from I_rated and Voc
        P_estimate = I_rated * Voc0 * 0.8  # 80% as a conservative estimate
        P_estimate = min(P_estimate, P_upper_w)
        initial_power = np.full(n_segments, P_estimate)
    
    # Constraint: keep the power inside a sensible range
    bounds = Bounds(lb=0.0, ub=P_upper_w)
    
    # Optimise (with faster settings)
    try:
        # Absolute tolerance (a percentage of P_upper)
        abs_tol = P_upper_w * opt_tol if P_upper_w > 0 else 0.01
        
        # If the initial guess is infeasible, start from a smaller power
        # First check whether the initial guess is feasible
        is_feasible_init, _, _ = feasible_variable_power(
            initial_power, soc0, soh, Qn_Ah, Vmin, Vmax, I_rated,
            dt_inner, T, luts["Voc"], luts["Rint"], luts["R1"],
            luts["C1"], luts["R2"], luts["C2"],
            soc_min=soc_min, soc_max=soc_max, mode=mode
        )
        
        # If the initial guess is infeasible, bisect to find a feasible range
        if not is_feasible_init:
            # Bisect for the maximum feasible power (used as the initial guess)
            lo, hi = 0.0, P_upper_w
            for _ in range(20):  # at most 20 bisection steps
                mid = 0.5 * (lo + hi)
                test_power = np.full(n_segments, mid)
                is_feasible, _, _ = feasible_variable_power(
                    test_power, soc0, soh, Qn_Ah, Vmin, Vmax, I_rated,
                    dt_inner, T, luts["Voc"], luts["Rint"], luts["R1"],
                    luts["C1"], luts["R2"], luts["C2"],
                    soc_min=soc_min, soc_max=soc_max, mode=mode
                )
                if is_feasible:
                    lo = mid
                    initial_power = np.full(n_segments, mid)
                else:
                    hi = mid
                if (hi - lo) < 0.01:  # accurate enough
                    break
        
        # Try several initial-value strategies so that a feasible solution is found
        best_result_power = 0.0
        best_result_profile = None
        
        # Strategy 1: use the provided or estimated initial value
        initial_values_to_try = [initial_power]
        
        # Strategy 2: if the initial value is infeasible, start from a smaller power
        if not is_feasible_init:
            # Try several different initial power values
            for scale in [0.1, 0.2, 0.3, 0.5, 0.7]:
                test_init = np.full(n_segments, P_upper_w * scale)
                is_feasible_test, _, _ = feasible_variable_power(
                    test_init, soc0, soh, Qn_Ah, Vmin, Vmax, I_rated,
                    dt_inner, T, luts["Voc"], luts["Rint"], luts["R1"],
                    luts["C1"], luts["R2"], luts["C2"],
                    soc_min=soc_min, soc_max=soc_max, mode=mode
                )
                if is_feasible_test:
                    initial_values_to_try.append(test_init)
                    break  # stop at the first feasible value
        
        # Optimise from each initial value
        for init_power in initial_values_to_try:
            # Reset best_power for this attempt
            current_best = 0.0
            current_profile = None
            
            def objective_local(power_array):
                nonlocal current_best, current_profile
                is_feasible, avg_power, _ = feasible_variable_power(
                    power_array, soc0, soh, Qn_Ah, Vmin, Vmax, I_rated,
                    dt_inner, T, luts["Voc"], luts["Rint"], luts["R1"],
                    luts["C1"], luts["R2"], luts["C2"],
                    soc_min=soc_min, soc_max=soc_max, mode=mode
                )
                if not is_feasible:
                    return 1e6
                if avg_power > current_best:
                    current_best = avg_power
                    current_profile = power_array.copy()
                return -avg_power
            
            try:
                result = minimize(
                    objective_local,
                    init_power,
                    method='L-BFGS-B',
                    bounds=bounds,
                    options={
                        'maxiter': max_opt_iter,
                        'ftol': abs_tol,
                        'gtol': abs_tol,
                    }
                )
                
                # Update the global best result
                if current_best > best_result_power:
                    best_result_power = current_best
                    best_result_profile = current_profile
                    best_power = current_best
                    best_profile = current_profile
            except:
                continue
        
        # Rely on the optimisation result only
        final_power = best_result_power
        final_profile = best_result_profile
        
        # If the optimisation fails completely, fall back to a more robust bisection for the maximum feasible power
        if final_power <= 0:
            # First check whether any power is feasible (even a very small one)
            # Start testing from a very small power
            test_powers = [0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]
            best_feasible = 0.0
            best_feasible_profile = None
            
            for test_p in test_powers:
                if test_p > P_upper_w:
                    break
                # Try different power-distribution strategies
                test_profiles = [
                    np.full(n_segments, test_p),  # constant power
                ]
                # For larger powers, also try non-constant profiles
                if test_p > 0.1:
                    test_profiles.extend([
                        np.linspace(test_p * 1.1, test_p * 0.9, n_segments),  # decreasing
                        np.linspace(test_p * 0.9, test_p * 1.1, n_segments),  # increasing
                    ])
                
                for test_profile in test_profiles:
                    test_profile = np.clip(test_profile, 0.0, P_upper_w)
                    is_feasible, avg_power, _ = feasible_variable_power(
                        test_profile, soc0, soh, Qn_Ah, Vmin, Vmax, I_rated,
                        dt_inner, T, luts["Voc"], luts["Rint"], luts["R1"],
                        luts["C1"], luts["R2"], luts["C2"],
                        soc_min=soc_min, soc_max=soc_max, mode=mode
                    )
                    if is_feasible and avg_power > best_feasible:
                        best_feasible = avg_power
                        best_feasible_profile = test_profile.copy()
            
            # Once a feasible solution is found, refine it by bisection
            if best_feasible > 0:
                # Bisect upwards from the feasible power to find the maximum feasible one
                lo = best_feasible
                hi = min(P_upper_w, best_feasible * 2)  # search upwards from the feasible power
                
                for _ in range(20):  # at most 20 bisection steps
                    mid = 0.5 * (lo + hi)
                    test_profiles = [
                        np.full(n_segments, mid),
                        np.linspace(mid * 1.1, mid * 0.9, n_segments),
                        np.linspace(mid * 0.9, mid * 1.1, n_segments),
                    ]
                    
                    found_higher = False
                    for test_profile in test_profiles:
                        test_profile = np.clip(test_profile, 0.0, P_upper_w)
                        is_feasible, avg_power, _ = feasible_variable_power(
                            test_profile, soc0, soh, Qn_Ah, Vmin, Vmax, I_rated,
                            dt_inner, T, luts["Voc"], luts["Rint"], luts["R1"],
                            luts["C1"], luts["R2"], luts["C2"],
                            soc_min=soc_min, soc_max=soc_max, mode=mode
                        )
                        if is_feasible and avg_power > best_feasible:
                            best_feasible = avg_power
                            best_feasible_profile = test_profile.copy()
                            found_higher = True
                    
                    if found_higher:
                        lo = mid
                    else:
                        hi = mid
                    
                    if (hi - lo) < 0.01:
                        break
                
                final_power = best_feasible
                final_profile = best_feasible_profile
        
        # Cache the result
        if cache is not None:
            cache[cache_key] = (final_power, final_profile)
        
        return final_power
    except:
        # On error, fall back to a very small power
        # Check whether a very small power is feasible
        try:
            small_power = np.full(n_segments, 0.1)  # 0.1W
            is_feasible_small, avg_power_small, _ = feasible_variable_power(
                small_power, soc0, soh, Qn_Ah, Vmin, Vmax, I_rated,
                dt_inner, T, luts["Voc"], luts["Rint"], luts["R1"],
                luts["C1"], luts["R2"], luts["C2"],
                soc_min=soc_min, soc_max=soc_max, mode=mode
            )
            if is_feasible_small and avg_power_small > 0:
                if cache is not None:
                    cache[cache_key] = (avg_power_small, small_power)
                return avg_power_small
        except:
            pass
        
        # If everything fails, return 0
        if cache is not None:
            cache[cache_key] = (0.0, None)
        return 0.0


# ---------- 4) Build the LUT (core of option C) ----------
def _compute_single_pmax(
    soh: float,
    soc: float,
    Voc_df, Rint_df, R1_df, C1_df, R2_df, C2_df,
    Qn_Ah: float,
    Vmin: float,
    Vmax: float,
    I_rated: float,
    dt_inner: float,
    T: float,
    P_upper_factor: float,
    soc_min: float,
    soc_max: float,
    mode: str,
    use_average_power: bool,
    n_segments: int,
    max_opt_iter: int,
    opt_tol: float,
):
    """Worker function for parallel computation of a single (soh, soc) point."""
    # Rebuild the LUT2D object inside the worker (LUT2D may not be directly picklable)
    luts = {
        "Voc": LUT2D(Voc_df),
        "Rint": LUT2D(Rint_df),
        "R1": LUT2D(R1_df),
        "C1": LUT2D(C1_df),
        "R2": LUT2D(R2_df),
        "C2": LUT2D(C2_df),
    }
    
    Voc0 = luts["Voc"](soh, soc)
    P_upper = P_upper_factor * I_rated * max(Voc0, Vmin)
    
    # Check the SOC range
    if (soc < soc_min) or (soc > soc_max):
        return 0.0
    
    # Select the computation method
    if use_average_power:
        # Use the time-averaged method (prev_profile is unavailable when running in parallel, the cache is not)
        p = compute_pmax_average(
            soc0=soc, soh=soh,
            P_upper_w=P_upper,
            Qn_Ah=Qn_Ah, Vmin=Vmin, Vmax=Vmax,
            I_rated=I_rated,
            dt_inner=dt_inner, T=T,
            luts=luts,
            n_segments=n_segments,
            soc_min=soc_min, soc_max=soc_max,
            mode=mode,
            max_opt_iter=max_opt_iter,
            opt_tol=opt_tol,
            initial_power_profile=None,  # prev_profile cannot be used when running in parallel
            cache=None,  # each worker is independent when parallel, so no shared cache
        )
    else:
        # Use the constant-power method (the original one)
        p = compute_pmax(
            soc0=soc, soh=soh,
            P_upper_w=P_upper,
            Qn_Ah=Qn_Ah, Vmin=Vmin, Vmax=Vmax,
            I_rated=I_rated,
            dt_inner=dt_inner, T=T,
            luts=luts,
            mode=mode
        )
    
    return p


def build_pmax_lut(
    Voc_df, Rint_df, R1_df, C1_df, R2_df, C2_df,
    Qn_Ah: float,
    Vmin: float,
    Vmax: float,
    I_rated: float,
    dt_inner: float = 5.0,
    T: float = 300.0,
    P_upper_factor: float = 1.2,    # factor applied to the upper bound so it is not too small
    soc_min: float = 0.0,
    soc_max: float = 1.0,
    mode: str = "discharge",
    use_average_power: bool = False,  # use the time-averaged method
    n_segments: int = 5,  # number of window segments for the average-power method (reduced for speed)
    max_opt_iter: int = 30,  # maximum number of optimisation iterations
    opt_tol: float = 0.01,  # optimisation tolerance (relative)
    use_parallel: bool = False,  # use parallel computation
    n_jobs: int = -1,  # number of parallel jobs, -1 uses all CPU cores
):
    # Build the interpolator
    luts = {
        "Voc": LUT2D(Voc_df),
        "Rint": LUT2D(Rint_df),
        "R1": LUT2D(R1_df),
        "C1": LUT2D(C1_df),
        "R2": LUT2D(R2_df),
        "C2": LUT2D(C2_df),
    }

    soh_grid = np.array(sorted(Voc_df.index.astype(float)))
    soc_grid = np.array(sorted(Voc_df.columns.astype(float)))

    Pmax = pd.DataFrame(index=soh_grid, columns=soc_grid, dtype=float)

    if use_parallel:
        # Parallel computation
        try:
            from joblib import Parallel, delayed
            
            # Generate all (soh, soc) combinations
            tasks = []
            for soh in soh_grid:
                for soc in soc_grid:
                    tasks.append((soh, soc))
            
            # Parallel computation
            results = Parallel(n_jobs=n_jobs, verbose=1)(
                delayed(_compute_single_pmax)(
                    soh, soc,
                    Voc_df, Rint_df, R1_df, C1_df, R2_df, C2_df,
                    Qn_Ah, Vmin, Vmax, I_rated,
                    dt_inner, T, P_upper_factor,
                    soc_min, soc_max, mode,
                    use_average_power, n_segments,
                    max_opt_iter, opt_tol,
                )
                for soh, soc in tasks
            )
            
            # Fill the results into the DataFrame
            idx = 0
            for soh in soh_grid:
                for soc in soc_grid:
                    Pmax.loc[soh, soc] = results[idx]
                    idx += 1
                    
        except ImportError:
            print("Warning: joblib not available, falling back to serial computation.")
            print("Install joblib with: pip install joblib")
            use_parallel = False
        except Exception as e:
            print(f"Warning: Parallel computation failed: {e}")
            print("Falling back to serial computation.")
            use_parallel = False
    
    if not use_parallel:
        # Serial computation (start from low SOC and reuse the cache and previous results as the initial guess)
        # Build the interpolator
        luts = {
            "Voc": LUT2D(Voc_df),
            "Rint": LUT2D(Rint_df),
            "R1": LUT2D(R1_df),
            "C1": LUT2D(C1_df),
            "R2": LUT2D(R2_df),
            "C2": LUT2D(C2_df),
        }
        
        # Create the cache dict: {(soh, soc): (power, profile)}
        cache = {} if use_average_power else None
        
        for soh in soh_grid:
            # For each SOH start at low SOC (neighbouring SOC points are similar)
            prev_profile = None  # power profile of the previous SOC point
            
            for soc in soc_grid:
                Voc0 = luts["Voc"](soh, soc)
                # Rough upper bound from the current limit (Vmin or Voc both work for discharge)
                P_upper = P_upper_factor * I_rated * max(Voc0, Vmin)

                # Select the computation method
                if use_average_power:
                    # Use the time-averaged method, passing the previous result as the initial guess
                    p = compute_pmax_average(
                        soc0=soc, soh=soh,
                        P_upper_w=P_upper,
                        Qn_Ah=Qn_Ah, Vmin=Vmin, Vmax=Vmax,
                        I_rated=I_rated,
                        dt_inner=dt_inner, T=T,
                        luts=luts,
                        n_segments=n_segments,
                        soc_min=soc_min, soc_max=soc_max,
                        mode=mode,
                        max_opt_iter=max_opt_iter,
                        opt_tol=opt_tol,
                        initial_power_profile=prev_profile,  # result of the previous SOC point
                        cache=cache,  # pass the cache through
                    )
                    
                    # Update prev_profile for the next SOC point (taken from the cache)
                    cache_key = (soh, soc)
                    if cache_key in cache:
                        _, cached_profile = cache[cache_key]
                        if cached_profile is not None:
                            prev_profile = cached_profile
                else:
                    # Use the constant-power method (the original one)
                    p = compute_pmax(
                        soc0=soc, soh=soh,
                        P_upper_w=P_upper,
                        Qn_Ah=Qn_Ah, Vmin=Vmin, Vmax=Vmax,
                        I_rated=I_rated,
                        dt_inner=dt_inner, T=T,
                        luts=luts,
                        mode=mode
                    )

                # Adjust the allowed SoC operating window here
                if (soc < soc_min) or (soc > soc_max):
                    p = 0.0

                Pmax.loc[soh, soc] = p

    return Pmax

def current_from_power_discharge(P_out_w: float, Voc: float, R: float) -> float:
    """Discharge: P_out = I*(Voc - I*R) with I>=0; returns the current magnitude"""
    P_out_w = max(0.0, float(P_out_w))
    R = max(float(R), 1e-9)
    disc = Voc*Voc - 4.0*R*P_out_w
    disc = max(disc, 0.0)
    return (Voc - disc**0.5) / (2.0*R)

def current_from_power_charge(P_in_w: float, Voc: float, R: float) -> float:
    """Charge: P_in = I*(Voc + I*R) with I>=0; returns the current magnitude"""
    P_in_w = max(0.0, float(P_in_w))
    R = max(float(R), 1e-9)
    disc = Voc*Voc + 4.0*R*P_in_w
    return (-Voc + disc**0.5) / (2.0*R)


@dataclass
class CellSLB:
    """
    Physics-based cell model:
    - Energy-based SOC (from integrated measured V/I)
    - Step power limits derived from data (max avg power over dt window vs SOC)
    """
    # df: pd.DataFrame                # Use the dataset in initialization state!!
    # data_folder: str
    file_path: str
    dt_step_s: float = 300.0         # simulation/control step, e.g. 5 min
    soc_init: float = 0.5            # initial SOC in [0,1]
    # soc_bins: int = 101              # number of SOC grid edges (bins-1 table points)
    soc_min: float = 0.0
    soc_max: float = 1.0
    degradation_column_name: str = 'SOH_1'
    nominal_capacity_Ah: float = 2.1
    max_charge_current: float = 2.1 # Unit in A
    max_discharge_current: float = -10  # Unit in A
    dt_inner_power_limit: float = 5.0
    use_average_power_method: bool = False  # use the time-averaged method to compute Pmax
    n_power_segments: int = 5  # number of window segments for the average-power method (reduced for speed)
    max_opt_iter: int = 30  # maximum number of optimisation iterations
    opt_tol: float = 0.01  # optimisation tolerance (relative, e.g. 0.01 means 1%)
    use_parallel_computation: bool = False  # use parallel computation
    n_jobs: int = -1  # number of parallel jobs: -1 = all CPU cores, 1 = serial
    cache_dir: str = None  # cache directory; no caching when None
    use_cache: bool = True  # use the cache (disabled automatically when cache_dir is None)
    # Before building the LUT used for the power limits, the raw Excel LUT
    # is resampled onto a new grid along the SOC axis.
    # n_soc_grid_points controls the number of points inside [soc_min, soc_max].
    # If it is <= 0 no resampling is done and the original Excel SOC grid is used.
    n_soc_grid_points: int = 0


    # computed fields
    r_init_charge_df: pd.DataFrame = None
    r_init_discharge_df: pd.DataFrame = None
    r1_charge_df: pd.DataFrame = None
    r1_discharge_df: pd.DataFrame = None
    r2_charge_df: pd.DataFrame = None
    r2_discharge_df: pd.DataFrame = None
    c1_charge_df: pd.DataFrame = None
    c1_discharge_df: pd.DataFrame = None
    c2_charge_df: pd.DataFrame = None
    c2_discharge_df: pd.DataFrame = None
    v_oc_df: pd.DataFrame = None
    available_degradation_df: pd.DataFrame = None
    degradation_df: pd.DataFrame = None
    soh: float = None
    soc: float = None
    capacity_Ah: float = None
    efc_cycle: float = None
    luts: dict = None



    def __post_init__(self):
        self._prepare_dataframe_init()

    # ---------------------------
    # Cache management
    # ---------------------------
    def _get_cache_key(self) -> str:
        """Build the cache key (from all relevant parameters)."""
        # Use the file modification time to identify the data source
        file_mtime = os.path.getmtime(self.file_path) if os.path.exists(self.file_path) else 0
        
        # Build the parameter string
        params_str = (
            f"{self.file_path}_{file_mtime}_"
            f"{self.dt_step_s}_{self.soc_min}_{self.soc_max}_"
            f"{self.nominal_capacity_Ah}_{self.max_charge_current}_{self.max_discharge_current}_"
            f"{self.dt_inner_power_limit}_{self.use_average_power_method}_"
            f"{self.n_power_segments}_{self.max_opt_iter}_{self.opt_tol}_"
            f"{self.use_parallel_computation}_{self.n_jobs}_{self.degradation_column_name}"
        )
        
        # Generate the hash
        hash_obj = hashlib.md5(params_str.encode())
        return hash_obj.hexdigest()
    
    def _get_cache_path(self, mode: str) -> Path:
        """Return the cache file path."""
        if not self.use_cache or self.cache_dir is None:
            return None
        
        cache_dir = Path(self.cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        
        cache_key = self._get_cache_key()
        return cache_dir / f"power_limit_{mode}_{cache_key}.pkl"
    
    def _get_params_json_path(self) -> Path:
        """Return the parameter JSON file path."""
        if not self.use_cache or self.cache_dir is None:
            return None
        
        cache_dir = Path(self.cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        
        cache_key = self._get_cache_key()
        return cache_dir / f"cell_params_{cache_key}.json"
    
    def _get_all_params(self) -> dict:
        """Return all relevant parameters (used for saving and validation)."""
        # Get the file modification time
        file_mtime = os.path.getmtime(self.file_path) if os.path.exists(self.file_path) else 0
        
        return {
            "file_path": str(self.file_path),
            "file_mtime": file_mtime,
            "dt_step_s": self.dt_step_s,
            "soc_init": self.soc_init,
            "soc_min": self.soc_min,
            "soc_max": self.soc_max,
            "degradation_column_name": self.degradation_column_name,
            "nominal_capacity_Ah": self.nominal_capacity_Ah,
            "max_charge_current": self.max_charge_current,
            "max_discharge_current": self.max_discharge_current,
            "dt_inner_power_limit": self.dt_inner_power_limit,
            "use_average_power_method": self.use_average_power_method,
            "n_power_segments": self.n_power_segments,
            "max_opt_iter": self.max_opt_iter,
            "opt_tol": self.opt_tol,
            "use_parallel_computation": self.use_parallel_computation,
            "n_jobs": self.n_jobs,
        }
    
    def _verify_params(self, cached_params: dict) -> tuple[bool, list]:
        """
        Check whether the current parameters match the cached ones.
        
        Returns:
            (is_match, differences) - is_match tells whether they match, differences lists the mismatches
        """
        current_params = self._get_all_params()
        differences = []
        
        # Check every parameter
        for key in current_params:
            if key not in cached_params:
                differences.append(f"Missing parameter in cache: {key}")
            elif current_params[key] != cached_params[key]:
                # Floats are compared with a relative tolerance
                if isinstance(current_params[key], float) and isinstance(cached_params[key], float):
                    if abs(current_params[key] - cached_params[key]) > 1e-10:
                        differences.append(
                            f"{key}: current={current_params[key]}, cached={cached_params[key]}"
                        )
                else:
                    differences.append(
                        f"{key}: current={current_params[key]}, cached={cached_params[key]}"
                    )
        
        # Check for parameters that exist in the cache but are missing now
        for key in cached_params:
            if key not in current_params:
                differences.append(f"Extra parameter in cache: {key}")
        
        return len(differences) == 0, differences
    
    def save_power_limits(self, cache_dir: str = None):
        """
        Save the power limits to the cache files together with the parameter JSON file.
        
        Parameters:
            cache_dir: cache directory; self.cache_dir is used when None
        """
        if cache_dir is not None:
            self.cache_dir = cache_dir
        
        if not self.use_cache or self.cache_dir is None:
            print("Warning: cache_dir is None, cannot save power limits.")
            return
        
        # Save the parameter JSON file
        params_path = self._get_params_json_path()
        if params_path:
            params = self._get_all_params()
            with open(params_path, 'w', encoding='utf-8') as f:
                json.dump(params, f, indent=2, ensure_ascii=False)
            # print(f"Saved cell parameters to: {params_path}")
        
        # Save the discharge power limit
        discharge_path = self._get_cache_path("discharge")
        if discharge_path:
            with open(discharge_path, 'wb') as f:
                pickle.dump(self.p_max_discharge_df, f)
            # print(f"Saved discharge power limit to: {discharge_path}")
        
        # Save the charge power limit
        charge_path = self._get_cache_path("charge")
        if charge_path:
            with open(charge_path, 'wb') as f:
                pickle.dump(self.p_max_charge_df, f)
            # print(f"Saved charge power limit to: {charge_path}")
    
    def _load_power_limits(self) -> tuple:
        """
        Load the power limits from the cache files after validating the parameters.
        
        Returns:
            (discharge_df, charge_df) when loading succeeds, otherwise (None, None)
        """
        if not self.use_cache or self.cache_dir is None:
            return None, None
        
        # First check whether the parameter JSON file exists
        params_path = self._get_params_json_path()
        if params_path and params_path.exists():
            try:
                with open(params_path, 'r', encoding='utf-8') as f:
                    cached_params = json.load(f)
                
                # Validate the parameters
                is_match, differences = self._verify_params(cached_params)
                if not is_match:
                    print("=" * 70)
                    print("Warning: Cached parameters do not match current parameters!")
                    print("The following parameters differ:")
                    for diff in differences:
                        print(f"  - {diff}")
                    print("=" * 70)
                    print("Will recompute power limits instead of using cache.")
                    return None, None
                # else:
                #     print("✓ Parameters match cached values. Loading from cache...")
            except Exception as e:
                print(f"Warning: Failed to load/verify parameters JSON: {e}")
                print("Will recompute power limits instead of using cache.")
                return None, None
        else:
            # Without the parameter JSON file the cache may be incomplete, so do not load it
            print("No parameters JSON file found. Will recompute power limits.")
            return None, None
        
        discharge_path = self._get_cache_path("discharge")
        charge_path = self._get_cache_path("charge")
        
        discharge_df = None
        charge_df = None
        
        # Try to load the discharge power limit
        if discharge_path and discharge_path.exists():
            try:
                with open(discharge_path, 'rb') as f:
                    discharge_df = pickle.load(f)
                # print(f"✓ Loaded discharge power limit from: {discharge_path}")
            except Exception as e:
                print(f"Warning: Failed to load discharge power limit: {e}")
        
        # Try to load the charge power limit
        if charge_path and charge_path.exists():
            try:
                with open(charge_path, 'rb') as f:
                    charge_df = pickle.load(f)
                # print(f"✓ Loaded charge power limit from: {charge_path}")
            except Exception as e:
                print(f"Warning: Failed to load charge power limit: {e}")
        
        return discharge_df, charge_df
    
    @classmethod
    def from_json(cls, json_path: str, cache_dir: str = None, use_cache: bool = True):
        """
        Create a CellSLB object from a JSON file.
        
        Parameters:
            json_path: path of the JSON file (e.g. "./cell_cache/cell_params_xxx.json")
            cache_dir: cache directory; inferred from the JSON file location when None
            use_cache: whether to use the cache
        
        Returns:
            the CellSLB object
        
        Example:
            cell = CellSLB.from_json("./cell_cache/cell_params_xxx.json")
        """
        json_path = Path(json_path)
        if not json_path.exists():
            raise FileNotFoundError(f"JSON file not found: {json_path}")
        
        # Read the JSON file
        with open(json_path, 'r', encoding='utf-8') as f:
            params = json.load(f)
        
        # When cache_dir is not given, use the directory of the JSON file
        if cache_dir is None:
            cache_dir = str(json_path.parent)
        
        # Extract the parameters from the JSON (file_mtime is excluded because it is computed at run time)
        cell_params = {
            "file_path": params["file_path"],
            "dt_step_s": params["dt_step_s"],
            "soc_init": params["soc_init"],
            "soc_min": params["soc_min"],
            "soc_max": params["soc_max"],
            "degradation_column_name": params["degradation_column_name"],
            "nominal_capacity_Ah": params["nominal_capacity_Ah"],
            "max_charge_current": params["max_charge_current"],
            "max_discharge_current": params["max_discharge_current"],
            "dt_inner_power_limit": params["dt_inner_power_limit"],
            "use_average_power_method": params["use_average_power_method"],
            "n_power_segments": params["n_power_segments"],
            "max_opt_iter": params["max_opt_iter"],
            "opt_tol": params["opt_tol"],
            "use_parallel_computation": params["use_parallel_computation"],
            "n_jobs": params["n_jobs"],
            "cache_dir": cache_dir,
            "use_cache": use_cache,
        }
        
        # Create the CellSLB object
        cell = cls(**cell_params)
        
        # print(f"✓ Created CellSLB from JSON: {json_path}")
        # print(f"  Cache directory: {cache_dir}")
        
        return cell
    
    @staticmethod
    def find_json_files(cache_dir: str) -> list:
        """
        Find all JSON parameter files in the cache directory.
        
        Parameters:
            cache_dir: path of the cache directory
        
        Returns:
            the list of JSON file paths
        """
        cache_dir = Path(cache_dir)
        if not cache_dir.exists():
            return []
        
        json_files = list(cache_dir.glob("cell_params_*.json"))
        return sorted(json_files)

    # ---------------------------
    # Preprocessing
    # ---------------------------
    def _prepare_dataframe_init(self):
        # Read dataframes.
        self.r_init_charge_df = pd.read_excel(self.file_path, sheet_name='R_init_charge').set_index('SOH/SOC')
        self.r_init_discharge_df = pd.read_excel(self.file_path, sheet_name='R_init_discharge').set_index('SOH/SOC')
        self.r1_charge_df = pd.read_excel(self.file_path, sheet_name='R1_charge').set_index('SOH/SOC')
        self.r1_discharge_df = pd.read_excel(self.file_path, sheet_name='R1_discharge').set_index('SOH/SOC')
        self.r2_charge_df = pd.read_excel(self.file_path, sheet_name='R2_charge').set_index('SOH/SOC')
        self.r2_discharge_df = pd.read_excel(self.file_path, sheet_name='R2_discharge').set_index('SOH/SOC')
        self.c1_charge_df = pd.read_excel(self.file_path, sheet_name='C1_charge').set_index('SOH/SOC')
        self.c1_discharge_df = pd.read_excel(self.file_path, sheet_name='C1_discharge').set_index('SOH/SOC')
        self.c2_charge_df = pd.read_excel(self.file_path, sheet_name='C2_charge').set_index('SOH/SOC')
        self.c2_discharge_df = pd.read_excel(self.file_path, sheet_name='C2_discharge').set_index('SOH/SOC')
        self.v_oc_df = pd.read_excel(self.file_path, sheet_name='V_oc').set_index('SOH/SOC')
        self.available_degradation_df = pd.read_excel(self.file_path, sheet_name='Degradation').set_index('Cycle')

        # Assign degradation df.
        self.degradation_df = self.available_degradation_df[self.degradation_column_name]
        self.degradation_df.columns = ['SOH']

        # If requested, resample every LUT onto a uniform grid over [soc_min, soc_max] along the SOC axis
        if getattr(self, "n_soc_grid_points", 0) and self.n_soc_grid_points > 0:
            # Build the new SOC grid (soc_min and soc_max included)
            n_pts = max(3, int(self.n_soc_grid_points))  # at least 3 points for stable interpolation
            new_soc_grid = np.linspace(self.soc_min, self.soc_max, n_pts)

            def _resample_soc_axis(df: pd.DataFrame, new_soc: np.ndarray) -> pd.DataFrame:
                df_local = df.copy()
                soh_index = df_local.index.astype(float)
                old_soc = df_local.columns.astype(float).values
                new_soc = np.asarray(new_soc, dtype=float)
                data_new = []
                for _, row in df_local.iterrows():
                    values = row.values.astype(float)
                    # Edge values are extended outside the interval during linear interpolation
                    row_new = np.interp(new_soc, old_soc, values)
                    data_new.append(row_new)
                return pd.DataFrame(data_new, index=soh_index, columns=new_soc)

            self.r_init_charge_df    = _resample_soc_axis(self.r_init_charge_df,    new_soc_grid)
            self.r_init_discharge_df = _resample_soc_axis(self.r_init_discharge_df, new_soc_grid)
            self.r1_charge_df        = _resample_soc_axis(self.r1_charge_df,        new_soc_grid)
            self.r1_discharge_df     = _resample_soc_axis(self.r1_discharge_df,     new_soc_grid)
            self.r2_charge_df        = _resample_soc_axis(self.r2_charge_df,        new_soc_grid)
            self.r2_discharge_df     = _resample_soc_axis(self.r2_discharge_df,     new_soc_grid)
            self.c1_charge_df        = _resample_soc_axis(self.c1_charge_df,        new_soc_grid)
            self.c1_discharge_df     = _resample_soc_axis(self.c1_discharge_df,     new_soc_grid)
            self.c2_charge_df        = _resample_soc_axis(self.c2_charge_df,        new_soc_grid)
            self.c2_discharge_df     = _resample_soc_axis(self.c2_discharge_df,     new_soc_grid)
            self.v_oc_df             = _resample_soc_axis(self.v_oc_df,             new_soc_grid)

        # Try to load the power limits from the cache
        cached_discharge_df, cached_charge_df = self._load_power_limits()
        
        # Build power limit dfs (recomputed when the cache cannot be loaded)
        if cached_discharge_df is not None:
            self.p_max_discharge_df = cached_discharge_df
            # print("Using cached discharge power limit.")
        else:
            self.p_max_discharge_df = build_pmax_lut(
            Voc_df=self.v_oc_df,
            Rint_df=self.r_init_discharge_df,
            R1_df=self.r1_discharge_df,
            C1_df=self.c1_discharge_df,
            R2_df=self.r2_discharge_df,
            C2_df=self.c2_discharge_df,
            Qn_Ah=self.nominal_capacity_Ah,
            Vmin=0,
            Vmax=5,
            I_rated= -self.max_discharge_current,
            dt_inner=self.dt_inner_power_limit,
            T=self.dt_step_s,
            soc_min=self.soc_min,
            soc_max=self.soc_max,
            mode="discharge",
            use_average_power=self.use_average_power_method,
            n_segments=self.n_power_segments,
            max_opt_iter=self.max_opt_iter,
            opt_tol=self.opt_tol,
            use_parallel=self.use_parallel_computation,
            n_jobs=self.n_jobs,
            )
            print("Computed discharge power limit (not using cache).")

        # self.p_max_discharge_df = - self.p_max_discharge_df

        # Wrap the interpolator with an SOC-limit check
        base_interp_discharge = LUT2D(self.p_max_discharge_df)
        def p_max_discharge_interp_wrapper(soh, soc):
            if (soc < self.soc_min) or (soc > self.soc_max):
                return 0.0
            return base_interp_discharge(soh, soc)
        self.p_max_discharge_interp = p_max_discharge_interp_wrapper

        # Build charge power limit df (recomputed when the cache cannot be loaded)
        if cached_charge_df is not None:
            self.p_max_charge_df = cached_charge_df
            # print("Using cached charge power limit.")
        else:
            self.p_max_charge_df = build_pmax_lut(
            Voc_df=self.v_oc_df,
            Rint_df=self.r_init_charge_df,
            R1_df=self.r1_charge_df,
            C1_df=self.c1_charge_df,
            R2_df=self.r2_charge_df,
            C2_df=self.c2_charge_df,
            Qn_Ah=self.nominal_capacity_Ah,
            Vmin=0,
            Vmax=5,
            I_rated=self.max_charge_current,
            dt_inner=self.dt_inner_power_limit,
            T=self.dt_step_s,
            soc_min=self.soc_min,
            soc_max=self.soc_max,
            mode="charge",
            use_average_power=self.use_average_power_method,
            n_segments=self.n_power_segments,
            max_opt_iter=self.max_opt_iter,
            opt_tol=self.opt_tol,
            use_parallel=self.use_parallel_computation,
            n_jobs=self.n_jobs,
            )
            print("Computed charge power limit (not using cache).")

        # Wrap the interpolator with an SOC-limit check
        base_interp_charge = LUT2D(self.p_max_charge_df)
        def p_max_charge_interp_wrapper(soh, soc):
            if (soc < self.soc_min) or (soc > self.soc_max):
                return 0.0
            return base_interp_charge(soh, soc)
        self.p_max_charge_interp = p_max_charge_interp_wrapper
        
        # With caching enabled, save automatically so the cache stays up to date
        if cached_discharge_df is not None or cached_charge_df is not None:
            self.save_power_limits()
        # Initilize SOH and SOC.
        self.soh = self.degradation_df.loc[0]
        self.soc = self.soc_init
        self.capacity_Ah = self.nominal_capacity_Ah * self.soh
        self.efc_cycle = 0

        self.luts = {
        "Voc": LUT2D(self.v_oc_df),
        "Rint": LUT2D(self.r_init_discharge_df),
        "R1": LUT2D(self.r1_discharge_df),
        "C1": LUT2D(self.c1_discharge_df),
        "R2": LUT2D(self.r2_discharge_df),
        "C2": LUT2D(self.c2_discharge_df),
        }

    def step(self, p_request_w: float, dt_s: float | None = None) -> dict:
        if dt_s is None:
            dt_s = self.dt_step_s
        dt_s = float(dt_s)

        soc0 = self.soc

        # Add SOH
        soh = np.interp(self.efc_cycle, self.degradation_df.index, self.degradation_df)
        # cap_wh = (self.energy_max_wh - self.energy_min_wh) * soh

        # 1) Data-driven envelope limit (average power ceiling)
        # First check that the SOC lies inside the allowed range
        if (soc0 < self.soc_min) or (soc0 > self.soc_max):
            # Outside the allowed SOC range, so the power limit is 0
            p_env_lim = 0.0
            if p_request_w >= 0:
                p_env_applied = 0.0
            else:
                p_env_applied = 0.0
        else:
            if p_request_w >= 0:
                p_env_lim = self.p_max_charge_interp(soh, soc0)        # W (>=0)
                p_env_applied = float(np.clip(p_request_w, 0.0, p_env_lim))
            else:
                p_env_lim = self.p_max_discharge_interp(soh, soc0)     # W magnitude (>=0)
                p_env_applied = -float(np.clip(-p_request_w, 0.0, p_env_lim))

        # if self.soc <= self.soc_min:
        #     p_applied = 0.0
        # if self.soc >= self.soc_max:
        #     p_applied = 0.0

        # Update SOC.
        Voc0 = self.luts["Voc"](soh, soc0)
        Rint0 = self.luts["Rint"](soh, soc0)
        R10 = self.luts["R1"](soh, soc0)
        C10 = self.luts["C1"](soh, soc0)
        R20 = self.luts["R2"](soh, soc0)
        C20 = self.luts["C2"](soh, soc0)
        Qa_Ah = max(self.nominal_capacity_Ah * soh, 1e-9)
        
        R_overall = Rint0 + R10 + R20

        # disc = Voc0**2 - 4*R_overall*np.abs(p_applied)
        # disc = max(disc, 0.0)

        # I = (Voc0 - disc**0.5) / (2*R_overall)
        # 4) Largest power applicable in this step as set by the SOC limits
        #    Note the power sign convention used here: charge is positive, discharge is negative
        
        # If the envelope limit is 0, return zero power directly
        if abs(p_env_applied) < 1e-9:
            p_applied = 0.0
            I_mag = 0.0
            I_signed = 0.0
            soc = soc0
            P_soc_lim = 0.0  # initialise P_soc_lim to avoid UnboundLocalError
        elif p_env_applied < 0:  # discharge
            # Largest admissible discharge current (so the SOC cannot fall through its lower bound)
            I_soc_lim_raw = max(0.0, (soc0 - self.soc_min) * Qa_Ah * 3600.0 / dt_s)
            
            # Limit the current so the voltage cannot drop below Vmin (Vmin=0 here, but a floor should be kept in practice)
            # Voltage model: V = Voc - I * R_overall, requiring V >= Vmin
            # hence: I <= (Voc - Vmin) / R_overall
            Vmin_safe = 0.1  # safe lower voltage bound (keeps the voltage positive)
            I_voltage_lim = max(0.0, (Voc0 - Vmin_safe) / R_overall) if R_overall > 1e-9 else 0.0
            
            # Take the smaller of the SOC and voltage limits
            I_soc_lim = min(I_soc_lim_raw, I_voltage_lim)
            
            # Convert the current magnitude into the maximum discharge power magnitude
            # Using the power model: P = I * (Voc - I * R)
            if I_soc_lim > 0:
                V_at_I = Voc0 - I_soc_lim * R_overall
                P_soc_lim = max(0.0, I_soc_lim * V_at_I)
            else:
                P_soc_lim = 0.0

            # Final discharge power ceiling = min(envelope, soc limit)
            P_allowed_mag = min(abs(p_env_applied), P_soc_lim)

            p_applied = -P_allowed_mag

            # Back-calculate the discharge current from the discharge power
            I_mag = current_from_power_discharge(P_allowed_mag, Voc0, R_overall)
            I_signed = +I_mag  # discharge: I > 0

            soc = soc0 - (I_signed * dt_s) / (Qa_Ah * 3600.0)

        else:  # charge
            I_soc_lim = max(0.0, (self.soc_max - soc0) * Qa_Ah * 3600.0 / dt_s)
            # Convert the current magnitude into the maximum charge input power
            P_soc_lim = max(0.0, I_soc_lim * (Voc0 + I_soc_lim * R_overall))

            P_allowed = min(p_env_applied, P_soc_lim)
            p_applied = +P_allowed

            # Back-calculate the charge current from the charge power
            I_mag = current_from_power_charge(P_allowed, Voc0, R_overall)
            I_signed = -I_mag  # charge: I < 0 (per our coulomb-counting convention)

            soc = soc0 - (I_signed * dt_s) / (Qa_Ah * 3600.0)  # I_signed<0 => SOC↑



        # if p_applied <= 0:
        #     soc = soc0 - I * dt_s / (self.nominal_capacity_Ah * self.soh * 3600.0)
        # else:
        #     soc = soc0 + I * dt_s / (self.nominal_capacity_Ah * self.soh * 3600.0)

        self.soc = float(np.clip(soc, self.soc_min, self.soc_max))

        

        # 6) Update efc
        delta_efc = np.abs(I_mag * dt_s / (2 * self.nominal_capacity_Ah * 3600))
        self.efc_cycle += delta_efc

        # 7) Update SOH (Asuume linear relationship)
        self.soh = np.interp(self.efc_cycle, self.degradation_df.index, self.degradation_df)

        # 8) Update capacity
        self.capacity_Ah = self.nominal_capacity_Ah * self.soh

        return {
            "soc_before": soc0,
            "soc_after": self.soc,
            "soc_min": self.soc_min,
            "soc_max": self.soc_max,
            "capacity_Ah": self.capacity_Ah,
            "dt_s": dt_s,
            "soh": self.soh,
            "efc_cycle": self.efc_cycle,
            "p_request_w": float(p_request_w),
            "p_envelope_limit_w": float(p_env_lim),
            "p_applied_w": float(p_applied),
            "p_soc_limit_w": float(P_soc_lim),
        }

    def get_step_power_limit_w(self, direction: str = "discharge", soc: float | None = None) -> float:
        """
        Cell envelope power limit (average over dt_step_s) at given (soh, soc).
        Returns a positive magnitude in W.
        """
        if soc is None:
            soc = float(self.soc)

        # The current cell SOH is used here, just as in step()
        soh = float(self.soh)

        # Check that the SOC lies inside the allowed range
        if (soc < self.soc_min) or (soc > self.soc_max):
            # Outside the allowed SOC range, so the power limit is 0
            return 0.0
        
        if direction == "charge":
            return float(max(0.0, self.p_max_charge_interp(soh, soc)))
        elif direction == "discharge":
            return float(max(0.0, self.p_max_discharge_interp(soh, soc)))
        else:
            raise ValueError("direction must be 'charge' or 'discharge'")

def create_cell_from_stored_json(cache_dir, show_info=False):
    json_files = CellSLB.find_json_files(cache_dir)

    if json_files:
        # Use the first JSON file found
        json_path = str(json_files[0])
        # print(f"Find JSON file: {json_path}")
        
        # Create the cell from the JSON file (the cached power limits are loaded automatically)
        cell_from_json = CellSLB.from_json(json_path)
        
        if show_info:
            # Show the parameter information
            print(f"\nCell parameters:")
            print(f"  file_path: {cell_from_json.file_path}")
            print(f"  dt_step_s: {cell_from_json.dt_step_s}")
            print(f"  use_average_power_method: {cell_from_json.use_average_power_method}")
            print(f"  n_power_segments: {cell_from_json.n_power_segments}")
            print(f"  max_opt_iter: {cell_from_json.max_opt_iter}")
        
        return cell_from_json
    else:
        print(f"No JSON file found in {cache_dir}")
