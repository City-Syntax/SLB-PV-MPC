# Author: Kaifeng ZHU
# This file contains the main function of R-DA-MPC control simulation result generation.
import pandas as pd
import numpy as np

from theoratical_limit_calculation import build_system
from theo_dp_core_v2 import (
    precompute_tables_parallel_cell_efc,
    bisect_lambda_for_efc_budget_vectorized,
    solve_for_lambda_numba,
    bisect_lambda_warm_start
)
from theoratical_limit_calculation import get_fixed_soh, build_global_actions, build_soc_dependent_actions

# ========== Data used when computing the "next day action" (without calibration) ==========
# Step A: solve the daily lambda (bisection):
#   - df_day_dp: the 24h Demand_Predicted, PV_Predicted and Price of the day (predictions only)
#   - system.soc: SOC at the start of the day (from yesterday's simulation step, i.e. yesterday's actual Demand/PV and p_plan)
#   - system.pack.cell.efc_cycle: current cumulative EFC (from the historical simulation)
#   - EFC_budget_day: (EFC_remaining / days_remaining) * (1 - safety_margin)
#   - lam_prev: the lambda obtained yesterday (absent on the first day, used as lam_init for a warm start)
# Step B: use lambda to obtain the daily p_plan (solve_for_lambda_numba):
#   - the same df_day_dp, system.soc and lam_star; inside the DP only Demand/PV/Price of test_df and lam are used
# Hence lambda is set by "meeting the EFC budget": if both runs used a similar historical EFC the lambda is the same, and for a large lambda the optimal policy uses the battery little, largely independent of net_load.

def efc_budget_for_window(window_hours, life_years=5.0, efc_eol=300.0):
    life_hours = life_years * 365.0 * 24.0
    return (window_hours / life_hours) * efc_eol

def make_search_window_df(df, day_start, past_weeks=4, check_output=False):
    """
    window = [day_start - past_weeks*7 days, day_start + 1 day), i.e. [past_start, day_end) left-closed and right-open.
    The past part (index < day_start) uses the actual Demand/PV; the coming day (index >= day_start, covering 00:00~23:00 of day_start) uses the predictions.
    Note: the past dominates the window (roughly 87.5% actual data when past_weeks=1),
    so the calibrated lambda is strongly influenced by the actual load: if the zero-prediction run uses it, the policy drifts towards "use the battery little"
    and may therefore look similar to the perfect-prediction run. For a zero-prediction comparison, try calib_every_days=None first.
    """
    past_start = day_start - pd.Timedelta(days=past_weeks * 7)
    day_end = day_start + pd.Timedelta(days=1)
    # Closed interval: from past_start to the last hour of day_start (day_end - 1h)
    w = df.loc[past_start: day_end - pd.Timedelta(hours=1)].copy()

    # Key step: build the Demand/PV the DP needs (actual for the past, predicted for the coming day)
    # Rows with index >= day_start (including 00:00 of day_start) count as "future" and use the predictions
    is_future = w.index >= day_start
    w["Demand_dp"] = np.where(is_future, w["Demand_Predicted"].values, w["Demand"].values)
    w["PV_dp"] = np.where(is_future, w["PV_Predicted"].values, w["PV"].values)

    # The DP core (theo_dp_core_v2) needs Buy_Price and Sell_Price; if raw only has Price, use it for both
    if "Buy_Price" in w.columns and "Sell_Price" in w.columns:
        out = w[["Demand_dp", "PV_dp", "Buy_Price", "Sell_Price"]].rename(
            columns={"Demand_dp": "Demand", "PV_dp": "PV"}
        )
    else:
        out = w[["Demand_dp", "PV_dp", "Price"]].rename(
            columns={"Demand_dp": "Demand", "PV_dp": "PV", "Price": "Buy_Price"}
        )
        out["Sell_Price"] = w["Price"].values

    if check_output:
        _check_search_window_out(out, w, day_start, is_future)
        # print(day_start)
        # if day_start == pd.Timestamp('2021-12-27'):
        #     print(out)
    return out


def _check_search_window_out(out, w, day_start, is_future):
    """Validate the out of make_search_window_df: past rows = actual, future rows = predicted; columns are Demand, PV, Buy_Price, Sell_Price."""
    assert list(out.columns) == ["Demand", "PV", "Buy_Price", "Sell_Price"], (
        f"out should have the columns Demand, PV, Buy_Price, Sell_Price but got {list(out.columns)}"
    )
    past_mask = ~is_future
    if past_mask.any():
        np.testing.assert_array_almost_equal(
            out.loc[past_mask, "Demand"].values, w.loc[past_mask, "Demand"].values,
            err_msg="past part: out['Demand'] should equal w['Demand'] (actual)"
        )
        np.testing.assert_array_almost_equal(
            out.loc[past_mask, "PV"].values, w.loc[past_mask, "PV"].values,
            err_msg="past part: out['PV'] should equal w['PV'] (actual)"
        )
    if is_future.any():
        np.testing.assert_array_almost_equal(
            out.loc[is_future, "Demand"].values, w.loc[is_future, "Demand_Predicted"].values,
            err_msg="future part: out['Demand'] should equal w['Demand_Predicted']"
        )
        np.testing.assert_array_almost_equal(
            out.loc[is_future, "PV"].values, w.loc[is_future, "PV_Predicted"].values,
            err_msg="future part: out['PV'] should equal w['PV_Predicted']"
        )

def make_future_day_dp_df(df, day_start):
    day_end = day_start + pd.Timedelta(days=1)
    d = df.loc[day_start: day_end - pd.Timedelta(hours=1)].copy()
    if "Buy_Price" in d.columns and "Sell_Price" in d.columns:
        out = d[["Demand_Predicted", "PV_Predicted", "Buy_Price", "Sell_Price"]].rename(
            columns={"Demand_Predicted": "Demand", "PV_Predicted": "PV"}
        )
    else:
        out = d[["Demand_Predicted", "PV_Predicted", "Price"]].rename(
            columns={"Demand_Predicted": "Demand", "PV_Predicted": "PV"}
        )
        out["Buy_Price"] = out["Price"]
        out["Sell_Price"] = out["Price"]
        out = out[["Demand", "PV", "Buy_Price", "Sell_Price"]]
    return out

def simulate_one_day_with_real_system(system, df_day_real, p_batt_request_kw, dt_s=3600.0, efc_eol=None):
    dt_h = dt_s / 3600.0
    out = df_day_real.copy()
    n = len(out)

    p_app = np.zeros(n)
    soc = np.zeros(n)
    p_grid = np.zeros(n)
    cost = np.zeros(n)
    env_power_limit = np.zeros(n)           # envelope limit in the same direction as the request (kept for compatibility)
    env_power_limit_charge = np.zeros(n)    # charge-direction envelope limit at the current SOC (kW)
    env_power_limit_discharge = np.zeros(n) # discharge-direction envelope limit at the current SOC (kW, positive)
    soc_power_limit = np.zeros(n)
    efc = np.zeros(n)

    for i in range(n):
        d = float(out["Demand"].iloc[i])
        pv = float(out["PV"].iloc[i])
        buy_price = float(out["Buy_Price"].iloc[i])
        sell_price = float(out["Sell_Price"].iloc[i])

        # envelope limits in both directions at the SOC at the start of this step (for diagnostics)
        env_power_limit_charge[i] = float(system.get_step_power_limit_kw("charge"))
        env_power_limit_discharge[i] = float(system.get_step_power_limit_kw("discharge"))


        # Battery retirement at EOL
        if (
            efc_eol is not None
            and float(system.pack.cell.efc_cycle) >= efc_eol
        ):
            p_request = 0.0
        else:
            p_request = float(p_batt_request_kw[i])

        step_out = system.step(
            p_request,
            dt_s=dt_s
        )


        # step_out = system.step(float(p_batt_request_kw[i]), dt_s=dt_s)
        p_app[i] = float(step_out["p_applied_sys_kw"])
        soc[i] = float(step_out["soc_after"])
        env_power_limit[i] = float(step_out["p_envelope_limit_sys_kw"])  # same direction as the request
        soc_power_limit[i] = float(step_out["p_soc_limit_sys_kw"])

        # Grid power (kW): positive = drawn from the grid, negative = exported to it; cost = price x power x duration (price * kW * h = money)
        pg = d - pv + p_app[i]
        p_grid[i] = pg
        if pg >= 0.0:
            cost[i] = buy_price * pg * dt_h
        else:
            cost[i] = -sell_price * (-pg) * dt_h

        # Record the cumulative equivalent full cycles (cell level) after each time step
        efc[i] = float(system.pack.cell.efc_cycle)

    out["p_batt_request_kw"] = p_batt_request_kw
    out["p_batt_applied_kw"] = p_app
    out["env_power_limit_kw"] = env_power_limit
    out["env_power_limit_charge_kw"] = env_power_limit_charge
    out["env_power_limit_discharge_kw"] = env_power_limit_discharge
    out["soc_power_limit_kw"] = soc_power_limit
    out["soc"] = soc
    out["p_grid_kw"] = p_grid
    out["grid_cost"] = cost
    out["grid_cost_cum"] = np.cumsum(cost)
    out["soh"] = float(system.pack.cell.soh)
    # Record the cumulative EFC hour by hour instead of one constant per day
    out["efc_cycle"] = efc
    return out

def run_rolling_5y(
    df_raw,  # must contain the columns: datetime_utc, Demand, PV, Demand_Predicted, PV_Predicted, Price
    cache_dir,
    Ns, Np, N_series, N_parallel,
    start="2020-12-27",
    end="2025-12-26",
    calib_every_days = 7,
    past_weeks=4,
    dt_s=3600.0,
    soc_grid_size=101,
    action_grid_size=81,
    EFC_EOL = 300.0,
    safety_margin = 0.05,
    lam_expand_day = 1.5,
    lam_expand_calib = 2.0,
    max_iter_day = 8,
    max_iter_calib = 10,
    allow_export=True,
    terminal_equal_init=True,
    n_jobs=-1,
    debug_no_future_leak=False,  # if True: on the first day assert that the DP input comes only from the predictions
    check_search_window=False,   # if True: self-check the out of make_search_window_df during calibration (past = actual, future = predicted)
    use_calibrated_lambda_only=False,  # if True: skip the daily bisection on lambda; lambda is updated only on calibration days and reused on the other days
    return_calibration_log=False,      # if True: also return (res, calib_log_df)
    control_mode = "da_mpc",
):
    """
    Rolling simulation: each day the DP uses Demand_Predicted/PV_Predicted to obtain p_plan, then the actual Demand/PV are stepped to compute the cost.
    The optimisation stage never uses the actual Demand/PV of the day, so there is no look-ahead leakage.

    If the "zero prediction" and "perfect prediction" runs perform identically, the likely causes and the corresponding checks are:
    1) The calibrated lambda is dominated by historical actual data: the weekly calibration uses make_search_window_df = past weeks (actual) + the day (predicted).
       With zero prediction the day itself is 0, but most of the window is actual load, so the calibrated lambda stays close to the perfect-prediction one;
       for a large lambda both runs tend to use the battery little -> both p_plan are ~0 -> identical simulated cost.
       Check: switch calibration off with calib_every_days=None and see whether the two runs separate.
    2) An over-large lambda makes both policies "hardly use the battery": are both p_batt_applied_kw close to 0?
       Check: compare lambda_star, p_batt_applied_kw and efc_used of the two runs; try increasing EFC_EOL or reducing safety_margin.
    3) An action/grid that is too coarse quantises both policies to the same thing: check whether the single-day out_dp['P_applied_opt_kW'] clearly differs for the two inputs.
    """

    if control_mode not in ["da_mpc", "conventional_mpc"]:
        raise ValueError(
            "control_mode must be 'da_mpc' or 'conventional_mpc'"
        )
    
    df = df_raw.copy()
    df["datetime_utc"] = pd.to_datetime(df["datetime_utc"])
    df = df.set_index("datetime_utc").sort_index()

    system = build_system(cache_dir, Ns=Ns, Np=Np, N_series=N_series, N_parallel=N_parallel)

    # Fixed SOH + precomputed tables (done once, which greatly speeds up the rolling loop)
    # Use an SOC-dependent action space: at soc_max only discharge/zero and at soc_min only charge/zero, so a boundary state never picks the wrong direction
    cell = system.pack.cell
    soh_fixed = float(get_fixed_soh(cell))
    soc_grid = np.linspace(float(cell.soc_min), float(cell.soc_max), soc_grid_size).astype(np.float32)
    actions = build_soc_dependent_actions(system, soc_grid, action_grid_size=action_grid_size, strict_boundary=True)

    next_idx, p_applied, delta_efc = precompute_tables_parallel_cell_efc(
        system, soc_grid, actions, soh_fixed, dt_s=dt_s, n_jobs=n_jobs, backend="loky"
    )

    # Daily rolling loop
    days = pd.date_range(start=pd.to_datetime(start), end=pd.to_datetime(end), freq="D")
    all_days_out = []
    calib_log_rows = []

    lam_prev = None   # stores the previous day's lambda*

    for day_idx, day_start in enumerate(days):
        # Set target EFC.
        # === Read the actual cumulative EFC ===
        EFC_used_total = float(system.pack.cell.efc_cycle)
        EFC_remaining = max(EFC_EOL - EFC_used_total, 0.0)

        # === Remaining days ===
        days_remaining = len(days) - day_idx

        # === Hard budget for today ===
        if days_remaining > 0:
            EFC_budget_day = (EFC_remaining / days_remaining) * (1.0 - safety_margin)
        else:
            EFC_budget_day = 0.0

        # -------------------------------------------------------------------------
        # Data used when computing the "next day action" (without calibration):
        # (1) df_day_dp: the 24h Demand_Predicted, PV_Predicted and Price of the day (predictions only, no actual load of the day)
        # (2) system.soc: SOC at the start of the day, from yesterday's system.step (depends on yesterday's actual Demand/PV and p_plan)
        # (3) system.pack.cell.efc_cycle: current cumulative EFC from the historical steps (depends on the historical actual Demand/PV and p_plan)
        # (4) EFC_budget_day = (EFC_remaining / days_remaining) * (1 - safety_margin), used as target_efc for the bisection
        # (5) lam_prev: the lam_star obtained yesterday (by bisecting yesterday's df_day_dp)
        # Hence lambda is fully determined by "meeting the EFC budget": if both runs used a similar historical EFC the lambda is the same, and for a large lambda the optimal policy uses the battery little, largely independent of net_load -> identical runs.
        # -------------------------------------------------------------------------
        # 1) Daily DP input: Demand_Predicted / PV_Predicted only, no look-ahead leakage
        df_day_dp = make_future_day_dp_df(df, day_start)

        # # For Test ONLY:
        # if day_start == pd.Timestamp('2021-12-27'):
        #     print(df_day_dp)
        #     # ================================================

        if debug_no_future_leak and day_idx == 0:
            day_slice = df.loc[day_start: day_start + pd.Timedelta(days=1) - pd.Timedelta(hours=1)]
            np.testing.assert_array_almost_equal(
                df_day_dp["Demand"].values, day_slice["Demand_Predicted"].values,
                err_msg="DP input Demand must come from Demand_Predicted (no leakage)."
            )
            np.testing.assert_array_almost_equal(
                df_day_dp["PV"].values, day_slice["PV_Predicted"].values,
                err_msg="DP input PV must come from PV_Predicted (no leakage)."
            )


        # ============================================================
        # Controller selection
        # ============================================================

        best_day = None
        do_calib = False

        if control_mode == "conventional_mpc":

            # --------------------------------------------------------
            # Conventional MPC:
            # No degradation penalty
            # No EFC-budget allocation
            # No lambda calibration
            # --------------------------------------------------------
            lam_star = 0.0
            lam_calib = 0.0
        
        else:
            # Control_mode = "da_mpc"
            # === A) Solve the daily lambda (optional) ===
            # Default: every day bisect for the lambda matching the daily budget, which a calibration day may then overwrite with the calibrated lambda
            # With use_calibrated_lambda_only=True: no daily bisection; lam_prev is updated only on calibration days and used directly for the next day's policy
            best_day = None
            if (not use_calibrated_lambda_only) or (lam_prev is None):
                if day_idx == 0 or lam_prev is None:
                    best_day = bisect_lambda_for_efc_budget_vectorized(
                        df_day_dp, system, soc_grid, actions,
                        next_idx, p_applied, delta_efc,
                        target_efc=float(EFC_budget_day),
                        dt_s=dt_s,
                        terminal_equal_init=terminal_equal_init,
                        allow_export=allow_export,
                        max_iter=20,
                        tol=1e-4
                    )
                else:
                    best_day = bisect_lambda_warm_start(
                        df_day_dp, system, soc_grid, actions,
                        next_idx, p_applied, delta_efc,
                        target_efc=float(EFC_budget_day),
                        lam_init=float(lam_prev),
                        lam_expand=lam_expand_day,
                        dt_s=dt_s,
                        terminal_equal_init=terminal_equal_init,
                        allow_export=allow_export,
                        max_iter=max_iter_day,
                        tol=1e-4
                    )

                lam_star = float(best_day["lam"])
                lam_calib = lam_star  # on non-calibration days keep the daily lambda
            else:
                # A "last calibrated lambda" already exists: placeholder here, updated below when do_calib is True
                lam_star = float(lam_prev)
                lam_calib = float(lam_prev)

            # ====== B) weekly calibration: calibrate lambda on the past weeks + tomorrow (long window) ======
            # Only lam_prev is calibrated so a single day of prediction noise cannot shift lambda
            do_calib = (calib_every_days is not None) and (calib_every_days > 0) and (day_idx % calib_every_days == 0)

            if do_calib:
                df_win_long = make_search_window_df(df, day_start, past_weeks=past_weeks, check_output=check_search_window)
                window_hours = len(df_win_long) * (dt_s / 3600.0)

                # Key point: the EFC target of the long window is rescaled as "daily budget * window length / 24"
                target_efc_long = float(EFC_budget_day) * (window_hours / 24.0)

                best_calib = bisect_lambda_warm_start(
                    df_win_long, system, soc_grid, actions,
                    next_idx, p_applied, delta_efc,
                    target_efc=float(target_efc_long),
                    lam_init=float(lam_star),          # today's lambda as the initial value for the calibration
                    lam_expand=lam_expand_calib,
                    dt_s=dt_s,
                    terminal_equal_init=terminal_equal_init,
                    allow_export=allow_export,
                    max_iter=max_iter_calib,
                    tol=1e-3
                )
                lam_star = float(best_calib["lam"])   # overwrite with the calibrated lambda
                lam_calib = lam_star

            lam_prev = lam_star


        # 2) Fix lambda* and solve the policy for the coming day only (predicted demand/pv)
        # df_day_dp = make_future_day_dp_df(df, day_start)
        efc_day, cost_day, out_dp = solve_for_lambda_numba(
            df_day_dp, system, soc_grid, actions, next_idx, p_applied, delta_efc,
            dt_s=dt_s, terminal_equal_init=terminal_equal_init, allow_export=allow_export, lam=lam_star
        )
        p_plan = out_dp["P_applied_opt_kW"].to_numpy(dtype=float)

        # 3) Step the real battery model through tomorrow (actual demand/pv)
        price_cols = ["Buy_Price", "Sell_Price"] if "Buy_Price" in df.columns and "Sell_Price" in df.columns else ["Price"]
        df_day_real = df.loc[day_start: day_start + pd.Timedelta(days=1) - pd.Timedelta(hours=1)][
            ["Demand", "PV"] + price_cols + ["Demand_Predicted", "PV_Predicted"]
        ].copy()
        if "Price" in df_day_real.columns and "Buy_Price" not in df_day_real.columns:
            df_day_real["Buy_Price"] = df_day_real["Price"]
            df_day_real["Sell_Price"] = df_day_real["Price"]
        out_sim = simulate_one_day_with_real_system(system, df_day_real, p_plan, dt_s=dt_s, efc_eol=EFC_EOL)
        efc_used_real_day = float(system.pack.cell.efc_cycle) - float(EFC_used_total)

        out_sim["lambda_star"] = lam_star
        out_sim["lambda_calib"] = float(lam_calib)
        out_sim["target_efc_window"] = float(EFC_budget_day)
        out_sim["efc_used"] = EFC_used_total
        # EFC of the DP "daily budget bisection" stage (NaN when the daily bisection is disabled)
        out_sim["efc_used_window_dp"] = float(best_day["efc"]) if best_day is not None else float("nan")
        all_days_out.append(out_sim)

        if do_calib:
            calib_log_rows.append({
                "day_start": pd.to_datetime(day_start),
                "past_weeks": float(past_weeks),
                "window_hours": float(window_hours),
                "target_efc_day": float(EFC_budget_day),
                "target_efc_long": float(target_efc_long),
                "lambda_before_calib": float(best_day["lam"]) if best_day is not None else float("nan"),
                "lambda_after_calib": float(lam_calib),
                "dp_efc_long": float(best_calib.get("efc", float("nan"))),
                "efc_used_real_day": float(efc_used_real_day),
            })

    res = pd.concat(all_days_out, axis=0)
    res = res.reset_index().rename(columns={"index": "datetime_utc"})

    # Conventional MPC does not perform lambda calibration,
    # so calib_log_rows can be empty.
    if len(calib_log_rows) > 0:
        calib_log_df = (
            pd.DataFrame(calib_log_rows)
            .sort_values("day_start")
            .reset_index(drop=True)
        )
    else:
        calib_log_df = pd.DataFrame(columns=[
            "day_start",
            "past_weeks",
            "window_hours",
            "target_efc_day",
            "target_efc_long",
            "lambda_before_calib",
            "lambda_after_calib",
            "dp_efc_long",
            "efc_used_real_day",
        ])

    # calib_log_df = pd.DataFrame(calib_log_rows).sort_values("day_start").reset_index(drop=True)
    if return_calibration_log:
        return res, calib_log_df
    return res
