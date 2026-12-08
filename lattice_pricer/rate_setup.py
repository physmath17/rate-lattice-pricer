"""Rate-lattice set-up shared by the dashboards (``app.py`` and ``credit_app.py``).

``render_rate_setup()`` draws the sidebar block "1 · Lattice set-up" and the main-area section
"2 · Term structure" (curve editor, calibrated short-rate lattice, implied term structure) and
returns the objects every instrument pricer needs.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import streamlit as st

from . import core as lp
from .ui import num, preset_curve, show_lattice


@dataclass(frozen=True)
class RateSetup:
    dt: float
    N: int
    q: float
    r: np.ndarray  # short-rate lattice, shape (N+1, N+1), NaN outside the lattice
    P_model: np.ndarray  # zero-coupon prices P(0, t_k), k = 0..N


def render_rate_setup() -> RateSetup:
    with st.sidebar:
        st.header("1 · Lattice set-up")
        dt = st.number_input("Period length Δt (years)", 0.05, 1.0, 0.5, 0.05, format="%.2f")
        N = int(st.number_input("Number of periods N", 3, 30, 10, 1))
        q = st.number_input("Risk-neutral up-probability q", 0.05, 0.95, 0.5, 0.05, format="%.2f")
        MODES = [
            "Zero curve (calibrate a BDT lattice)",
            "Today's rate + up/down factors",
            "Short-rate lattice (manual)",
        ]
        mode = st.radio("How do you want to specify the term structure?", MODES)
        VOL_MODES = [
            "Constant σ (b = 2σ√Δt)",
            "Short-rate volatility term structure σ_i",
            "Yield-volatility curve (fit a_i and b_i)",
        ]
        vol_mode = VOL_MODES[0]
        if mode == MODES[0]:
            vol_mode = st.radio("Volatility specification", VOL_MODES, key="sb_vol_mode")
        sigma, r0, u, d = 0.15, 3.0, 1.10, 0.92
        if mode == MODES[1]:
            r0 = num(st, "Today's short rate r₀ (% p.a.)", 0.01, 50.0, 3.0, 0.1, format="%.3f", key="sb_r0")
            u = num(st, "Up factor u (rate multiplier)", 0.50, 3.00, 1.10, 0.01, format="%.3f", key="sb_u")
            d = num(st, "Down factor d (rate multiplier)", 0.10, 3.00, 0.92, 0.01, format="%.3f", key="sb_d")
            if u <= d:
                st.error("Need u > d.")
                st.stop()
        else:
            sigma = num(
                st,
                "Short-rate volatility σ (BDT)" if (mode == MODES[0] and vol_mode == VOL_MODES[0])
                else "Starting volatility σ (seeds the table below)" if mode == MODES[0]
                else "σ used to seed the editable lattice",
                0.0, 1.0, 0.15, 0.01, format="%.2f", key="sb_sigma",
            )
        st.caption(f"Horizon: {N * dt:.2f} years · {N} periods")

    # --------------------------------------------------------------------------- #
    # 2 · Term structure
    # --------------------------------------------------------------------------- #
    st.header("2 · Term structure")
    left, right = st.columns([1, 3])
    with left:
        if mode == MODES[1]:
            kind, level = "generated", r0
            st.caption(
                "The lattice is generated from today's rate and the up/down factors. "
                "The term structure it implies is an output of the model, not an input."
            )
        else:
            kind = st.selectbox("Starting curve shape", ["Upward sloping", "Flat", "Inverted"], key="ts_kind")
            level = num(st, "Short-end level (%)", 0.1, 15.0, 3.0, 0.1, format="%.2f", key="ts_level")
    base_key = f"{kind}_{level}_{N}_{dt}_{sigma}_{q}_{u}_{d}_{vol_mode}"
    seed_spot = preset_curve(kind, level, N, dt)

    if mode == MODES[1]:
        with right:
            st.latex(r"r_{i,j}=r_0\,u^{\,j}\,d^{\,i-j},\qquad j=\text{number of up-moves}")
            st.caption(
                "This lattice is not fitted to a market curve. Open the expander below to see the "
                "zero curve it implies for the chosen r₀, u, d and q."
            )
        P_input = None
        vols_in = None
        try:
            r = lp.build_multiplicative_lattice(r0 / 100.0, u, d, N)
            lp.validate_rates(r, dt)
        except ValueError as exc:
            st.error(str(exc))
            st.stop()
    elif mode == MODES[0]:
        curve_df = pd.DataFrame(
            {
                "Period i": np.arange(1, N + 1),
                "Maturity (yrs)": dt * np.arange(1, N + 1),
                "Spot rate (%)": seed_spot,
            }
        )
        VOLCOL = "Short-rate vol σ_i (% p.a.)" if vol_mode == VOL_MODES[1] else "Yield vol (% p.a.)"
        if vol_mode != VOL_MODES[0]:
            curve_df[VOLCOL] = np.where(np.arange(N) == 0, np.nan, sigma * 100.0)
        with left:
            st.caption(
                "Edit the spot rates (periodic compounding every Δt). "
                "The lattice below is calibrated to reprice this curve exactly."
            )
            if vol_mode == VOL_MODES[1]:
                st.caption(
                    "Each row's σ_i is the short-rate volatility of the step starting one period earlier "
                    "(b_i = 2σ_i√Δt); a_i is fitted to the curve. The first row is not used (a single node)."
                )
            elif vol_mode == VOL_MODES[2]:
                st.caption(
                    "Yield vol of maturity m = ln(y_u/y_d)/(2√Δt), where y_u, y_d are the (m−1)-period yields at "
                    "time 1. Both a_i and b_i are fitted, so the lattice matches the curve and these vols. "
                    "The first row is not used."
                )
        with right:
            edited = st.data_editor(
                curve_df,
                key=f"curve_{base_key}",
                hide_index=True,
                width="stretch",
                disabled=["Period i", "Maturity (yrs)"],
                column_config={
                    "Maturity (yrs)": st.column_config.NumberColumn(format="%.2f"),
                    "Spot rate (%)": st.column_config.NumberColumn(format="%.4f", step=0.01),
                    **({VOLCOL: st.column_config.NumberColumn(format="%.4f", step=0.1, min_value=0.0)} if vol_mode != VOL_MODES[0] else {}),
                },
            )
        spot = edited["Spot rate (%)"].to_numpy(dtype=float) / 100.0
        if np.isnan(spot).any():
            st.error("Every maturity needs a spot rate.")
            st.stop()
        if np.any(1.0 + spot * dt <= 0):
            st.error("Spot rates must satisfy 1 + s·Δt > 0.")
            st.stop()
        P_input = lp.discount_factors_from_spot(spot, dt)
        vols_in = None
        if vol_mode != VOL_MODES[0]:
            vols_in = edited[VOLCOL].to_numpy(dtype=float)[1:] / 100.0  # rows for periods 2..N
            if np.isnan(vols_in).any():
                st.error("Every row except the first needs a volatility.")
                st.stop()
        try:
            if vol_mode == VOL_MODES[0]:
                r = lp.calibrate_bdt(P_input, dt, sigma, q)
            elif vol_mode == VOL_MODES[1]:
                r = lp.calibrate_bdt(P_input, dt, np.concatenate([[vols_in[0]], vols_in]), q)
            else:
                r = lp.calibrate_bdt_yield_vol(P_input, vols_in, dt, q)
        except ValueError as exc:
            st.error(str(exc))
            st.stop()
    else:
        P_input = None
        try:
            seed = lp.calibrate_bdt(lp.discount_factors_from_spot(seed_spot / 100.0, dt), dt, sigma, q)
        except ValueError:
            seed = np.full((N + 1, N + 1), level / 100.0)
        grid = np.full((N, N), np.nan)
        for i in range(N):
            grid[: i + 1, i] = seed[i, : i + 1] * 100.0
        manual_df = pd.DataFrame(
            grid, index=[f"j={j}" for j in range(N)], columns=[f"i={i}" for i in range(N)]
        )
        with left:
            st.caption(
                "Type the short rate r(i, j) in % for each node (column i = time step, row j = number "
                "of up-moves). Only cells with j ≤ i are used; the rest are ignored."
            )
        with right:
            edited = st.data_editor(
                manual_df,
                key=f"manual_{base_key}",
                width="stretch",
                column_config={c: st.column_config.NumberColumn(format="%.4f", step=0.01) for c in manual_df.columns},
            )
        M = edited.to_numpy(dtype=float)
        r = lp.empty_lattice(N)
        for i in range(N):
            r[i, : i + 1] = M[: i + 1, i] / 100.0
        try:
            lp.validate_rates(r, dt)
        except ValueError as exc:
            st.error(str(exc))
            st.stop()

    P_model = lp.zero_prices(r, dt, q)
    if mode != MODES[0]:
        vols_in = None

    with st.expander("Short-rate lattice r(i, j) in %", expanded=mode != MODES[2]):
        show_lattice(r, N - 1, dt, key="rates", decimals=3, scale=100.0, label="short_rate_lattice", value_label="Short rate r (%)")

    with st.expander("Term structure implied by the lattice", expanded=mode == MODES[1]):
        implied = lp.implied_spot_rates(P_model, dt) * 100.0
        table = pd.DataFrame(
            {
                "Maturity (yrs)": dt * np.arange(1, N + 1),
                "Discount factor P(0,t)": P_model[1:],
                "Implied spot rate (%)": implied,
            }
        )
        if P_input is not None:
            table["Input spot rate (%)"] = spot * 100.0
            table["Repricing error"] = P_model[1:] - P_input[1:]
        with np.errstate(all="ignore"):
            model_yvol = np.concatenate([[np.nan], lp.yield_volatilities(r, dt, q) * 100.0])
            model_rvol = np.concatenate([[np.nan, np.nan], lp.short_rate_vols(r, dt) * 100.0])[:N]
        table["Short-rate vol σ_i (%), step m−1"] = model_rvol
        table["Model yield vol (%)"] = model_yvol
        if vols_in is not None and vol_mode == VOL_MODES[2]:
            table["Input yield vol (%)"] = np.concatenate([[np.nan], vols_in * 100.0])
            table["Yield-vol error"] = (model_yvol - table["Input yield vol (%)"].to_numpy()) / 100.0
        st.dataframe(table, hide_index=True, width="stretch")

    return RateSetup(dt=dt, N=N, q=q, r=r, P_model=P_model)
