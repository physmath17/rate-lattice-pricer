"""Credit-risk lattice pricer: hazard-rate calibration, defaultable bonds and CDS.  Run with:  streamlit run credit_app.py

The default-free instruments (options, forwards, futures, caps, swaps, swaptions) are in ``app.py``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from lattice_pricer import credit
from lattice_pricer.rate_setup import render_rate_setup
from lattice_pricer.ui import chk, clamp, default_once, fmt, num, persist_state, show_lattice

st.set_page_config(page_title="Credit-Risk Lattice Pricer", page_icon="🏦", layout="wide")

PERSISTED_PREFIXES = ("dzc_", "dcb_", "cds_", "cal_", "layout_", "sb_", "ts_")
persist_state(PERSISTED_PREFIXES)  # keep each input alive while its widget is not drawn

st.title("🏦 Credit-Risk Lattice Pricer")
st.caption(
    "Short-rate lattice with a hazard-rate layer: calibrate a hazard curve to defaultable bond prices (or specify one by hand), "
    "then price defaultable bonds and credit default swaps with it. Default-free instruments are in the companion app: "
    "`streamlit run app.py`."
)

setup = render_rate_setup()
dt, N, q, r, P_model = setup.dt, setup.N, setup.q, setup.r, setup.P_model

# --------------------------------------------------------------------------- #
# Sidebar: credit curve
# --------------------------------------------------------------------------- #
HZ_SOURCES = ["Manual hazard model", "Calibrated to market bonds"]
HZ_MODES = [
    "Constant per-period hazard",
    "Term structure h_i (state-independent)",
    "State-dependent lattice (manual)",
]
hz_mode, hz_level, hz_y = HZ_MODES[0], 1.0, 1.0
with st.sidebar:
    st.divider()
    st.header("Credit curve")
    hz_source = st.radio("Hazard source", HZ_SOURCES, key="sb_hz_source")
    calibrated = hz_source == HZ_SOURCES[1]
    rec_pct = num(st, "Recovery for pricing (% of face / notional)", 0.0, 100.0, 20.0, 5.0, format="%.2f", key="sb_recovery")
    if not calibrated:
        hz_mode = st.radio("Hazard model", HZ_MODES, key="sb_hz_mode")
        hz_level = num(
            st,
            "Conditional default probability per period (%)" if hz_mode == HZ_MODES[0]
            else "x in h(i, j) = x·y^(j−i/2) (% per period)" if hz_mode == HZ_MODES[2]
            else "Starting conditional default probability per period (%)",
            0.0, 100.0, 1.0, 0.05, format="%.6f", key="sb_hz_level",
        )
        if hz_mode == HZ_MODES[2]:
            hz_y = num(st, "y in h(i, j) = x·y^(j−i/2)", 0.01, 10.0, 1.10, 0.01, format="%.4f", key="sb_hz_y")
            st.caption("y > 1: hazard rises with the short-rate state (more up-moves j); y = 1: constant; y < 1: falls.")
    else:
        st.caption("The bond table and calibration settings are in section 3. The calibrated curve feeds the instruments below.")
    st.caption("Hazards are conditional probabilities per period, not annual intensities.")

# --------------------------------------------------------------------------- #
# 3 · Credit curve
# --------------------------------------------------------------------------- #
st.divider()
st.header("3 · Credit curve (hazard rates)")

if not calibrated:
    hl, hr = st.columns([1, 3])
    hz_base = f"{hz_mode}_{hz_level}_{hz_y}_{N}"
    with hl:
        st.caption("Hazard model, level and recovery are set in the sidebar; per-period or per-node values can be edited here.")
    with hr:
        if hz_mode == HZ_MODES[0]:
            h_spec = hz_level / 100.0
            st.latex(
                r"\mathbb{Q}\big((i{+}1,s,1)\mid(i,j,0)\big)=q_{u/d}\,h_{i,j},\qquad "
                r"\mathbb{Q}\big((i{+}1,s,0)\mid(i,j,0)\big)=q_{u/d}\,(1-h_{i,j})"
            )
            st.caption("Default is absorbing, and the default draw is independent of the up/down move given the node.")
        elif hz_mode == HZ_MODES[1]:
            haz_df = pd.DataFrame(
                {
                    "Period i": np.arange(N),
                    "Time t_i (yrs)": dt * np.arange(N),
                    "Hazard h_i (%)": hz_level * (1.0 + 0.1 * np.arange(N)),
                }
            )
            edited_h = st.data_editor(
                haz_df, key=f"hed_{hz_base}", hide_index=True, width="stretch",
                disabled=["Period i", "Time t_i (yrs)"],
                column_config={
                    "Time t_i (yrs)": st.column_config.NumberColumn(format="%.2f"),
                    "Hazard h_i (%)": st.column_config.NumberColumn(min_value=0.0, max_value=100.0, format="%.9f", step=0.000000001),
                },
            )
            h_spec = edited_h["Hazard h_i (%)"].to_numpy(dtype=float) / 100.0
            st.caption("h_i applies to default in [t_i, t_i+1). A hazard that depends only on i keeps default independent of the rates.")
        else:
            seed_h = np.full((N + 1, N + 1), np.nan)
            for i in range(N):
                seed_h[i, : i + 1] = np.minimum(hz_level * hz_y ** (np.arange(i + 1) - i / 2.0), 100.0)
            grid_h = np.full((N, N), np.nan)
            for i in range(N):
                grid_h[: i + 1, i] = seed_h[i, : i + 1]
            man_h = pd.DataFrame(grid_h, index=[f"j={j}" for j in range(N)], columns=[f"i={i}" for i in range(N)])
            edited_h = st.data_editor(
                man_h, key=f"hman_{hz_base}", width="stretch",
                column_config={c: st.column_config.NumberColumn(format="%.4f", step=0.05) for c in man_h.columns},
            )
            Hm = edited_h.to_numpy(dtype=float)
            h_spec = np.full((N + 1, N + 1), np.nan)
            for i in range(N):
                h_spec[i, : i + 1] = Hm[: i + 1, i] / 100.0
            st.caption(
                "h(i, j) in % per node (column i, row j = number of up-moves), pre-filled with x·y^(j−i/2) from the "
                "sidebar; overwrite any cell to override it (changing x or y refills the table). "
                "State-dependent hazards make default depend on the rate path."
            )
    try:
        h = credit.build_hazard_lattice(h_spec, N)
        credit.validate_hazards(h)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

else:
    st.subheader("Market bonds")
    mats = sorted({max(1, int(round(x))) for x in np.linspace(N / 5, N, 5)})
    coupons = [4.0, 5.0, 6.0, 5.0, 4.0][: len(mats)]
    ref_h = credit.extend_hazards(0.015 * (1.0 + 0.1 * np.arange(max(mats))), N)
    ref_surv = np.concatenate([[1.0], np.cumprod(1.0 - ref_h)])
    prices = [
        round(credit.bond_price_from_curve(P_model, ref_surv, credit.DefaultableBond(100.0, c / 100.0, m, 0.4), dt), 4)
        for c, m in zip(coupons, mats)
    ]
    seed_df = pd.DataFrame(
        {
            "Bond": [f"Bond {k + 1}" for k in range(len(mats))],
            "Face": 100.0,
            "Annual coupon (%)": coupons,
            "Maturity (periods)": mats,
            "Recovery (%)": 40.0,
            "Market price": prices,
        }
    )
    edited_b = st.data_editor(
        seed_df,
        key=f"bed_synthetic_{N}_{dt}",
        num_rows="dynamic",
        hide_index=True,
        width="stretch",
        column_config={
            "Face": st.column_config.NumberColumn(min_value=0.0, format="%.2f"),
            "Annual coupon (%)": st.column_config.NumberColumn(min_value=0.0, format="%.4f", step=0.25),
            "Maturity (periods)": st.column_config.NumberColumn(min_value=1, max_value=N, step=1, format="%d"),
            "Recovery (%)": st.column_config.NumberColumn(min_value=0.0, max_value=100.0, format="%.2f", step=5.0),
            "Market price": st.column_config.NumberColumn(min_value=0.0, format="%.6f"),
        },
    )
    st.caption(
        "Each bond pays face × annual coupon × Δt every period, face at maturity, and recovery × face on the default date. "
        "All bonds are assumed to default at the same credit event. Market prices are inputs: the seed values are synthetic."
    )
    complete = edited_b.dropna(subset=["Face", "Annual coupon (%)", "Maturity (periods)", "Recovery (%)", "Market price"])
    bonds = [
        credit.MarketBond(float(rw["Face"]), float(rw["Annual coupon (%)"]) / 100.0, int(round(rw["Maturity (periods)"])),
                          float(rw["Recovery (%)"]) / 100.0, float(rw["Market price"]))
        for _, rw in complete.iterrows()
    ]
    if not bonds:
        st.info("Add at least one bond (all columns filled) to calibrate.")
        st.stop()

    st.subheader("Calibration settings")
    o1, o2, o3, o4 = st.columns(4)
    grid_choice = o1.radio(
        "Hazard grid", ["One hazard per period", "Flat between bond maturities"], key="cal_grid",
        help="With one hazard per period there are more unknowns than bonds, so exact fits are not unique. "
             "Flat between bond maturities has one unknown per distinct maturity (the classical bootstrap).",
    )
    monotone = chk(o2, "Non-decreasing hazards (h_0 ≤ h_1 ≤ …)", False, key="cal_mono")
    default_once("cal_lambda", 0.0)
    smooth = num(o3, "Smoothness penalty λ", 0.0, 1e6, step=0.001, format="%.4f", key="cal_lambda",
                 help="Adds λ·Σ(Δ(100h))² to the objective. 0 = pure least squares.")
    order_choice = o4.radio(
        "Penalty acts on", ["First differences (favours flat)", "Second differences (favours straight lines)"],
        key="cal_order", disabled=smooth == 0.0,
    )
    try:
        fit = credit.calibrate_hazards(
            P_model, bonds, dt,
            grid="bonds" if grid_choice.startswith("Flat") else "period",
            monotone=monotone,
            smooth=smooth,
            smooth_order=1 if order_choice.startswith("First") else 2,
        )
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    n_h = len(fit.hazards)
    h_vec = credit.extend_hazards(fit.hazards, N)
    h = credit.build_hazard_lattice(h_vec, N)

    st.subheader("Calibration result")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Sum Error (Σ price error²)", f"{fit.sum_error:.3e}")
    m2.metric("RMSE (price units)", f"{fit.rmse:.3e}")
    m3.metric("Max |price error|", f"{fit.max_abs_error:.3e}")
    m4.metric("Free directions", f"{fit.free_directions} of {fit.n_params}")
    if not fit.success:
        st.warning(f"The optimiser reported: {fit.message}")
    if fit.free_directions > 0 and smooth == 0.0:
        st.warning(
            f"The {fit.n_bonds} bond prices determine only {fit.rank} of the {fit.n_params} unknowns, so the exact fit is not unique "
            "(the displayed curve is the one nearest to a flat start). Use the bond grid, a smoothness penalty, or both to pick one curve."
        )
    elif smooth > 0.0:
        st.caption(
            f"Smoothness penalty value: {fit.penalty:.4g}. The penalty selects the smoothest curve among (near-)exact fits; "
            "a large λ trades pricing accuracy for smoothness (see the Sum Error)."
        )
    if monotone:
        free_fit = credit.calibrate_hazards(
            P_model, bonds, dt, grid="bonds" if grid_choice.startswith("Flat") else "period", monotone=False,
            smooth=smooth, smooth_order=1 if order_choice.startswith("First") else 2,
        )
        st.caption(f"Without the monotonicity constraint the Sum Error would be {free_fit.sum_error:.3e} (constrained: {fit.sum_error:.3e}).")
    if n_h < N:
        st.caption(f"Hazards after the longest bond maturity (period {n_h}) are held flat at the last calibrated value.")

    # market versus model prices, from the lattice pricer itself
    cmp_rows = []
    for k, b in enumerate(bonds):
        lat_price = credit.price_defaultable_bond(r, h, dt, q, b.as_bond()).price
        cmp_rows.append(
            {
                "Bond": complete.iloc[k]["Bond"] if "Bond" in complete.columns and pd.notna(complete.iloc[k]["Bond"]) else f"Bond {k + 1}",
                "Maturity (periods)": b.maturity,
                "Market price": b.price,
                "Model price (lattice)": lat_price,
                "Error (model − market)": lat_price - b.price,
                "Error (%)": (lat_price / b.price - 1.0) * 100.0,
            }
        )
    cmp_df = pd.DataFrame(cmp_rows)
    st.markdown("**Market versus model prices**")
    st.dataframe(
        cmp_df, hide_index=True, width="stretch",
        column_config={
            "Market price": st.column_config.NumberColumn(format="%.6f"),
            "Model price (lattice)": st.column_config.NumberColumn(format="%.6f"),
            "Error (model − market)": st.column_config.NumberColumn(format="%.3e"),
            "Error (%)": st.column_config.NumberColumn(format="%.3e"),
        },
    )
    surv_full = credit.survival_curve(h, q)
    haz_df = pd.DataFrame(
        {
            "Period i": np.arange(N),
            "Time t_i (yrs)": dt * np.arange(N),
            "Hazard h_i (%)": h_vec * 100.0,
            "Survival q(t_{i+1})": surv_full[1:],
            "Cumulative default prob.": 1.0 - surv_full[1:],
            "Source": ["calibrated"] * n_h + ["extrapolated (flat)"] * (N - n_h),
        }
    )
    st.markdown("**Calibrated hazard curve**")
    st.dataframe(haz_df, hide_index=True, width="stretch",
                 column_config={"Hazard h_i (%)": st.column_config.NumberColumn(format="%.5f"),
                                "Survival q(t_{i+1})": st.column_config.NumberColumn(format="%.6f"),
                                "Cumulative default prob.": st.column_config.NumberColumn(format="%.6f")})
    st.download_button("Download hazard curve (CSV)", haz_df.to_csv(index=False).encode(), "calibrated_hazards.csv", "text/csv", key="dl_cal")

    if chk(st, "Show calibrated hazard, survival and pricing-error plots", True, key="cal_plots"):
        p1, p2, p3 = st.columns(3)
        fig = go.Figure(go.Scatter(x=dt * np.arange(N), y=h_vec * 100.0, mode="lines+markers", line_shape="hv", name="hazard"))
        fig.add_vline(x=n_h * dt, line_dash="dot", annotation_text="last bond", annotation_position="top left")
        fig.update_layout(title="Hazard per period (%)", xaxis_title="t_i (years)", yaxis_title="h_i (%)", height=320,
                          margin=dict(l=10, r=10, t=40, b=10))
        p1.plotly_chart(fig, width="stretch", key="fig_cal_h")
        fig = go.Figure(go.Scatter(x=dt * np.arange(N + 1), y=surv_full, mode="lines+markers", name="survival"))
        fig.update_layout(title="Survival probability q(t)", xaxis_title="t (years)", yaxis_title="q(t)", height=320,
                          margin=dict(l=10, r=10, t=40, b=10))
        p2.plotly_chart(fig, width="stretch", key="fig_cal_s")
        fig = go.Figure(go.Bar(x=cmp_df["Bond"], y=cmp_df["Error (model − market)"]))
        fig.update_layout(title="Price error (model − market)", yaxis_title="price units", height=320,
                          margin=dict(l=10, r=10, t=40, b=10))
        p3.plotly_chart(fig, width="stretch", key="fig_cal_e")

if float(np.nanmax(h)) == 0.0:
    st.success("Hazard is zero everywhere: defaultable bonds equal their default-free counterparts and CDS spreads are 0.")

with st.expander("Hazard lattice h(i, j) in %", expanded=False):
    show_lattice(h, N - 1, dt, key="hazard", decimals=4, scale=100.0, label="hazard_lattice", value_label="Hazard h (%)")

with st.expander("Credit term structure implied by the lattice", expanded=False):
    surv = credit.survival_curve(h, q)
    rows = []
    for k in range(1, N + 1):
        z = credit.price_defaultable_bond(r, h, dt, q, credit.DefaultableBond(1.0, 0.0, k, 0.0))
        rows.append(
            {
                "Maturity (yrs)": k * dt,
                "Default-free P(0,t)": P_model[k],
                "Survival prob. q(t)": surv[k],
                "Cumulative default prob.": 1.0 - surv[k],
                "Defaultable zero (R=0)": z.price,
                "Credit spread (%)": z.info["yield_spread"] * 100.0,
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    if credit.is_state_independent(h):
        st.caption("With a state-independent hazard the defaultable zero equals q(t)·P(0,t).")

# --------------------------------------------------------------------------- #
# 4 · Instruments priced with this hazard curve
# --------------------------------------------------------------------------- #
st.divider()
st.header("4 · Instrument")
INSTRUMENTS = ["Defaultable zero-coupon bond", "Defaultable coupon bond", "Credit default swap (CDS)"]
DZCB, DCPN, CDSI = INSTRUMENTS
instrument = st.radio("Select the instrument to price", INSTRUMENTS, horizontal=True, key="instrument")
st.caption(
    "Priced on the short-rate lattice above with the hazard curve of section 3"
    + (" (calibrated; the recovery used here is the sidebar's pricing recovery)." if calibrated else " (manual).")
    + " With h = 0 they reduce to the default-free results."
)

try:
    if instrument in (DZCB, DCPN):
        zero = instrument == DZCB
        pre = "dzc" if zero else "dcb"
        clamp(f"{pre}_tb", 1, N)
        c1, c2, c3 = st.columns(3)
        face = num(c1, "Face value", 1.0, 1e9, 100.0, 1.0, key=f"{pre}_face")
        cpn_pct = 0.0 if zero else num(c2, "Annual coupon rate (%)", 0.0, 50.0, 4.0, 0.25, key=f"{pre}_cpn")
        tb = int(num(c3, "Maturity (periods)", 1, N, N, 1, key=f"{pre}_tb"))
        c3.caption(f"= {tb * dt:.2f} years")
        st.caption(f"Recovery R = {fmt(rec_pct, 2)}% of face value, paid at the default date (set in the sidebar).")
        dbond = credit.DefaultableBond(face, cpn_pct / 100.0, tb, rec_pct / 100.0)
        if zero:
            basis = "cum"
        else:
            shown = st.radio(
                "Lattice shows",
                ["Cum-coupon (includes the cash flow paid at that date)", "Ex-coupon (just after that date's cash flow)"],
                horizontal=True,
                key=f"{pre}_basis",
            )
            basis = "cum" if shown.startswith("Cum") else "ex"
        res = credit.price_defaultable_bond(r, h, dt, q, dbond, basis)
        pct = lambda x: f"{fmt(x * 100)}%" if np.isfinite(x) else "n/a"
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Defaultable price today", fmt(res.price))
        m2.metric("Default-free price", fmt(res.info["default_free_price"]))
        m3.metric("PV of credit loss", fmt(res.info["pv_credit_loss"]))
        m4.metric("Survival probability to T", f"{fmt(res.info['survival_probability'] * 100)}%")
        m5, m6, m7 = st.columns(3)
        m5.metric("Yield to maturity", pct(res.info["yield"]))
        m6.metric("Default-free yield", pct(res.info["default_free_yield"]))
        m7.metric("Yield spread", pct(res.info["yield_spread"]))
        if "price_from_curve" in res.info:
            st.caption(
                "Closed-form check (state-independent hazard): c·Σ q(tₖ)P(0,tₖ) + F·q(T)P(0,T) + R·F·Σ (q(tₖ₋₁)−q(tₖ))P(0,tₖ) "
                f"= {fmt(res.info['price_from_curve'])}"
            )
        else:
            st.caption("The hazard is state-dependent, so the product-form closed-form check does not apply; the lattice is exact.")
        st.subheader("Defaultable zero-coupon bond price lattice" if zero else "Defaultable coupon bond price lattice")
        st.caption(
            "Values at nodes where no default has occurred yet. Default nodes are absorbing and worth 0 after the "
            "recovery R·F has been paid on the default date."
        )
        show_lattice(res.lattice, res.horizon, dt, key=pre, label="defaultable_zero_lattice" if zero else "defaultable_coupon_lattice",
                     value_label="Defaultable bond price")
        st.latex(
            r"B_{T,j}=F+C,\qquad B_{i,j}=C+\beta_{i,j}\Big[(1-h_{i,j})\big(qB_{i+1,j+1}+(1-q)B_{i+1,j}\big)+h_{i,j}\,R\,F\Big],"
            r"\quad C=F\,c\,\Delta t\ (0\text{ for a zero})"
        )

    else:  # CDS
        clamp("cds_T", 1, N)
        c1, c2, c3 = st.columns(3)
        notional = num(c1, "Notional", 1.0, 1e12, 1_000_000.0, 100_000.0, key="cds_notional")
        T_C = int(num(c2, "CDS maturity (periods)", 1, N, N, 1, key="cds_T"))
        c2.caption(f"= {T_C * dt:.2f} years; premium every Δt")
        side = c3.radio("Position", ["Protection buyer", "Protection seller"], key="cds_side")
        st.caption(f"Recovery R = {fmt(rec_pct, 2)}% of notional, paid at the default date (set in the sidebar).")
        prot_leg, annuity = credit.cds_legs(r, h, dt, q, T_C, rec_pct / 100.0)
        par = float(prot_leg[0, 0] / annuity[0, 0])
        c5, c6 = st.columns(2)
        at_par = c5.checkbox("Set spread to par", False, key="cds_par")
        default_once("cds_S", 100.0)
        spread = par if at_par else num(c6, "Spread S (bps p.a.)", 0.0, 100000.0, step=5.0, format="%.4f", key="cds_S") / 1e4
        res = credit.price_cds(r, h, dt, q, spread, notional, T_C, rec_pct / 100.0, protection_buyer=side.startswith("Protection buyer"))
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(f"CDS value ({side.split()[1]})", fmt(res.price))
        m2.metric("Par spread", f"{fmt(res.info['par_spread'] * 100)}%")
        m3.metric("Protection leg PV", fmt(res.info["protection_leg"]))
        m4.metric("Premium leg PV (incl. accrued)", fmt(res.info["premium_leg"]))
        st.caption(f"Par spread = {fmt(res.info['par_spread'] * 1e4, 3)} bps · spread used = {fmt(spread * 1e4, 3)} bps.")
        if "par_spread_from_curve" in res.info:
            st.caption(
                "Closed-form par spread (state-independent hazard): (1−R)Σ(q(tₖ₋₁)−q(tₖ))P(0,tₖ) / "
                f"(Δt/2·Σ(q(tₖ₋₁)+q(tₖ))P(0,tₖ)) = {fmt(res.info['par_spread_from_curve'] * 100)}%"
            )
        view = st.radio(
            "Lattice shows",
            ["Contract value (alive nodes)", "Forward-start par spread (% p.a.)"],
            horizontal=True,
            key="cds_view",
        )
        if view.startswith("Contract"):
            st.subheader("CDS value lattice")
            st.caption(
                "Value to the " + side.split()[1] + " at nodes where the reference entity has not defaulted. "
                "If default occurs in a period, the contract ends at the end of that period: the buyer pays accrued "
                "premium Δt/2·S·N and receives (1−R)N."
            )
            show_lattice(res.lattice, res.horizon, dt, key="cds", label="cds_lattice", value_label="CDS value")
            st.latex(
                r"V_{T,j}=0,\qquad V_{i,j}=\beta_{i,j}\Big[(1-h_{i,j})\big(qV_{i+1,j+1}+(1-q)V_{i+1,j}-\Delta t\,S\,N\big)"
                r"+h_{i,j}\big((1-R)N-\tfrac{\Delta t}{2}SN\big)\Big]\quad(\text{buyer})"
            )
        else:
            st.subheader("Forward-start par spread lattice")
            st.caption("Protection leg ÷ risky annuity at each alive node: the spread that would make a CDS started there worth zero.")
            show_lattice(res.info["par_spread_lattice"], max(res.horizon - 1, 0), dt, key="cdsps", scale=100.0, decimals=5,
                         label="cds_par_spread_lattice", value_label="Par spread (%)")
            st.latex(r"S^{\mathrm{par}}_{i,j}=\frac{\text{protection}_{i,j}}{\text{risky annuity}_{i,j}}")
except ValueError as exc:
    st.error(str(exc))

st.divider()
st.caption("Educational tool — one-factor recombining lattice, reduced-form (hazard-rate) default, recovery of face value paid at the default date.")
