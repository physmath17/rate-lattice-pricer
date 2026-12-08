"""Interactive term-structure lattice pricer (default-free instruments).  Run with:  streamlit run app.py

Defaultable bonds, credit default swaps and hazard-rate calibration live in ``credit_app.py``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from lattice_pricer import core as lp
from lattice_pricer.rate_setup import render_rate_setup
from lattice_pricer.ui import chk, clamp, default_once, fmt, num, persist_state, preset_curve, show_lattice

st.set_page_config(page_title="Term-Structure Lattice Pricer", page_icon="📈", layout="wide")

PERSISTED_PREFIXES = ("zcb_", "cbd_", "opt_", "fwd_", "fut_", "cpl_", "flt_", "swp_", "swn_",
                      "layout_", "sb_", "ts_")
persist_state(PERSISTED_PREFIXES)  # keep each instrument's inputs alive while it is not drawn

st.title("📈 Term-Structure Lattice Pricer")
st.caption(
    "Binomial short-rate lattice → price bonds, bond options, forwards, futures, caplets, floorlets, swaps and swaptions "
    "by backward induction under the risk-neutral measure. Default risk (defaultable bonds, CDS, hazard-rate calibration) "
    "is in the companion app: `streamlit run credit_app.py`."
)

setup = render_rate_setup()
dt, N, q, r, P_model = setup.dt, setup.N, setup.q, setup.r, setup.P_model

# --------------------------------------------------------------------------- #
# 3 · Instrument selector
# --------------------------------------------------------------------------- #
st.divider()
st.header("3 · Instrument")
ALL_INSTRUMENTS = [
    "Zero-coupon bond",
    "Coupon bond",
    "Option on a bond (call / put)",
    "Forward on a bond",
    "Futures on a bond",
    "Caplet",
    "Floorlet",
    "Interest-rate swap",
    "Swaption",
]
ZCB, CPN, OPT, FWD, FUT, CAPLET, FLOORLET, SWAP, SWAPTION = INSTRUMENTS = ALL_INSTRUMENTS
instrument = st.radio("Select the instrument to price", INSTRUMENTS, horizontal=True, key="instrument")
st.caption("Each instrument remembers the values you entered, even after you switch to another instrument and back.")


def bond_inputs(prefix: str, min_maturity: int = 2) -> lp.Bond:
    clamp(f"{prefix}_tb", min_maturity, N)
    c1, c2, c3 = st.columns(3)
    face = num(c1, "Face value", 1.0, 1e9, 100.0, 1.0, key=f"{prefix}_face")
    cpn = num(c2, "Annual coupon rate (%)", 0.0, 50.0, 4.0, 0.25, key=f"{prefix}_cpn")
    tb = int(num(c3, "Bond maturity (periods)", min_maturity, N, N, 1, key=f"{prefix}_tb"))
    c3.caption(f"= {tb * dt:.2f} years. Coupon per period = {fmt(face * cpn / 100 * dt)}")
    return lp.Bond(face, cpn / 100.0, tb)


def basis_input(prefix: str) -> str:
    choice = st.selectbox(
        "Underlying price used at expiry",
        ["Ex-coupon (after the coupon date)", "Cum-coupon (includes that date's coupon)"],
        key=f"{prefix}_basis",
    )
    return "ex" if choice.startswith("Ex") else "cum"


def expiry_input(prefix: str, label: str, maturity: int, container=st) -> int:
    clamp(f"{prefix}_exp", 1, maturity - 1)
    return int(num(container, label, 1, maturity - 1, min(4, maturity - 1), 1, key=f"{prefix}_exp"))


try:
    if instrument in (ZCB, CPN):
        zero = instrument == ZCB
        pre = "zcb" if zero else "cbd"
        clamp(f"{pre}_tb", 1, N)
        c1, c2, c3 = st.columns(3)
        face = num(c1, "Face value", 1.0, 1e9, 100.0, 1.0, key=f"{pre}_face")
        cpn_pct = 0.0 if zero else num(c2, "Annual coupon rate (%)", 0.0, 50.0, 4.0, 0.25, key=f"{pre}_cpn")
        tb = int(num(c3, "Maturity (periods)", 1, N, N, 1, key=f"{pre}_tb"))
        c3.caption(f"= {tb * dt:.2f} years")
        bond = lp.Bond(face, cpn_pct / 100.0, tb)
        if zero:
            basis = "cum"  # a zero-coupon bond's last cash flow is the face value, so always show it
        else:
            shown = st.radio(
                "Lattice shows",
                ["Cum-coupon (includes the cash flow paid at that date)", "Ex-coupon (just after that date's cash flow)"],
                horizontal=True,
                key=f"{pre}_basis",
            )
            basis = "cum" if shown.startswith("Cum") else "ex"
            st.caption(
                "Ex-coupon is the value just after the cash flow is paid, so it is 0 at maturity (the bond has "
                "been redeemed). Cum-coupon includes that final payment (face + coupon)."
            )
        res = lp.price_bond(r, dt, q, bond, basis)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Price today", fmt(res.price))
        m2.metric("Yield to maturity", f"{fmt(res.info['yield'] * 100)}%")
        m3.metric("Σ cash flows × P(0,t)", fmt(res.info["pv_from_curve"]))
        m4.metric("Discount factor P(0,T)", fmt(res.info["discount_factor"], 6))
        st.subheader("Zero-coupon bond price lattice" if zero else "Coupon bond price lattice")
        if zero:
            st.caption("At maturity every node equals the face value (pull to par).")
        show_lattice(res.lattice, res.horizon, dt, key=pre, label="zero_coupon_lattice" if zero else "coupon_bond_lattice",
                     value_label="Bond price")
        if zero:
            st.latex(r"B_{T,j}=F,\qquad B_{i,j}=\beta_{i,j}\,[\,qB_{i+1,j+1}+(1-q)B_{i+1,j}\,]")
        else:
            st.latex(r"B_{T,j}=F+C,\qquad B_{i,j}=C+\beta_{i,j}\,[\,qB_{i+1,j+1}+(1-q)B_{i+1,j}\,],\quad C=F\,c\,\Delta t")

    elif instrument == OPT:
        bond = bond_inputs("opt")
        c1, c2, c3, c4 = st.columns(4)
        kind_o = c1.radio("Type", ["Call", "Put"], horizontal=True, key="opt_kind").lower()
        style = c2.radio("Style", ["European", "American"], horizontal=True, key="opt_style").lower()
        expiry = expiry_input("opt", "Option expiry (periods)", bond.maturity, c3)
        strike = num(c4, "Strike", 0.0, 1e9, float(bond.face), 0.5, key="opt_strike")
        basis = basis_input("opt")
        res = lp.price_bond_option(r, dt, q, bond, strike, expiry, kind_o, style, basis)
        m1, m2, m3 = st.columns(3)
        m1.metric(f"{style.capitalize()} {kind_o}", fmt(res.price))
        m2.metric("Bond price today", fmt(res.info["underlying_price"]))
        m3.metric("Option / face", f"{fmt(100 * res.price / bond.face)}%")
        st.subheader(f"{style.capitalize()} {kind_o} — option value lattice")
        if style == "american":
            st.caption("* marks nodes where immediate exercise is optimal.")
        show_lattice(res.lattice, res.horizon, dt, key="opt", flags=res.exercise, label="option_lattice", value_label="Option value")
        st.latex(r"V_{i,j}=\max\!\Big(\text{payoff}_{i,j},\; \beta_{i,j}\,[\,qV_{i+1,j+1}+(1-q)V_{i+1,j}\,]\Big)")

    elif instrument == FWD:
        bond = bond_inputs("fwd")
        c1, c2 = st.columns(2)
        expiry = expiry_input("fwd", "Forward expiry (periods)", bond.maturity, c1)
        use_fair = chk(c2, "Use the fair forward price as delivery price", True, key="fwd_fair")
        delivery = None
        if not use_fair:
            delivery = num(c2, "Delivery price", 0.0, 1e9, float(bond.face), 0.5, key="fwd_K")
        basis = basis_input("fwd")
        res = lp.price_bond_forward(r, dt, q, bond, expiry, delivery, basis)
        m1, m2, m3 = st.columns(3)
        m1.metric("Fair forward price", fmt(res.info["fair_forward_price"]))
        m2.metric("Delivery price used", fmt(res.info["delivery_price"]))
        m3.metric("Value of long forward today", fmt(res.price))
        view = st.radio(
            "Lattice shows",
            ["Forward price f(i, j)", "Contract value of the long forward (delivery price K)"],
            horizontal=True,
            key="fwd_view",
        )
        if view.startswith("Forward price"):
            st.subheader("Forward price lattice")
            st.caption("Fair delivery price for the bond at expiry, as seen from each node. At expiry it equals the bond price.")
            show_lattice(res.info["forward_price_lattice"], res.horizon, dt, key="fwd_price", label="forward_price_lattice", value_label="Forward price")
            st.latex(r"f_{i,j}=\frac{\mathrm{PV}_{i,j}(B_T)}{P(i,j;T)},\qquad f_{T,j}=B_{T,j}")
        else:
            st.subheader("Forward contract value lattice (long position)")
            st.caption("Value of an existing forward with delivery price K. It is 0 today when K is the fair forward price.")
            show_lattice(res.lattice, res.horizon, dt, key="fwd", label="forward_value_lattice", value_label="Forward value")
            st.latex(r"V_{i,j}=P(i,j;T)\,(f_{i,j}-K),\qquad V_{T,j}=B_{T,j}-K")

    elif instrument == FUT:
        bond = bond_inputs("fut")
        expiry = expiry_input("fut", "Futures expiry (periods)", bond.maturity)
        basis = basis_input("fut")
        res = lp.price_bond_future(r, dt, q, bond, expiry, basis)
        m1, m2, m3 = st.columns(3)
        m1.metric("Futures price today", fmt(res.price))
        m2.metric("Forward price (same terms)", fmt(res.info["forward_price"]))
        m3.metric("Futures − forward", fmt(res.info["futures_minus_forward"]))
        st.subheader("Futures price lattice (marked to market, no discounting)")
        show_lattice(res.lattice, res.horizon, dt, key="fut", label="futures_lattice", value_label="Futures price")
        st.latex(r"F_{T,j}=B_{T,j},\qquad F_{i,j}=qF_{i+1,j+1}+(1-q)F_{i+1,j}")

    elif instrument in (CAPLET, FLOORLET):
        is_cap = instrument == CAPLET
        pre = "cpl" if is_cap else "flt"
        name = "caplet" if is_cap else "floorlet"
        clamp(f"{pre}_reset", 1, N - 1)
        c1, c2, c3 = st.columns(3)
        notional = num(c1, "Notional", 1.0, 1e12, 1_000_000.0, 100_000.0, key=f"{pre}_notional")
        reset = int(num(c2, "Reset period k", 1, N - 1, min(2, N - 1), 1, key=f"{pre}_reset"))
        c2.caption(f"Rate set at t = {reset * dt:.2f}y, paid at t = {(reset + 1) * dt:.2f}y")
        fwd = (P_model[reset] / P_model[reset + 1] - 1.0) / dt
        default_once(f"{pre}_K", round(fwd * 100, 5))
        strike = num(c3, "Strike (% p.a.)", 0.0, 50.0, step=0.05, format="%.5f", key=f"{pre}_K") / 100.0
        res = lp.price_caplet(r, dt, q, strike, notional, reset, name)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(name.capitalize() + " value", fmt(res.price))
        m2.metric("Forward rate for the period", f"{fmt(res.info['forward_rate'] * 100)}%")
        m3.metric("Strike", f"{fmt(strike * 100)}%")
        m4.metric(("Put" if is_cap else "Call") + " on 1-period zero (check)", fmt(res.info["equivalent_zcb_option"]))
        st.subheader(f"{name.capitalize()} value lattice")
        st.caption(
            "Value of the single payment L·Δt·(" + ("r − K" if is_cap else "K − r") + ")⁺ made one period after the "
            "reset, seen from each node up to the reset date. The check equals L(1+KΔt) "
            + ("puts" if is_cap else "calls") + " on a one-period zero-coupon bond struck at 1/(1+KΔt)."
        )
        show_lattice(res.lattice, res.horizon, dt, key=pre, label=f"{name}_lattice", value_label=f"{name.capitalize()} value")
        if is_cap:
            st.latex(r"V_{k,j}=\beta_{k,j}\,L\,\Delta t\,(r_{k,j}-K)^+,\qquad V_{i,j}=\beta_{i,j}\,[\,qV_{i+1,j+1}+(1-q)V_{i+1,j}\,]")
        else:
            st.latex(r"V_{k,j}=\beta_{k,j}\,L\,\Delta t\,(K-r_{k,j})^+,\qquad V_{i,j}=\beta_{i,j}\,[\,qV_{i+1,j+1}+(1-q)V_{i+1,j}\,]")

    elif instrument == SWAP:
        clamp("swp_start", 0, N - 1)
        c1, c2, c3, c4 = st.columns(4)
        notional = num(c1, "Notional", 1.0, 1e12, 1_000_000.0, 100_000.0, key="swp_notional")
        start = int(num(c2, "Swap start (first reset, periods)", 0, N - 1, 0, 1, key="swp_start"))
        clamp("swp_T", start + 1, N)
        T_S = int(num(c3, "Swap maturity (last payment, periods)", start + 1, N, N, 1, key="swp_T"))
        side = c4.radio("Position", ["Payer (pay fixed)", "Receiver (receive fixed)"], key="swp_side")
        st.caption(
            f"Floating rate set at t = {start}, …, {T_S - 1} and paid in arrears at t = {start + 1}, …, {T_S} "
            f"({T_S - start} payments{'; forward-starting' if start > 0 else ''})."
        )
        par = lp.forward_swap_rate(r, dt, q, start, T_S)
        c5, c6 = st.columns(2)
        at_par = c5.checkbox("Set fixed rate to par", False, key="swp_par")
        default_once("swp_K", round(par * 100, 5))
        fixed = par if at_par else num(c6, "Fixed rate (% p.a.)", 0.0, 50.0, step=0.05, format="%.5f", key="swp_K") / 100.0
        res = lp.price_swap(r, dt, q, fixed, notional, T_S, payer=side.startswith("Payer"), start=start)
        m1, m2, m3 = st.columns(3)
        m1.metric("Swap value today", fmt(res.price))
        m2.metric("Par swap rate", f"{fmt(res.info['par_swap_rate'] * 100)}%")
        m3.metric("Fixed rate used", f"{fmt(fixed * 100)}%")
        st.subheader("Swap value lattice (remaining payments, ex-payment)")
        show_lattice(res.lattice, res.horizon, dt, key="swp", label="swap_lattice", value_label="Swap value")
        st.latex(r"W_{i,j}=\beta_{i,j}\Big[L(r_{i,j}-K)\Delta t\,\mathbf 1_{i\ge s}+qW_{i+1,j+1}+(1-q)W_{i+1,j}\Big],\quad W_{T,j}=0\quad(s=\text{start})")

    elif instrument == SWAPTION:
        clamp("swn_exp", 1, N - 1)
        c1, c2, c3 = st.columns(3)
        notional = num(c1, "Notional", 1.0, 1e12, 1_000_000.0, 100_000.0, key="swn_notional")
        expiry = int(num(c2, "Swaption expiry (periods)", 1, N - 1, min(4, N - 1), 1, key="swn_exp"))
        clamp("swn_T", expiry + 1, N)
        T_S = int(num(c3, "Underlying swap maturity (periods)", expiry + 1, N, N, 1, key="swn_T"))
        c4, c5, c6 = st.columns(3)
        side = c4.radio("Swaption type", ["Payer", "Receiver"], horizontal=True, key="swn_side")
        style = c5.radio("Style", ["European", "American"], horizontal=True, key="swn_style").lower()
        fwd_rate = lp.forward_swap_rate(r, dt, q, expiry, T_S)
        atm = c6.checkbox("Strike = forward swap rate (at the money)", False, key="swn_atm")
        default_once("swn_K", round(fwd_rate * 100, 5))
        fixed = fwd_rate if atm else num(c6, "Strike (fixed rate, % p.a.)", 0.0, 50.0, step=0.05, format="%.5f", key="swn_K") / 100.0
        res = lp.price_swaption(r, dt, q, fixed, notional, expiry, T_S, side == "Payer", style)
        m1, m2, m3 = st.columns(3)
        m1.metric(f"{style.capitalize()} {side.lower()} swaption", fmt(res.price))
        m2.metric("Forward swap rate", f"{fmt(res.info['forward_swap_rate'] * 100)}%")
        m3.metric("Strike used", f"{fmt(fixed * 100)}%")
        st.subheader("Swaption value lattice")
        if style == "american":
            st.caption("* marks nodes where entering the swap immediately is optimal.")
        show_lattice(res.lattice, res.horizon, dt, key="swn", flags=res.exercise, label="swaption_lattice", value_label="Swaption value")
        st.latex(r"V_{i,j}=\max\!\Big(W_{i,j},\; \beta_{i,j}[\,qV_{i+1,j+1}+(1-q)V_{i+1,j}\,]\Big)")


except ValueError as exc:
    st.error(str(exc))

st.divider()
st.caption("Educational tool — one-factor recombining lattice, simple per-period compounding, no day-count or accrued-interest conventions.")
