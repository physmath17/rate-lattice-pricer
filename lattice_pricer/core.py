"""Binomial short-rate lattice pricing engine (pure NumPy / SciPy, no UI code).

Conventions
-----------
* Time is measured in *periods* of length ``dt`` years; ``t_i = i * dt``.
* A lattice is a square array of shape ``(N+1, N+1)``.  Entry ``[i, j]`` is the
  node at time step ``i`` with ``j`` up-moves (``0 <= j <= i``).  Unused entries
  are ``NaN``.
* From node ``(i, j)`` the short rate ``r[i, j]`` applies over ``[t_i, t_{i+1}]``
  (simple compounding per period).  The one-period discount factor is
  ``d = 1 / (1 + r * dt)``.
* The lattice moves to ``(i+1, j+1)`` with risk-neutral probability ``q`` and to
  ``(i+1, j)`` with probability ``1 - q``.
* Values are "ex-cash-flow" unless stated otherwise: the value at a node does not
  include a payment made at that very date.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq

Array = np.ndarray


# --------------------------------------------------------------------------- #
# Basic containers / helpers
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Bond:
    """Fixed-coupon bond paying ``face * coupon_rate * dt`` every period."""

    face: float
    coupon_rate: float  # annualised, e.g. 0.04
    maturity: int  # in periods


@dataclass
class Result:
    """Output of every ``price_*`` function."""

    price: float
    lattice: Array  # the instrument's pricing lattice
    horizon: int  # last time step that carries values in ``lattice``
    exercise: Array | None = None  # boolean array: optimal-exercise nodes
    info: dict = field(default_factory=dict)


def empty_lattice(n: int) -> Array:
    return np.full((n + 1, n + 1), np.nan)


def _n_steps(r: Array) -> int:
    return r.shape[0] - 1


def _check_time(name: str, value: int, low: int, high: int) -> None:
    if not (low <= value <= high):
        raise ValueError(f"{name} must be between {low} and {high} periods (got {value}).")


# --------------------------------------------------------------------------- #
# Term structure  <->  lattice
# --------------------------------------------------------------------------- #
def discount_factors_from_spot(spot: Array, dt: float) -> Array:
    """``P(0, t_k) = (1 + s_k dt)^(-k)`` for ``k = 1..N``; returns ``[1, P_1, ..., P_N]``."""
    spot = np.asarray(spot, dtype=float)
    k = np.arange(1, len(spot) + 1)
    return np.concatenate([[1.0], (1.0 + spot * dt) ** (-k)])


def implied_spot_rates(P: Array, dt: float) -> Array:
    """Inverse of :func:`discount_factors_from_spot` (``P[0] = 1`` is dropped)."""
    k = np.arange(1, len(P))
    return (np.asarray(P)[1:] ** (-1.0 / k) - 1.0) / dt


def build_multiplicative_lattice(r0: float, u: float, d: float, n: int) -> Array:
    """Short-rate lattice generated from today's rate and constant up/down factors.

    ``r[i, j] = r0 * u**j * d**(i - j)`` for ``i = 0..n-1`` (``j`` up-moves, ``i - j``
    down-moves).  The lattice recombines because ``u`` and ``d`` are the same at every
    node.  Nothing is fitted to a market curve: the term structure is an *output*,
    obtained with :func:`zero_prices`.
    """
    if r0 <= 0 or u <= 0 or d <= 0:
        raise ValueError("r0, u and d must all be positive.")
    if u <= d:
        raise ValueError("The up factor u must be larger than the down factor d.")
    r = empty_lattice(n)
    for i in range(n):
        j = np.arange(i + 1)
        r[i, : i + 1] = r0 * u**j * d ** (i - j)
    return r


def validate_rates(r: Array, dt: float) -> None:
    """Raise ``ValueError`` if the short-rate lattice is incomplete or has ``1 + r dt <= 0``."""
    for i in range(_n_steps(r)):
        row = r[i, : i + 1]
        if not np.all(np.isfinite(row)):
            raise ValueError(f"Short-rate lattice has a missing value at time step i={i}.")
        if np.any(1.0 + row * dt <= 0.0):
            raise ValueError(f"Short rate at time step i={i} is <= -1/dt; discounting is undefined.")


def arrow_debreu(r: Array, dt: float, q: float) -> Array:
    """State prices ``Q[i, j]``: time-0 value of $1 paid at node ``(i, j)``.

    ``Q[0,0] = 1`` and
    ``Q[i+1, j] = q Q[i, j-1] d[i, j-1] + (1-q) Q[i, j] d[i, j]``.
    """
    n = _n_steps(r)
    Q = np.zeros((n + 1, n + 1))
    Q[0, 0] = 1.0
    for i in range(n):
        d = Q[i, : i + 1] / (1.0 + r[i, : i + 1] * dt)
        Q[i + 1, 1 : i + 2] += q * d
        Q[i + 1, : i + 1] += (1.0 - q) * d
    return Q


def zero_prices(r: Array, dt: float, q: float) -> Array:
    """Model discount factors ``P(0, t_i) = sum_j Q[i, j]`` for ``i = 0..N``."""
    return arrow_debreu(r, dt, q).sum(axis=1)


def _solve_level(Q: Array, shape: Array, target: float, dt: float, i: int) -> float:
    """Level ``a`` such that ``sum_j Q_j / (1 + a shape_j dt) = target`` (one BDT calibration step)."""

    def gap(a: float) -> float:
        return float(np.sum(Q / (1.0 + a * shape * dt)) - target)

    lo, hi = 1e-14, 1e10
    g_lo = gap(lo)
    if g_lo < -1e-12:
        raise ValueError(
            f"The curve implies a negative forward rate between period {i} and {i + 1}; "
            "a positive-rate (BDT) lattice cannot be calibrated. Raise the rate at that "
            "maturity or use the manual short-rate lattice."
        )
    if g_lo <= 0.0:
        return lo
    try:
        return float(brentq(gap, lo, hi, xtol=1e-15, rtol=1e-14, maxiter=500))
    except ValueError as exc:  # pragma: no cover - extreme parameters only
        raise ValueError("Calibration failed; try a smaller volatility or fewer periods.") from exc


def _step_state_prices(Q: Array, rates: Array, dt: float, q: float) -> Array:
    d = Q / (1.0 + rates * dt)
    Qn = np.zeros(len(Q) + 1)
    Qn[1:] += q * d
    Qn[:-1] += (1.0 - q) * d
    return Qn


def calibrate_bdt(P: Array, dt: float, sigma, q: float = 0.5) -> Array:
    """Black-Derman-Toy lattice fitted to the discount curve ``P = [1, P_1, ..., P_N]``.

    ``r[i, j] = a_i * exp(sigma_i * sqrt(dt) * (2 j - i))``, equivalently
    ``a~_i e^{b_i j}`` with ``b_i = 2 sigma_i sqrt(dt)`` (the factor ``exp(-sigma_i sqrt(dt) i)`` is
    absorbed in ``a~_i``).  ``sigma`` is a constant, or a vector with one short-rate volatility
    per step ``i = 0..N-1`` (the entry for ``i = 0`` is irrelevant: that step has one node).
    The level ``a_i`` is found for each ``i`` by root-finding so that the lattice reprices
    ``P(0, t_{i+1})``, using forward induction on Arrow-Debreu prices.
    """
    P = np.asarray(P, dtype=float)
    n = len(P) - 1
    sig = np.broadcast_to(np.asarray(sigma, dtype=float), (n,)) if np.ndim(sigma) == 0 else np.asarray(sigma, dtype=float)
    if sig.shape != (n,):
        raise ValueError(f"sigma must be a scalar or have one entry per step ({n}).")
    if np.any(sig < 0):
        raise ValueError("Volatilities must be non-negative.")
    r = empty_lattice(n)
    Q = np.array([1.0])
    for i in range(n):
        shape = np.exp(sig[i] * np.sqrt(dt) * (2.0 * np.arange(i + 1) - i))
        a = _solve_level(Q, shape, P[i + 1], dt, i)
        r[i, : i + 1] = a * shape
        Q = _step_state_prices(Q, r[i, : i + 1], dt, q)
    return r


def _zcb_prices_at_time_1(r: Array, dt: float, q: float, m: int) -> Array:
    """Prices at nodes (1,0) and (1,1) of a zero-coupon bond maturing at step ``m >= 2``."""
    V = np.ones(m + 1)
    for k in range(m - 1, 0, -1):
        V = (q * V[1 : k + 2] + (1.0 - q) * V[: k + 1]) / (1.0 + r[k, : k + 1] * dt)
    return V


def yield_volatilities(r: Array, dt: float, q: float = 0.5) -> Array:
    """Model yield volatilities for maturities ``m = 2..N`` (array of length N-1).

    ``sigma_m = ln(y_u / y_d) / (2 sqrt(dt))`` where ``y_u, y_d`` are the (m-1)-period yields,
    compounded every ``dt``, of the zero maturing at ``t_m`` seen from the up / down node at
    time 1 (Black-Derman-Toy's yield-volatility definition, annualised).
    """
    n = _n_steps(r)
    out = np.full(max(n - 1, 0), np.nan)
    for m in range(2, n + 1):
        Zd, Zu = _zcb_prices_at_time_1(r, dt, q, m)
        yd, yu = ((Z ** (-1.0 / (m - 1)) - 1.0) / dt for Z in (Zd, Zu))
        out[m - 2] = np.log(yu / yd) / (2.0 * np.sqrt(dt))
    return out


def short_rate_vols(r: Array, dt: float) -> Array:
    """Short-rate volatilities ``sigma_i = ln(r_{i,1} / r_{i,0}) / (2 sqrt(dt))`` for steps ``i = 1..N-1``."""
    n = _n_steps(r)
    return np.array([np.log(r[i, 1] / r[i, 0]) / (2.0 * np.sqrt(dt)) for i in range(1, n)])


def calibrate_bdt_yield_vol(P: Array, yield_vols, dt: float, q: float = 0.5) -> Array:
    """BDT lattice fitted to the zero curve **and** a yield-volatility curve.

    ``P = [1, P_1, ..., P_N]``; ``yield_vols`` has one annualised volatility per maturity
    ``m = 2..N`` (length N-1), defined as in :func:`yield_volatilities`.  For each step ``i``
    (maturity ``m = i+1``) the pair ``(a_i, b_i)`` is solved from two equations: the lattice
    reprices ``P(0, t_m)``, and the model yield volatility of maturity ``m`` equals the input.
    The inner solve for ``a_i`` is the usual one-dimensional root-find; the outer solve is on
    ``sigma_i`` (``b_i = 2 sigma_i sqrt(dt)``).
    """
    P = np.asarray(P, dtype=float)
    yv = np.asarray(yield_vols, dtype=float)
    n = len(P) - 1
    if yv.shape != (max(n - 1, 0),):
        raise ValueError(f"Need {n - 1} yield volatilities (maturities 2..{n}).")
    if np.any(yv < 0):
        raise ValueError("Volatilities must be non-negative.")
    r = empty_lattice(n)
    r[0, 0] = _solve_level(np.array([1.0]), np.array([1.0]), P[1], dt, 0)
    Q = _step_state_prices(np.array([1.0]), r[0, :1], dt, q)
    for i in range(1, n):
        js = 2.0 * np.arange(i + 1) - i
        m = i + 1

        def fill(sig: float, i=i, js=js, Q=Q) -> None:
            shape = np.exp(sig * np.sqrt(dt) * js)
            r[i, : i + 1] = _solve_level(Q, shape, P[i + 1], dt, i) * shape

        def mismatch(sig: float, i=i, m=m) -> float:
            fill(sig)
            Zd, Zu = _zcb_prices_at_time_1(r, dt, q, m)
            yd, yu = ((Z ** (-1.0 / (m - 1)) - 1.0) / dt for Z in (Zd, Zu))
            return float(np.log(yu / yd) / (2.0 * np.sqrt(dt)) - yv[i - 1])

        lo, hi = 0.0, 3.0
        f_lo, f_hi = mismatch(lo), mismatch(hi)
        if f_lo > 0.0:
            raise ValueError(
                f"The yield volatility for maturity {m} is too low to match given the earlier periods; raise it."
            )
        if f_hi < 0.0:
            raise ValueError(f"The yield volatility for maturity {m} is too high to match; lower it.")
        sig = lo if f_lo == 0.0 else brentq(mismatch, lo, hi, xtol=1e-14, rtol=1e-13, maxiter=500)
        fill(sig)
        Q = _step_state_prices(Q, r[i, : i + 1], dt, q)
    return r


# --------------------------------------------------------------------------- #
# Generic roll-back
# --------------------------------------------------------------------------- #
def rollback(
    r: Array,
    dt: float,
    q: float,
    terminal: Array,
    T: int,
    intrinsic: Array | None = None,
    discount: bool = True,
) -> tuple[Array, Array]:
    """Backward induction from time ``T``.

    ``terminal`` holds the ``T+1`` node values at time ``T``.  If ``intrinsic`` is
    given (same shape as the lattice) early exercise is allowed at every step.
    With ``discount=False`` the expectation is taken without discounting (futures).
    Returns ``(values, exercise_flags)``.
    """
    n = _n_steps(r)
    V = empty_lattice(n)
    flags = np.zeros((n + 1, n + 1), dtype=bool)
    V[T, : T + 1] = terminal
    if intrinsic is not None:
        flags[T, : T + 1] = intrinsic[T, : T + 1] > 1e-12
    for i in range(T - 1, -1, -1):
        cont = q * V[i + 1, 1 : i + 2] + (1.0 - q) * V[i + 1, : i + 1]
        if discount:
            cont = cont / (1.0 + r[i, : i + 1] * dt)
        if intrinsic is not None:
            hit = intrinsic[i, : i + 1] > cont + 1e-12
            flags[i, : i + 1] = hit
            cont = np.where(hit, intrinsic[i, : i + 1], cont)
        V[i, : i + 1] = cont
    return V, flags


# --------------------------------------------------------------------------- #
# Bonds
# --------------------------------------------------------------------------- #
def bond_lattices(r: Array, dt: float, q: float, bond: Bond) -> tuple[Array, Array]:
    """Return ``(ex_coupon, cum_coupon)`` price lattices of the bond.

    ``cum[i, j] = ex[i, j] + coupon`` (coupon paid at ``i >= 1``); at maturity the
    cum-coupon price is ``face + coupon`` and the ex-coupon price is 0.
    """
    n = _n_steps(r)
    _check_time("Bond maturity", bond.maturity, 1, n)
    cpn = bond.face * bond.coupon_rate * dt
    ex, cum = empty_lattice(n), empty_lattice(n)
    T = bond.maturity
    cum[T, : T + 1] = bond.face + cpn
    ex[T, : T + 1] = 0.0
    for i in range(T - 1, -1, -1):
        nxt = q * cum[i + 1, 1 : i + 2] + (1.0 - q) * cum[i + 1, : i + 1]
        ex[i, : i + 1] = nxt / (1.0 + r[i, : i + 1] * dt)
        cum[i, : i + 1] = ex[i, : i + 1] + (cpn if i >= 1 else 0.0)
    return ex, cum


def _underlying(r, dt, q, bond, basis):
    if basis not in ("ex", "cum"):
        raise ValueError("basis must be 'ex' or 'cum'.")
    ex, cum = bond_lattices(r, dt, q, bond)
    return ex if basis == "ex" else cum


def bond_yield(price: float, bond: Bond, dt: float) -> float:
    """Yield to maturity (annualised, compounded every ``dt``) that reprices ``price``."""
    cpn = bond.face * bond.coupon_rate * dt
    k = np.arange(1, bond.maturity + 1)
    cash = np.full(bond.maturity, cpn)
    cash[-1] += bond.face

    def gap(y: float) -> float:
        return float(np.sum(cash * (1.0 + y * dt) ** (-k)) - price)

    try:
        return float(brentq(gap, -0.99 / dt, 100.0, xtol=1e-14, rtol=1e-14, maxiter=500))
    except ValueError:
        return float("nan")


def price_bond(r: Array, dt: float, q: float, bond: Bond, basis: str = "cum") -> Result:
    """Price lattice of a zero-coupon (``coupon_rate=0``) or coupon bond.

    ``basis='cum'`` shows the value including the cash flow paid at that date (so the
    maturity column equals face + coupon); ``'ex'`` shows the value just after it.
    """
    ex, cum = bond_lattices(r, dt, q, bond)
    lat = cum if basis == "cum" else ex
    P = zero_prices(r, dt, q)
    cpn = bond.face * bond.coupon_rate * dt
    pv_curve = cpn * P[1 : bond.maturity + 1].sum() + bond.face * P[bond.maturity]
    price = float(cum[0, 0])
    return Result(
        price=price,
        lattice=lat,
        horizon=bond.maturity,
        info={
            "coupon_per_period": cpn,
            "pv_from_curve": float(pv_curve),
            "yield": bond_yield(price, bond, dt),
            "discount_factor": float(P[bond.maturity]),
        },
    )


def price_bond_option(
    r: Array,
    dt: float,
    q: float,
    bond: Bond,
    strike: float,
    expiry: int,
    kind: str = "call",
    style: str = "european",
    basis: str = "ex",
) -> Result:
    """European / American call or put on a (coupon) bond."""
    _check_time("Option expiry", expiry, 1, bond.maturity - 1)
    B = _underlying(r, dt, q, bond, basis)
    sign = 1.0 if kind == "call" else -1.0
    intr = np.maximum(sign * (B - strike), 0.0)
    american = style == "american"
    V, flags = rollback(
        r, dt, q, intr[expiry, : expiry + 1], expiry, intrinsic=intr if american else None
    )
    return Result(
        price=float(V[0, 0]),
        lattice=V,
        horizon=expiry,
        exercise=flags if american else None,
        info={"underlying_price": float(B[0, 0])},
    )


def price_bond_forward(
    r: Array,
    dt: float,
    q: float,
    bond: Bond,
    expiry: int,
    delivery_price: float | None = None,
    basis: str = "ex",
) -> Result:
    """Long forward on a bond.  ``delivery_price=None`` uses the fair forward price."""
    _check_time("Forward expiry", expiry, 1, bond.maturity - 1)
    B = _underlying(r, dt, q, bond, basis)
    claim, _ = rollback(r, dt, q, B[expiry, : expiry + 1], expiry)  # PV of B_T
    zcb, _ = rollback(r, dt, q, np.ones(expiry + 1), expiry)  # P(i, j; T)
    fair = float(claim[0, 0] / zcb[0, 0])
    K = fair if delivery_price is None else float(delivery_price)
    V, _ = rollback(r, dt, q, B[expiry, : expiry + 1] - K, expiry)
    # forward price seen from every node: f[i, j] = PV_{i,j}(B_T) / P(i, j; T)
    fwd_lattice = claim / zcb
    return Result(
        price=float(V[0, 0]),
        lattice=V,
        horizon=expiry,
        info={
            "fair_forward_price": fair,
            "delivery_price": K,
            "underlying_price": float(B[0, 0]),
            "forward_price_lattice": fwd_lattice,
        },
    )


def price_bond_future(
    r: Array, dt: float, q: float, bond: Bond, expiry: int, basis: str = "ex"
) -> Result:
    """Futures price lattice: ``F_T = B_T`` and ``F_i = E^Q[F_{i+1}]`` (no discounting)."""
    _check_time("Futures expiry", expiry, 1, bond.maturity - 1)
    B = _underlying(r, dt, q, bond, basis)
    F, _ = rollback(r, dt, q, B[expiry, : expiry + 1], expiry, discount=False)
    fwd = price_bond_forward(r, dt, q, bond, expiry, None, basis).info["fair_forward_price"]
    return Result(
        price=float(F[0, 0]),
        lattice=F,
        horizon=expiry,
        info={"forward_price": fwd, "futures_minus_forward": float(F[0, 0]) - fwd},
    )


# --------------------------------------------------------------------------- #
# Caplets and floorlets
# --------------------------------------------------------------------------- #
def price_caplet(
    r: Array,
    dt: float,
    q: float,
    strike: float,
    notional: float,
    reset: int,
    kind: str = "caplet",
) -> Result:
    """Caplet (``kind='caplet'``) or floorlet (``'floorlet'``) on the period ``[t_reset, t_reset+1]``.

    The rate is the short rate at the node (set in advance) and the payment
    ``notional * dt * max(+-(r - K), 0)`` is made in arrears at ``t_reset + 1``, so the value at
    node ``(reset, j)`` is that payment times the node's one-period discount factor.  The
    result's ``info`` also reports the equivalent option on a one-period zero-coupon bond.
    """
    n = _n_steps(r)
    _check_time("Caplet/floorlet reset period", reset, 1, n - 1)
    if kind not in ("caplet", "floorlet"):
        raise ValueError("kind must be 'caplet' or 'floorlet'.")
    sign = 1.0 if kind == "caplet" else -1.0
    rates = r[reset, : reset + 1]
    terminal = notional * dt * np.maximum(sign * (rates - strike), 0.0) / (1.0 + rates * dt)
    V, _ = rollback(r, dt, q, terminal, reset)

    # caplet  = L (1 + K dt) puts  on a one-period zero with strike 1 / (1 + K dt)
    # floorlet = L (1 + K dt) calls on the same zero
    zero = Bond(face=1.0, coupon_rate=0.0, maturity=reset + 1)
    equivalent = price_bond_option(
        r, dt, q, zero, 1.0 / (1.0 + strike * dt), reset,
        "put" if kind == "caplet" else "call", "european", "ex",
    ).price * notional * (1.0 + strike * dt)
    P = zero_prices(r, dt, q)
    return Result(
        price=float(V[0, 0]),
        lattice=V,
        horizon=reset,
        info={
            "forward_rate": float((P[reset] / P[reset + 1] - 1.0) / dt),
            "equivalent_zcb_option": float(equivalent),
        },
    )


# --------------------------------------------------------------------------- #
# Swaps and swaptions
# --------------------------------------------------------------------------- #
def forward_swap_rate(r: Array, dt: float, q: float, start: int, maturity: int) -> float:
    """Par fixed rate of a swap that starts at ``start`` and ends at ``maturity``."""
    P = zero_prices(r, dt, q)
    return float((P[start] - P[maturity]) / (dt * P[start + 1 : maturity + 1].sum()))


def _swap_lattice(r, dt, q, fixed_rate, notional, maturity, payer, start=0):
    """Value ``S[i, j]`` of the remaining swap (payments at start+1..maturity).

    The floating rate is set in advance at ``t_i`` for ``i = start..maturity-1`` and paid in
    arrears at ``t_{i+1}``.  Before ``start`` there are no cash flows (forward-starting swap).
    """
    n = _n_steps(r)
    S = empty_lattice(n)
    S[maturity, : maturity + 1] = 0.0
    for i in range(maturity - 1, -1, -1):
        cf = notional * (r[i, : i + 1] - fixed_rate) * dt if i >= start else 0.0  # known at i, paid at i+1
        nxt = q * S[i + 1, 1 : i + 2] + (1.0 - q) * S[i + 1, : i + 1]
        S[i, : i + 1] = (cf + nxt) / (1.0 + r[i, : i + 1] * dt)
    return S if payer else -S


def price_swap(
    r: Array,
    dt: float,
    q: float,
    fixed_rate: float,
    notional: float,
    maturity: int,
    payer: bool = True,
    start: int = 0,
) -> Result:
    """Plain-vanilla swap: floating leg pays the short rate (set in advance, paid in arrears).

    ``maturity`` is the date of the last payment; the floating rate of that payment is set at
    ``maturity - 1``, so ``maturity <= N``.  ``start`` (default 0) is the first reset date of a
    forward-starting swap: payments are made at ``start + 1, ..., maturity``.
    """
    _check_time("Swap maturity", maturity, 1, _n_steps(r))
    _check_time("Swap start", start, 0, maturity - 1)
    S = _swap_lattice(r, dt, q, fixed_rate, notional, maturity, payer, start)
    return Result(
        price=float(S[0, 0]),
        lattice=S,
        horizon=maturity,
        info={"par_swap_rate": forward_swap_rate(r, dt, q, start, maturity)},
    )


def price_swaption(
    r: Array,
    dt: float,
    q: float,
    fixed_rate: float,
    notional: float,
    expiry: int,
    swap_maturity: int,
    payer: bool = True,
    style: str = "european",
) -> Result:
    """Option to enter a swap ending at ``swap_maturity``.

    European: exercise only at ``expiry``.  American: exercise at any period up to
    ``expiry`` into the remaining swap (same end date and fixed rate).
    """
    n = _n_steps(r)
    _check_time("Swaption expiry", expiry, 1, n - 1)
    _check_time("Swap maturity", swap_maturity, expiry + 1, n)
    S = _swap_lattice(r, dt, q, fixed_rate, notional, swap_maturity, payer)
    intr = np.maximum(S, 0.0)
    american = style == "american"
    V, flags = rollback(
        r, dt, q, intr[expiry, : expiry + 1], expiry, intrinsic=intr if american else None
    )
    return Result(
        price=float(V[0, 0]),
        lattice=V,
        horizon=expiry,
        exercise=flags if american else None,
        info={"forward_swap_rate": forward_swap_rate(r, dt, q, expiry, swap_maturity)},
    )
