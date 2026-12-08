"""Defaultable binomial short-rate lattice: reduced-form (hazard-rate) pricing engine.

Pure NumPy, no UI code.  Builds on :mod:`lattice_pricer.core`: the short-rate lattice
``r`` is the one produced there (BDT-calibrated, generated or manual), and every
function here takes it together with a *hazard-rate lattice* ``h``.

Model conventions
------------------------------------------------------------------------------------
* Nodes are ``(i, j, eta)``: time step ``i``, ``j`` up-moves, ``eta = 0`` if no default
  has occurred by ``t_i`` and ``eta = 1`` if it has.  ``eta = 1`` is **absorbing**.
* ``h[i, j]`` is the one-period conditional default probability
  ``Q(default in [t_i, t_{i+1}) | alive at (i, j))`` (a per-period probability, not an
  annualised intensity).  It may depend on the state ``j`` (state-dependent hazard) or
  only on ``i`` (state-independent, which makes default independent of the rates).
* From an alive node ``(i, j, 0)`` the transitions are
  ``q_u h`` / ``q_u (1-h)`` to ``(i+1, j+1, 1 / 0)`` and ``q_d h`` / ``q_d (1-h)`` to
  ``(i+1, j, 1 / 0)``, with ``q_u = q`` and ``q_d = 1 - q`` (``q`` as in ``core``).
  The default draw is independent of the up/down draw given the node.
* Discounting uses the default-free short rate, ``d = 1 / (1 + r dt)``.
* Recovery: ``R = E[R~]`` is a *fraction of face value*, independent of rates and default,
  and is paid at the first date ``t_{i+1}`` at which default is observed.  Nothing is paid
  after default, so every default node has value 0 (they are not stored).
* Coupon bond: coupon ``c = face * coupon_rate * dt`` at ``t_k`` and the face value at
  ``t_n`` are paid only if alive at that date.
* CDS: premiums every period (``delta = dt``).  If alive at ``t_k`` the buyer pays
  ``delta S N``; if default occurs in ``(t_{k-1}, t_k]`` the contract ends at ``t_k``, the
  buyer pays accrued premium ``(delta / 2) S N`` (uniform-default-time assumption) and the
  seller pays ``(1 - R) N``.  Value to the buyer = protection leg - premium leg.
* As in ``core``, lattices are ``(N+1, N+1)`` arrays with ``NaN`` for unused entries and
  values are ex-cash-flow unless stated otherwise.  All lattices below hold values at
  **alive** nodes ``(i, j, 0)``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares, minimize_scalar

from . import core
from .core import Array, Result, _check_time, _n_steps, empty_lattice


# --------------------------------------------------------------------------- #
# Containers and hazard lattice
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class DefaultableBond:
    """Fixed-coupon bond with default.  ``recovery`` is ``R = E[R~]`` as a fraction of face."""

    face: float
    coupon_rate: float  # annualised; coupon per period is face * coupon_rate * dt
    maturity: int  # in periods
    recovery: float = 0.0

    def default_free(self) -> core.Bond:
        return core.Bond(self.face, self.coupon_rate, self.maturity)


def validate_hazards(h: Array) -> None:
    """Raise ``ValueError`` if ``h`` is incomplete or outside ``[0, 1]``."""
    for i in range(_n_steps(h)):
        row = h[i, : i + 1]
        if not np.all(np.isfinite(row)):
            raise ValueError(f"Hazard lattice has a missing value at time step i={i}.")
        if np.any(row < 0.0) or np.any(row > 1.0):
            raise ValueError(f"Hazard rates at time step i={i} must lie in [0, 1].")


def build_hazard_lattice(h, n: int) -> Array:
    """Hazard lattice ``h[i, j]`` for ``i = 0..n-1`` from a scalar, a vector or an array.

    * scalar: constant hazard ``h`` in every node;
    * vector of length ``n``: state-independent term structure, ``h[i, j] = h_i``;
    * ``(n+1, n+1)`` array: fully state-dependent (only ``j <= i``, ``i < n`` is read).
    """
    arr = np.asarray(h, dtype=float)
    out = empty_lattice(n)
    if arr.ndim == 0:
        for i in range(n):
            out[i, : i + 1] = float(arr)
    elif arr.ndim == 1:
        if arr.shape[0] != n:
            raise ValueError(f"A hazard vector needs {n} entries (one per period), got {arr.shape[0]}.")
        for i in range(n):
            out[i, : i + 1] = arr[i]
    elif arr.ndim == 2:
        if arr.shape != (n + 1, n + 1):
            raise ValueError(f"A hazard array must have shape {(n + 1, n + 1)}, got {arr.shape}.")
        for i in range(n):
            out[i, : i + 1] = arr[i, : i + 1]
    else:
        raise ValueError("h must be a scalar, a vector or a 2-D array.")
    validate_hazards(out)
    return out


def is_state_independent(h: Array) -> bool:
    """True if ``h[i, j]`` does not depend on ``j`` (default independent of the rates)."""
    return all(np.ptp(h[i, : i + 1]) < 1e-14 for i in range(_n_steps(h)))


def _check_inputs(r: Array, h: Array, dt: float) -> None:
    if r.shape != h.shape:
        raise ValueError("The short-rate and hazard lattices must have the same shape.")
    core.validate_rates(r, dt)
    validate_hazards(h)


# --------------------------------------------------------------------------- #
# Survival probabilities and state prices
# --------------------------------------------------------------------------- #
def survival_lattice(h: Array, q: float) -> Array:
    """``S[i, j] = Q(reach alive node (i, j, 0))`` (undiscounted).  ``S[0, 0] = 1``."""
    n = _n_steps(h)
    S = np.zeros((n + 1, n + 1))
    S[0, 0] = 1.0
    for i in range(n):
        alive = S[i, : i + 1] * (1.0 - h[i, : i + 1])
        S[i + 1, 1 : i + 2] += q * alive
        S[i + 1, : i + 1] += (1.0 - q) * alive
    return S


def survival_curve(h: Array, q: float) -> Array:
    """``q(t_i) = Q(tau > t_i)`` for ``i = 0..N``.  Equals ``prod_{k<i}(1 - h_k)`` if state-independent."""
    return survival_lattice(h, q).sum(axis=1)


def arrow_debreu_credit(r: Array, h: Array, dt: float, q: float) -> tuple[Array, Array]:
    """State prices of the defaultable lattice.

    Returns ``(Q0, D)`` where ``Q0[i, j]`` is the time-0 price of $1 at alive node
    ``(i, j, 0)`` and ``D[k]`` (``k = 1..N``) is the time-0 price of $1 paid at ``t_k`` if
    default is first observed at ``t_k`` (``D[0] = 0``).
    """
    n = _n_steps(r)
    Q0 = np.zeros((n + 1, n + 1))
    Q0[0, 0] = 1.0
    D = np.zeros(n + 1)
    for i in range(n):
        d = Q0[i, : i + 1] / (1.0 + r[i, : i + 1] * dt)
        hi = h[i, : i + 1]
        D[i + 1] = float(np.sum(d * hi))
        Q0[i + 1, 1 : i + 2] += q * d * (1.0 - hi)
        Q0[i + 1, : i + 1] += (1.0 - q) * d * (1.0 - hi)
    return Q0, D


# --------------------------------------------------------------------------- #
# Generic defaultable roll-back
# --------------------------------------------------------------------------- #
def _cf(cf, i: int):
    """Cash flow specification at step ``i``: scalar, vector over time, or lattice."""
    a = np.asarray(cf, dtype=float)
    if a.ndim == 0:
        return float(a)
    if a.ndim == 1:
        return float(a[i])
    return a[i, : i + 1]


def rollback_credit(
    r: Array,
    h: Array,
    dt: float,
    q: float,
    T: int,
    survive_cf=0.0,
    default_cf=0.0,
    terminal=0.0,
) -> Array:
    """Backward induction on the alive nodes of the defaultable lattice, from ``T`` to 0.

    For ``i = T-1, ..., 0``::

        V[i, j] = ( (1 - h) * (q V[i+1, j+1] + (1-q) V[i+1, j] + survive_cf)
                    + h * default_cf ) / (1 + r dt)

    * ``survive_cf``: cash flow paid at ``t_{i+1}`` if still alive there;
    * ``default_cf``: cash flow paid at ``t_{i+1}`` if default occurs in ``(t_i, t_{i+1}]``;
    * ``terminal``: value at the alive nodes of time ``T``.

    Each of ``survive_cf`` / ``default_cf`` is a scalar, a length-``T`` vector indexed by
    ``i``, or a lattice indexed by ``(i, j)``.  Value after default is 0 (absorbing).
    """
    n = _n_steps(r)
    _check_time("Horizon", T, 1, n)
    V = empty_lattice(n)
    V[T, : T + 1] = terminal
    for i in range(T - 1, -1, -1):
        hi = h[i, : i + 1]
        cont = q * V[i + 1, 1 : i + 2] + (1.0 - q) * V[i + 1, : i + 1]
        V[i, : i + 1] = (
            (1.0 - hi) * (cont + _cf(survive_cf, i)) + hi * _cf(default_cf, i)
        ) / (1.0 + r[i, : i + 1] * dt)
    return V


# --------------------------------------------------------------------------- #
# Defaultable bonds
# --------------------------------------------------------------------------- #
def _check_bond(bond: DefaultableBond, n: int) -> None:
    _check_time("Bond maturity", bond.maturity, 1, n)
    if not (0.0 <= bond.recovery <= 1.0):
        raise ValueError("Recovery must lie in [0, 1].")


def defaultable_bond_lattices(
    r: Array, h: Array, dt: float, q: float, bond: DefaultableBond
) -> tuple[Array, Array]:
    """``(ex_coupon, cum_coupon)`` price lattices at the alive nodes (same convention as ``core``)."""
    _check_inputs(r, h, dt)
    _check_bond(bond, _n_steps(r))
    T, F = bond.maturity, bond.face
    cpn = F * bond.coupon_rate * dt
    survive = np.full(T, cpn)
    survive[-1] += F
    ex = rollback_credit(r, h, dt, q, T, survive_cf=survive, default_cf=bond.recovery * F)
    cum = ex.copy()
    cum[T, : T + 1] = F + cpn
    for i in range(1, T):
        cum[i, : i + 1] = ex[i, : i + 1] + cpn
    return ex, cum


def bond_price_from_curve(P: Array, surv: Array, bond: DefaultableBond, dt: float) -> float:
    """Closed form (valid for state-independent ``h``)::

        C sum_k q(t_k) P_k + F q(t_n) P_n + R F sum_k (q(t_{k-1}) - q(t_k)) P_k

    with ``C = F * coupon_rate * dt`` the coupon per period, ``P = core.zero_prices(...)`` and ``surv = survival_curve(...)``.
    """
    T, F, R = bond.maturity, bond.face, bond.recovery
    cpn = F * bond.coupon_rate * dt
    k = np.arange(1, T + 1)
    return float(
        cpn * np.sum(surv[k] * P[k])
        + F * surv[T] * P[T]
        + R * F * np.sum((surv[k - 1] - surv[k]) * P[k])
    )


def price_defaultable_bond(
    r: Array, h: Array, dt: float, q: float, bond: DefaultableBond, basis: str = "cum"
) -> Result:
    """Defaultable zero-coupon (``coupon_rate=0``) or coupon bond with recovery ``bond.recovery``."""
    if basis not in ("ex", "cum"):
        raise ValueError("basis must be 'ex' or 'cum'.")
    ex, cum = defaultable_bond_lattices(r, h, dt, q, bond)
    price = float(cum[0, 0])
    T = bond.maturity
    risk_free = bond.default_free()
    rf_price = float(core.bond_lattices(r, dt, q, risk_free)[1][0, 0])
    surv = survival_curve(h, q)
    info = {
        "default_free_price": rf_price,
        "pv_credit_loss": rf_price - price,
        "survival_probability": float(surv[T]),
        "default_probability": float(1.0 - surv[T]),
        "yield": core.bond_yield(price, risk_free, dt),
        "default_free_yield": core.bond_yield(rf_price, risk_free, dt),
        "state_independent_hazard": is_state_independent(h),
    }
    info["yield_spread"] = info["yield"] - info["default_free_yield"]
    if info["state_independent_hazard"]:
        info["price_from_curve"] = bond_price_from_curve(
            core.zero_prices(r, dt, q), surv, bond, dt
        )
    return Result(price=price, lattice=cum if basis == "cum" else ex, horizon=T, info=info)


# --------------------------------------------------------------------------- #
# Credit default swaps
# --------------------------------------------------------------------------- #
def cds_legs(
    r: Array, h: Array, dt: float, q: float, maturity: int, recovery: float
) -> tuple[Array, Array]:
    """Per-unit legs on the alive nodes: ``(protection, risky_annuity)``.

    ``protection`` is the value of receiving ``(1 - R)`` at the default date (notional 1);
    ``risky_annuity`` is the value of paying ``dt`` per period while alive plus the accrued
    ``dt / 2`` in the default period (spread 1, notional 1).  Value to the buyer of a
    CDS with spread ``S`` and notional ``N`` is ``N * (protection - S * risky_annuity)``.
    """
    _check_inputs(r, h, dt)
    _check_time("CDS maturity", maturity, 1, _n_steps(r))
    if not (0.0 <= recovery <= 1.0):
        raise ValueError("Recovery must lie in [0, 1].")
    prot = rollback_credit(r, h, dt, q, maturity, default_cf=1.0 - recovery)
    ann = rollback_credit(r, h, dt, q, maturity, survive_cf=dt, default_cf=0.5 * dt)
    return prot, ann


def cds_par_spread_from_curve(
    P: Array, surv: Array, maturity: int, recovery: float, dt: float
) -> float:
    """Closed-form par spread (state-independent ``h``)::

        (1 - R) sum_k (q_{k-1} - q_k) P_k  /  ( dt/2 sum_k (q_{k-1} + q_k) P_k )
    """
    k = np.arange(1, maturity + 1)
    num = (1.0 - recovery) * np.sum((surv[k - 1] - surv[k]) * P[k])
    den = 0.5 * dt * np.sum((surv[k - 1] + surv[k]) * P[k])
    return float(num / den)


def price_cds(
    r: Array,
    h: Array,
    dt: float,
    q: float,
    spread: float,
    notional: float,
    maturity: int,
    recovery: float,
    protection_buyer: bool = True,
) -> Result:
    """CDS value lattice (to the protection buyer, or seller if ``protection_buyer=False``).

    ``spread`` is annualised (premium per period = ``spread * dt * notional``).
    ``info['par_spread']`` is the spread that makes the contract worth zero today;
    ``info['par_spread_lattice']`` is the same ratio at every alive node (forward-start).
    """
    prot, ann = cds_legs(r, h, dt, q, maturity, recovery)
    with np.errstate(invalid="ignore", divide="ignore"):  # NaN padding outside the lattice
        par_lattice = prot / ann
    sign = 1.0 if protection_buyer else -1.0
    V = sign * notional * (prot - spread * ann)
    info = {
        "protection_leg": float(notional * prot[0, 0]),
        "premium_leg": float(notional * spread * ann[0, 0]),
        "risky_annuity": float(ann[0, 0]),
        "par_spread": float(prot[0, 0] / ann[0, 0]),
        "par_spread_lattice": par_lattice,
        "state_independent_hazard": is_state_independent(h),
    }
    if info["state_independent_hazard"]:
        info["par_spread_from_curve"] = cds_par_spread_from_curve(
            core.zero_prices(r, dt, q), survival_curve(h, q), maturity, recovery, dt
        )
    return Result(price=float(V[0, 0]), lattice=V, horizon=maturity, info=info)


# --------------------------------------------------------------------------- #
# Calibration of a state-independent hazard curve to defaultable bond prices
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class MarketBond:
    """A defaultable coupon bond with an observed price (``price`` per ``face``)."""

    face: float
    coupon_rate: float  # annualised, coupon per period = face * coupon_rate * dt
    maturity: int  # periods
    recovery: float  # fraction of face
    price: float

    def as_bond(self) -> DefaultableBond:
        return DefaultableBond(self.face, self.coupon_rate, self.maturity, self.recovery)


@dataclass
class HazardFit:
    """Result of :func:`calibrate_hazards`.  ``hazards[i]`` is the one-step hazard for period ``i``."""

    hazards: Array  # length n_h = max bond maturity
    survival: Array  # q(t_k), k = 0..n_h
    market_prices: Array
    model_prices: Array
    errors: Array  # model - market
    sum_error: float  # sum of squared price errors (the pure fit error, without the penalty)
    penalty: float  # smoothness penalty value
    n_params: int
    n_bonds: int
    rank: int  # rank of d(price)/d(parameters) at the solution
    success: bool
    message: str

    @property
    def rmse(self) -> float:
        return float(np.sqrt(np.mean(self.errors**2)))

    @property
    def max_abs_error(self) -> float:
        return float(np.max(np.abs(self.errors)))

    @property
    def free_directions(self) -> int:
        """Directions in parameter space along which the prices do not change (non-uniqueness)."""
        return max(self.n_params - self.rank, 0)


def extend_hazards(h: Array, n: int) -> Array:
    """Hazard vector of length ``n``: ``h`` followed by its last value held flat (n >= len(h))."""
    h = np.asarray(h, dtype=float)
    if n < len(h):
        raise ValueError(f"The lattice has only {n} periods but the hazard curve has {len(h)}.")
    return np.concatenate([h, np.full(n - len(h), h[-1])])


def _model_prices(P: Array, h: Array, bonds: list, dt: float) -> Array:
    surv = np.concatenate([[1.0], np.cumprod(1.0 - h)])
    return np.array([bond_price_from_curve(P, surv, b.as_bond(), dt) for b in bonds])


def _difference_matrix(n: int, order: int) -> Array:
    D = np.eye(n)
    for _ in range(order):
        D = np.diff(D, axis=0)
    return D


def calibrate_hazards(
    P: Array,
    bonds: list,
    dt: float,
    *,
    grid: str = "period",
    monotone: bool = False,
    smooth: float = 0.0,
    smooth_order: int = 1,
) -> HazardFit:
    """Fit a state-independent hazard curve ``h_0, ..., h_{n-1}`` to market prices of defaultable bonds.

    The model price of a bond is the closed form of the guide (equation for a state-independent hazard),
    ``c sum S_k P_k + F S_T P_T + rho F sum (S_{k-1} - S_k) P_k``, with ``P = [1, P(0,t_1), ...]``
    from the rate lattice (``core.zero_prices``).  All bonds share one credit event.  Minimises
    ``sum_i (model_i - market_i)^2 + smooth * ||D (100 h)||^2`` over ``0 <= h <= 1``.

    * ``grid="period"``: one hazard per period up to the longest maturity;
      ``grid="bonds"``: hazard flat between consecutive bond maturities (one unknown per distinct
      maturity, the classical bootstrap grid) - this removes most of the non-uniqueness.
    * ``monotone=True`` imposes ``h_0 <= h_1 <= ...``.
    * ``smooth > 0`` adds a penalty on first (``smooth_order=1``, favours flat curves) or second
      (``smooth_order=2``, favours straight lines) differences of the hazard curve, in percent.
    """
    if not bonds:
        raise ValueError("Add at least one bond to calibrate.")
    if grid not in ("period", "bonds"):
        raise ValueError("grid must be 'period' or 'bonds'.")
    if smooth < 0 or smooth_order not in (1, 2):
        raise ValueError("smooth must be >= 0 and smooth_order 1 or 2.")
    P = np.asarray(P, dtype=float)
    for b in bonds:
        if not (1 <= b.maturity <= len(P) - 1):
            raise ValueError(f"A bond maturity must be between 1 and {len(P) - 1} periods (got {b.maturity}).")
        if not (0.0 <= b.recovery <= 1.0):
            raise ValueError("Recoveries must lie in [0, 1].")
        if not (b.price > 0 and b.face > 0):
            raise ValueError("Prices and face values must be positive.")
    n_h = max(b.maturity for b in bonds)
    if grid == "bonds":
        edges = sorted({b.maturity for b in bonds})
        E = np.zeros((n_h, len(edges)))
        start = 0
        for k, m in enumerate(edges):
            E[start:m, k] = 1.0
            start = m
    else:
        E = np.eye(n_h)
    K = E.shape[1]
    market = np.array([b.price for b in bonds])
    D = _difference_matrix(n_h, smooth_order) if n_h > smooth_order else np.zeros((0, n_h))
    sw = np.sqrt(smooth)

    def hazards(x: Array) -> Array:
        p = np.cumsum(x) if monotone else x
        return np.clip(E @ p, 0.0, 1.0)

    def residuals(x: Array) -> Array:
        h = hazards(x)
        res = _model_prices(P, h, bonds, dt) - market
        if smooth > 0 and len(D):
            res = np.concatenate([res, sw * (D @ (100.0 * h))])
        return res

    # start: the best flat hazard
    flat = minimize_scalar(
        lambda x: float(np.sum((_model_prices(P, np.full(n_h, x), bonds, dt) - market) ** 2)),
        bounds=(0.0, 1.0), method="bounded", options={"xatol": 1e-12},
    ).x
    x0 = np.zeros(K)
    if monotone:
        x0[0] = flat
    else:
        x0[:] = flat
    sol = least_squares(residuals, x0, bounds=(0.0, 1.0), xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=5000)
    h = hazards(sol.x)
    model = _model_prices(P, h, bonds, dt)
    errors = model - market

    # identifiability: rank of d(prices)/d(parameters)
    eps = 1e-7
    J = np.empty((len(bonds), K))
    for k in range(K):
        xp = sol.x.copy()
        step = eps if xp[k] + eps <= 1.0 else -eps
        xp[k] += step
        J[:, k] = (_model_prices(P, hazards(xp), bonds, dt) - model) / step
    sv = np.linalg.svd(J, compute_uv=False)
    rank = int(np.sum(sv > 1e-6 * max(sv[0], 1e-300))) if sv.size else 0

    penalty = float(smooth * np.sum((D @ (100.0 * h)) ** 2)) if (smooth > 0 and len(D)) else 0.0
    surv = np.concatenate([[1.0], np.cumprod(1.0 - h)])
    return HazardFit(
        hazards=h, survival=surv, market_prices=market, model_prices=model, errors=errors,
        sum_error=float(np.sum(errors**2)), penalty=penalty, n_params=K, n_bonds=len(bonds),
        rank=rank, success=bool(sol.success), message=str(sol.message),
    )
