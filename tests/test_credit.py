import itertools

import numpy as np
import pytest

from lattice_pricer import core as lp
from lattice_pricer import credit as cr

DT, N = 0.5, 8
SPOT = 0.03 + 0.01 * (1 - np.exp(-DT * np.arange(1, N + 1) / 2))
BOND = cr.DefaultableBond(face=100.0, coupon_rate=0.04, maturity=N, recovery=0.4)


@pytest.fixture(params=[0.45, 0.5])
def q(request):
    return request.param


@pytest.fixture
def r(q):
    return lp.calibrate_bdt(lp.discount_factors_from_spot(SPOT, DT), DT, 0.15, q)


def state_dependent(seed=1):
    rng = np.random.default_rng(seed)
    H = np.full((N + 1, N + 1), np.nan)
    for i in range(N):
        H[i, : i + 1] = 0.01 + 0.04 * rng.random(i + 1)
    return cr.build_hazard_lattice(H, N)


def test_zero_hazard_is_default_free(r, q):
    h = cr.build_hazard_lattice(0.0, N)
    res = cr.price_defaultable_bond(r, h, DT, q, BOND)
    assert res.price == pytest.approx(res.info["default_free_price"], rel=1e-12)
    cds = cr.price_cds(r, h, DT, q, 0.01, 1.0, N, 0.4)
    assert cds.info["par_spread"] == pytest.approx(0.0, abs=1e-15)


def test_state_independent_matches_closed_forms(r, q):
    h = cr.build_hazard_lattice(np.linspace(0.01, 0.05, N), N)
    res = cr.price_defaultable_bond(r, h, DT, q, BOND)
    assert res.price == pytest.approx(res.info["price_from_curve"], rel=1e-11)
    cds = cr.price_cds(r, h, DT, q, 0.02, 1e6, N, 0.4)
    assert cds.info["par_spread"] == pytest.approx(cds.info["par_spread_from_curve"], rel=1e-11)
    par = cr.price_cds(r, h, DT, q, cds.info["par_spread"], 1e6, N, 0.4)
    assert par.price == pytest.approx(0.0, abs=1e-6)
    seller = cr.price_cds(r, h, DT, q, 0.02, 1e6, N, 0.4, protection_buyer=False)
    assert seller.price == pytest.approx(-cds.price)


def test_state_dependent_matches_arrow_debreu_and_enumeration(r, q):
    h = state_dependent()
    b = cr.DefaultableBond(100.0, 0.04, 5, 0.4)
    price = cr.price_defaultable_bond(r, h, DT, q, b).price
    Q0, D = cr.arrow_debreu_credit(r, h, DT, q)
    cpn = 100 * 0.04 * DT
    ad = sum(cpn * Q0[k].sum() for k in range(1, 6)) + 100 * Q0[5].sum() + 40 * D[1:6].sum()
    assert price == pytest.approx(ad, rel=1e-12)

    total = 0.0
    for path in itertools.product([0, 1], repeat=5):
        prob = np.prod([q if m else 1 - q for m in path])
        js = np.concatenate([[0], np.cumsum(path)])
        surv = disc = 1.0
        pv = 0.0
        for k in range(1, 6):
            disc /= 1 + r[k - 1, js[k - 1]] * DT
            hh = h[k - 1, js[k - 1]]
            pv += surv * hh * 40.0 * disc
            surv *= 1 - hh
            pv += surv * cpn * disc + (surv * 100.0 * disc if k == 5 else 0.0)
        total += prob * pv
    assert price == pytest.approx(total, rel=1e-12)


def test_zero_rate_par_spread_matches_constant_hazard_formula(q):
    rz = lp.build_multiplicative_lattice(1e-12, 1.0001, 1.0, N)
    h = cr.build_hazard_lattice(0.02, N)
    for R in (0.0, 0.4):
        par = cr.price_cds(rz, h, 1.0, q, 0.01, 1.0, N, R).info["par_spread"]
        assert par == pytest.approx((1 - R) * 0.02 / (1 - 0.01), rel=1e-6)


def test_input_validation(r, q):
    with pytest.raises(ValueError):
        cr.build_hazard_lattice(-0.1, N)
    with pytest.raises(ValueError):
        cr.build_hazard_lattice([0.01] * (N - 1), N)
    with pytest.raises(ValueError):
        cr.price_defaultable_bond(r, cr.build_hazard_lattice(0.01, N), DT, q, cr.DefaultableBond(100, 0.04, N, 1.5))


# ----------------------------------------------------------------------------------------
# Hazard calibration to market bond prices
# ----------------------------------------------------------------------------------------
BENCH_DT = 0.5
BENCH_P = 1.0 / (1.0 + 0.035 * BENCH_DT) ** np.arange(11)
BENCH_H = 0.012 + 0.0018 * np.arange(10)
BENCH_SURV = np.r_[1.0, np.cumprod(1.0 - BENCH_H)]
# Independently generated synthetic bonds with varying coupons and recoveries.
BENCH = [(c, T, R, cr.bond_price_from_curve(BENCH_P, BENCH_SURV,
          cr.DefaultableBond(100.0, c, T, R), BENCH_DT))
         for c, T, R in [(0.03, 2, 0.4), (0.045, 4, 0.35), (0.055, 6, 0.5),
                         (0.06, 8, 0.25), (0.07, 10, 0.45)]]


def benchmark_bonds():
    return [cr.MarketBond(100.0, c, T, R, p) for c, T, R, p in BENCH]


def test_calibration_smooth_second_difference_recovers_linear_curve():
    fit = cr.calibrate_hazards(BENCH_P, benchmark_bonds(), BENCH_DT, smooth=0.01, smooth_order=2)
    np.testing.assert_allclose(fit.hazards, BENCH_H, atol=1e-6)
    assert fit.sum_error < 1e-12 and fit.rank == 5 and fit.free_directions == 5


def test_calibration_bond_grid_is_unique_and_monotone():
    fit = cr.calibrate_hazards(BENCH_P, benchmark_bonds(), BENCH_DT, grid="bonds", monotone=True)
    assert fit.sum_error < 1e-12 and fit.free_directions == 0
    np.testing.assert_allclose(fit.hazards[:2], BENCH_H[0:2].mean(), atol=1e-4)
    assert np.all(np.diff(fit.hazards) >= -1e-12)


def test_monotone_constraint_binds_and_unconstrained_fit_is_not_monotone():
    free = cr.calibrate_hazards(BENCH_P, benchmark_bonds(), BENCH_DT)
    assert free.sum_error < 1e-12 and np.any(np.diff(free.hazards) < -1e-6)
    mono = cr.calibrate_hazards(BENCH_P, benchmark_bonds(), BENCH_DT, monotone=True)
    assert np.all(np.diff(mono.hazards) >= -1e-12) and mono.sum_error < 1e-12
    # a decreasing true curve cannot be fitted by a non-decreasing one
    h_true = np.linspace(0.04, 0.01, 10)
    surv = np.concatenate([[1.0], np.cumprod(1 - h_true)])
    bonds = [cr.MarketBond(100.0, c, T, R, cr.bond_price_from_curve(BENCH_P, surv, cr.DefaultableBond(100.0, c, T, R), BENCH_DT))
             for c, T, R, _ in BENCH]
    assert cr.calibrate_hazards(BENCH_P, bonds, BENCH_DT, monotone=True).sum_error > 1e-3
    assert cr.calibrate_hazards(BENCH_P, bonds, BENCH_DT).sum_error < 1e-12


def test_regularised_solution_does_not_depend_on_the_path():
    a = cr.calibrate_hazards(BENCH_P, benchmark_bonds(), BENCH_DT, smooth=0.05)
    b = cr.calibrate_hazards(BENCH_P, list(reversed(benchmark_bonds())), BENCH_DT, smooth=0.05)
    np.testing.assert_allclose(a.hazards, b.hazards, atol=1e-6)


def test_calibration_recovers_hazards_on_a_stochastic_rate_lattice(r, q):
    h_true = np.array([0.01, 0.01, 0.02, 0.02, 0.03, 0.03])
    h_lat = cr.build_hazard_lattice(np.concatenate([h_true, np.full(N - 6, 0.03)]), N)
    bonds = []
    for c, T, R in [(0.03, 2, 0.4), (0.04, 4, 0.3), (0.05, 6, 0.5)]:
        price = cr.price_defaultable_bond(r, h_lat, DT, q, cr.DefaultableBond(100.0, c, T, R)).price
        bonds.append(cr.MarketBond(100.0, c, T, R, price))
    fit = cr.calibrate_hazards(lp.zero_prices(r, DT, q), bonds, DT, grid="bonds")
    np.testing.assert_allclose(fit.hazards, h_true, atol=1e-8)
    # the calibrated curve, used in the lattice pricer, reprices every bond
    h_used = cr.build_hazard_lattice(cr.extend_hazards(fit.hazards, N), N)
    for b in bonds:
        assert cr.price_defaultable_bond(r, h_used, DT, q, b.as_bond()).price == pytest.approx(b.price, rel=1e-9)


def test_calibration_diagnostics_and_validation():
    two = benchmark_bonds()[:2]
    fit = cr.calibrate_hazards(BENCH_P, two, BENCH_DT)
    assert (fit.n_params, fit.rank, fit.free_directions) == (4, 2, 2)
    with pytest.raises(ValueError):
        cr.calibrate_hazards(BENCH_P, [], BENCH_DT)
    with pytest.raises(ValueError):
        cr.calibrate_hazards(BENCH_P, [cr.MarketBond(100, 0.05, 11, 0.4, 99.0)], BENCH_DT)
    with pytest.raises(ValueError):
        cr.calibrate_hazards(BENCH_P, [cr.MarketBond(100, 0.05, 4, 1.4, 99.0)], BENCH_DT)
    np.testing.assert_array_equal(cr.extend_hazards([0.01, 0.02], 4), [0.01, 0.02, 0.02, 0.02])
    with pytest.raises(ValueError):
        cr.extend_hazards([0.01, 0.02, 0.03], 2)
