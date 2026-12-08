import numpy as np
import pytest

from lattice_pricer import core as lp

DT = 0.5
N = 10
SPOT = 0.03 + 0.01 * (1 - np.exp(-DT * np.arange(1, N + 1) / 2))
BOND = lp.Bond(face=100.0, coupon_rate=0.04, maturity=N)


@pytest.fixture(params=[0.5, 0.6])
def q(request):
    return request.param


@pytest.fixture
def curve():
    return lp.discount_factors_from_spot(SPOT, DT)


@pytest.fixture
def lattice(curve, q):
    return lp.calibrate_bdt(curve, DT, sigma=0.15, q=q)


def test_calibration_reprices_zero_curve(curve, lattice, q):
    np.testing.assert_allclose(lp.zero_prices(lattice, DT, q), curve, atol=1e-10)


def test_implied_spot_roundtrip(curve):
    np.testing.assert_allclose(lp.implied_spot_rates(curve, DT), SPOT, atol=1e-12)


def test_bond_price_equals_discounted_cash_flows(curve, lattice, q):
    ex, cum = lp.bond_lattices(lattice, DT, q, BOND)
    cpn = BOND.face * BOND.coupon_rate * DT
    expected = cpn * curve[1:].sum() + BOND.face * curve[-1]
    assert ex[0, 0] == pytest.approx(expected, rel=1e-10)
    assert cum[0, 0] == pytest.approx(expected, rel=1e-10)


def test_european_put_call_parity(curve, lattice, q):
    T_O, K = 4, 98.0
    call = lp.price_bond_option(lattice, DT, q, BOND, K, T_O, "call").price
    put = lp.price_bond_option(lattice, DT, q, BOND, K, T_O, "put").price
    ex, _ = lp.bond_lattices(lattice, DT, q, BOND)
    pv_bond, _ = lp.rollback(lattice, DT, q, ex[T_O, : T_O + 1], T_O)
    assert call - put == pytest.approx(pv_bond[0, 0] - K * curve[T_O], abs=1e-9)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_american_at_least_european(lattice, q, kind):
    eu = lp.price_bond_option(lattice, DT, q, BOND, 100.0, 6, kind, "european").price
    am = lp.price_bond_option(lattice, DT, q, BOND, 100.0, 6, kind, "american").price
    assert am >= eu - 1e-12


def test_forward_price_formula_and_zero_value(curve, lattice, q):
    T_F = 5
    res = lp.price_bond_forward(lattice, DT, q, BOND, T_F)
    cpn = BOND.face * BOND.coupon_rate * DT
    b0 = cpn * curve[1:].sum() + BOND.face * curve[-1]
    expected = (b0 - cpn * curve[1 : T_F + 1].sum()) / curve[T_F]
    assert res.info["fair_forward_price"] == pytest.approx(expected, rel=1e-10)
    assert res.price == pytest.approx(0.0, abs=1e-9)


def test_futures_equal_forward_without_rate_risk(curve):
    r = lp.calibrate_bdt(curve, DT, sigma=0.0, q=0.5)
    fut = lp.price_bond_future(r, DT, 0.5, BOND, 5)
    assert fut.info["futures_minus_forward"] == pytest.approx(0.0, abs=1e-9)


def test_swap_is_worthless_at_par_rate(lattice, q):
    par = lp.price_swap(lattice, DT, q, 0.0, 1e6, N).info["par_swap_rate"]
    res = lp.price_swap(lattice, DT, q, par, 1e6, N)
    assert res.price == pytest.approx(0.0, abs=1e-6)


def test_payer_minus_receiver_swaption_is_forward_swap(curve, lattice, q):
    T_O, T_S, K, notional = 4, 10, 0.035, 1e6
    pay = lp.price_swaption(lattice, DT, q, K, notional, T_O, T_S, payer=True).price
    rec = lp.price_swaption(lattice, DT, q, K, notional, T_O, T_S, payer=False).price
    annuity = DT * curve[T_O + 1 : T_S + 1].sum()
    forward_swap = notional * ((curve[T_O] - curve[T_S]) - K * annuity)
    assert pay - rec == pytest.approx(forward_swap, abs=1e-6)


def test_american_swaption_at_least_european(lattice, q):
    eu = lp.price_swaption(lattice, DT, q, 0.035, 1e6, 4, 10, True, "european").price
    am = lp.price_swaption(lattice, DT, q, 0.035, 1e6, 4, 10, True, "american").price
    assert am >= eu - 1e-9


def test_negative_forward_rate_is_rejected():
    bad = np.array([1.0, 0.97, 0.98, 0.95])
    with pytest.raises(ValueError, match="negative forward"):
        lp.calibrate_bdt(bad, DT, 0.1)


def test_invalid_expiry_is_rejected(lattice, q):
    with pytest.raises(ValueError):
        lp.price_bond_option(lattice, DT, q, BOND, 100.0, N, "call")


def test_lattice_figure_has_one_marker_per_node_and_hover_values(lattice, q):
    from lattice_pricer.display import lattice_figure

    res = lp.price_bond_option(lattice, DT, q, BOND, 100.0, 5, "call", "american")
    fig = lattice_figure(res.lattice, res.horizon, DT, value_label="Option value", flags=res.exercise)
    nodes = fig.data[-1]
    assert len(nodes.x) == (5 + 1) * (5 + 2) // 2
    assert nodes.customdata[0][1] == pytest.approx(res.price)
    assert "Option value" in nodes.hovertemplate


def test_multiplicative_lattice_values_and_recombination():
    r0, u, d, n = 0.03, 1.1, 0.92, 6
    r = lp.build_multiplicative_lattice(r0, u, d, n)
    assert r[0, 0] == pytest.approx(r0)
    assert r[3, 2] == pytest.approx(r0 * u**2 * d)
    # up-then-down equals down-then-up (recombining)
    assert r[2, 1] == pytest.approx(r[1, 1] * d) == pytest.approx(r[1, 0] * u)
    assert np.isnan(r[n, 0])


def test_multiplicative_lattice_flat_when_no_movement():
    # u = d = 1 would be invalid (u must exceed d); a tiny spread approaches a flat curve
    r = lp.build_multiplicative_lattice(0.04, 1.0 + 1e-12, 1.0, 8)
    P = lp.zero_prices(r, 0.5, 0.5)
    np.testing.assert_allclose(P, (1 + 0.04 * 0.5) ** (-np.arange(9)), rtol=1e-9)


def test_multiplicative_lattice_rejects_bad_inputs():
    with pytest.raises(ValueError):
        lp.build_multiplicative_lattice(0.03, 0.9, 1.1, 5)
    with pytest.raises(ValueError):
        lp.build_multiplicative_lattice(-0.01, 1.1, 0.9, 5)


def test_bdt_with_flat_drift_matches_multiplicative_shape():
    # BDT: r_{i,j} = a_i exp(s(2j - i)); with u = e^s, d = e^-s this is r0 u^j d^(i-j) up to a_i
    s = 0.15 * np.sqrt(DT)
    r = lp.build_multiplicative_lattice(0.03, np.exp(s), np.exp(-s), 5)
    ratio = r[4, 1:5] / r[4, 0:4]
    np.testing.assert_allclose(ratio, np.exp(2 * s))


def test_display_has_no_negative_zero():
    from lattice_pricer.display import _cell

    assert _cell(-8e-15, 4, False) == "0.0000"
    assert _cell(-0.3592, 4, False) == "-0.3592"


def test_zero_coupon_bond_price_is_face_times_discount_factor(curve, lattice, q):
    zcb = lp.Bond(face=100.0, coupon_rate=0.0, maturity=7)
    res = lp.price_bond(lattice, DT, q, zcb)
    assert res.price == pytest.approx(100.0 * curve[7], rel=1e-10)
    assert res.info["pv_from_curve"] == pytest.approx(res.price, rel=1e-10)
    # yield equals the input spot rate for that maturity
    assert res.info["yield"] == pytest.approx(SPOT[6], abs=1e-9)


def test_coupon_bond_price_yield_and_lattice_columns(curve, lattice, q):
    res = lp.price_bond(lattice, DT, q, BOND, basis="cum")
    cpn = BOND.face * BOND.coupon_rate * DT
    assert res.price == pytest.approx(res.info["pv_from_curve"], rel=1e-10)
    np.testing.assert_allclose(res.lattice[N, : N + 1], BOND.face + cpn)
    ex = lp.price_bond(lattice, DT, q, BOND, basis="ex")
    np.testing.assert_allclose(ex.lattice[N, : N + 1], 0.0)
    assert ex.price == pytest.approx(res.price)
    # discounting the cash flows at the reported yield gives back the price
    y, k = res.info["yield"], np.arange(1, N + 1)
    cash = np.full(N, cpn); cash[-1] += BOND.face
    assert np.sum(cash * (1 + y * DT) ** (-k)) == pytest.approx(res.price, rel=1e-9)


def test_textbook_zero_coupon_bond_on_given_tree():
    r = lp.empty_lattice(3)
    r[0, 0] = 0.02
    r[1, :2] = [0.019, 0.023]
    r[2, :3] = [0.018, 0.021, 0.025]
    res = lp.price_bond(r, 1.0, 0.5, lp.Bond(100.0, 0.0, 3))
    assert res.price == pytest.approx(94.0259467, abs=1e-6)


def test_forward_price_lattice_consistency(lattice, q):
    T_F, K = 5, 97.0
    res = lp.price_bond_forward(lattice, DT, q, BOND, T_F, delivery_price=K)
    f = res.info["forward_price_lattice"]
    ex, _ = lp.bond_lattices(lattice, DT, q, BOND)
    assert f[0, 0] == pytest.approx(res.info["fair_forward_price"])
    np.testing.assert_allclose(f[T_F, : T_F + 1], ex[T_F, : T_F + 1])
    zcb, _ = lp.rollback(lattice, DT, q, np.ones(T_F + 1), T_F)
    for i in range(T_F + 1):
        np.testing.assert_allclose(res.lattice[i, : i + 1], zcb[i, : i + 1] * (f[i, : i + 1] - K), atol=1e-9)


def test_textbook_forward_price_lattice():
    r = lp.empty_lattice(3)
    r[0, 0] = 0.02
    r[1, :2] = [0.019, 0.023]
    r[2, :3] = [0.018, 0.021, 0.025]
    res = lp.price_bond_forward(r, 1.0, 0.5, lp.Bond(100.0, 0.0, 3), 2)
    f = res.info["forward_price_lattice"]
    assert f[0, 0] == pytest.approx(97.9201, abs=1e-4)
    assert f[1, 1] == pytest.approx(97.7521, abs=1e-4)
    assert f[1, 0] == pytest.approx(98.0875, abs=1e-4)


def test_caplet_and_floorlet_equal_options_on_one_period_zero(lattice, q):
    for reset in (1, 3, 6):
        cap = lp.price_caplet(lattice, DT, q, 0.03, 1e6, reset, "caplet")
        flo = lp.price_caplet(lattice, DT, q, 0.03, 1e6, reset, "floorlet")
        assert cap.price == pytest.approx(cap.info["equivalent_zcb_option"], rel=1e-10, abs=1e-9)
        assert flo.price == pytest.approx(flo.info["equivalent_zcb_option"], rel=1e-10, abs=1e-9)


def test_cap_minus_floor_equals_payer_swap(lattice, q):
    K, L, n = 0.035, 1e6, 8
    cap = sum(lp.price_caplet(lattice, DT, q, K, L, k, "caplet").price for k in range(1, n))
    flo = sum(lp.price_caplet(lattice, DT, q, K, L, k, "floorlet").price for k in range(1, n))
    # the period starting at t_0 has a deterministic payment L (r0 - K) dt / (1 + r0 dt)
    r0 = lattice[0, 0]
    first = L * DT * (r0 - K) / (1 + r0 * DT)
    swap = lp.price_swap(lattice, DT, q, K, L, n, payer=True).price
    assert cap - flo + first == pytest.approx(swap, rel=1e-9, abs=1e-6)


def test_caplet_limits_and_forward_rate(curve, lattice, q):
    deep_otm = lp.price_caplet(lattice, DT, q, 5.0, 1e6, 4, "caplet")
    assert deep_otm.price == pytest.approx(0.0, abs=1e-12)
    res = lp.price_caplet(lattice, DT, q, 0.03, 1e6, 4, "caplet")
    assert res.info["forward_rate"] == pytest.approx((curve[4] / curve[5] - 1) / DT, rel=1e-12)
    with pytest.raises(ValueError):
        lp.price_caplet(lattice, DT, q, 0.03, 1e6, N, "caplet")


def test_zero_coupon_cum_lattice_shows_face_value_at_maturity(lattice, q):
    zcb = lp.Bond(face=100.0, coupon_rate=0.0, maturity=4)
    cum = lp.price_bond(lattice, DT, q, zcb, basis="cum")
    ex = lp.price_bond(lattice, DT, q, zcb, basis="ex")
    np.testing.assert_allclose(cum.lattice[4, :5], 100.0)  # face value paid at maturity
    np.testing.assert_allclose(ex.lattice[4, :5], 0.0)  # value just after redemption
    np.testing.assert_allclose(cum.lattice[:4][~np.isnan(cum.lattice[:4])], ex.lattice[:4][~np.isnan(ex.lattice[:4])])


def test_constant_sigma_equals_flat_sigma_vector(curve, q):
    a = lp.calibrate_bdt(curve, DT, 0.15, q)
    b = lp.calibrate_bdt(curve, DT, np.full(N, 0.15), q)
    np.testing.assert_array_equal(a, b)
    # equivalent exponential parametrisation: r_ij = a_i e^{b j} with b = 2 sigma sqrt(dt)
    np.testing.assert_allclose(a[3, 1:4] / a[3, :3], np.exp(2 * 0.15 * np.sqrt(DT)), rtol=1e-12)


def test_short_rate_vol_term_structure_reprices_curve(curve, q):
    sig = np.linspace(0.10, 0.25, N)
    r = lp.calibrate_bdt(curve, DT, sig, q)
    np.testing.assert_allclose(lp.zero_prices(r, DT, q), curve, atol=1e-10)
    np.testing.assert_allclose(lp.short_rate_vols(r, DT), sig[1:], rtol=1e-10)


def test_yield_vol_calibration_matches_curve_and_vols(curve, q):
    yv = np.linspace(0.20, 0.12, N - 1)
    r = lp.calibrate_bdt_yield_vol(curve, yv, DT, q)
    np.testing.assert_allclose(lp.zero_prices(r, DT, q), curve, atol=1e-10)
    np.testing.assert_allclose(lp.yield_volatilities(r, DT, q), yv, atol=1e-10)


def test_yield_vol_calibration_with_flat_short_rate_vol_is_consistent(curve, q):
    # feeding back the yield vols of a constant-sigma lattice recovers that lattice
    base = lp.calibrate_bdt(curve, DT, 0.15, q)
    r = lp.calibrate_bdt_yield_vol(curve, lp.yield_volatilities(base, DT, q), DT, q)
    np.testing.assert_allclose(r[~np.isnan(r)], base[~np.isnan(base)], rtol=1e-8)


def test_yield_vol_calibration_input_errors(curve, q):
    with pytest.raises(ValueError):
        lp.calibrate_bdt_yield_vol(curve, [0.2] * 3, DT, q)
    with pytest.raises(ValueError):
        lp.calibrate_bdt_yield_vol(curve, [-0.1] * (N - 1), DT, q)


def test_forward_starting_swap(curve, q):
    r = lp.calibrate_bdt(curve, DT, 0.15, q)
    K, L, s, T = 0.045, 1e6, 1, N
    fwd = lp.price_swap(r, DT, q, K, L, T, payer=True, start=s)
    full = lp.price_swap(r, DT, q, K, L, T, payer=True)
    # same as the spot-starting swap minus the first (period 0 -> 1) payment
    first = L * (r[0, 0] - K) * DT / (1 + r[0, 0] * DT)
    assert fwd.price == pytest.approx(full.price - first, rel=1e-12)
    # curve identity: PV of floating leg = P(s) - P(T), fixed leg = K dt sum P
    P = lp.zero_prices(r, DT, q)
    assert fwd.price == pytest.approx(L * (P[s] - P[T] - K * DT * P[s + 1 : T + 1].sum()), rel=1e-10)
    # zero at the forward par rate; receiver is the negative
    par = fwd.info["par_swap_rate"]
    assert lp.price_swap(r, DT, q, par, L, T, True, start=s).price == pytest.approx(0.0, abs=1e-6)
    assert lp.price_swap(r, DT, q, K, L, T, False, start=s).price == pytest.approx(-fwd.price)
    # start=0 is the unchanged default
    assert lp.price_swap(r, DT, q, K, L, T, True, start=0).price == pytest.approx(full.price)
    with pytest.raises(ValueError):
        lp.price_swap(r, DT, q, K, L, T, True, start=T)
