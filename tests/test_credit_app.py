"""Headless tests of the dashboards: the credit-risk app (``credit_app.py``) and the default-free app (``app.py``)."""
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app.py")
CREDIT_APP = str(ROOT / "credit_app.py")
CREDIT = ["Defaultable zero-coupon bond", "Defaultable coupon bond", "Credit default swap (CDS)"]
HZ_MODES = ["Constant per-period hazard", "Term structure h_i (state-independent)", "State-dependent lattice (manual)"]
CALIBRATED = "Calibrated to market bonds"


def fresh(source: str | None = None) -> AppTest:
    at = AppTest.from_file(CREDIT_APP, default_timeout=120).run()
    if source:
        at.radio(key="sb_hz_source").set_value(source).run()
    return at


def ok(at: AppTest) -> None:
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]


def metric(at: AppTest, label_start: str) -> str:
    return next(m.value for m in at.metric if m.label.startswith(label_start))


def test_default_free_app_has_no_credit_instruments():
    at = AppTest.from_file(APP, default_timeout=90).run()
    ok(at)
    options = at.radio(key="instrument").options
    assert len(options) == 9 and not any("efault" in o or "CDS" in o for o in options)


@pytest.mark.parametrize("mode", HZ_MODES)
def test_credit_instruments_render_in_every_manual_hazard_mode(mode):
    at = fresh()
    at.radio(key="sb_hz_mode").set_value(mode).run()
    for name in CREDIT:
        at.radio(key="instrument").set_value(name).run()
        ok(at)


def test_zero_hazard_recovers_default_free_results():
    at = fresh()
    at.number_input(key="sb_hz_level").set_value(0.0).run()
    at.radio(key="instrument").set_value("Defaultable coupon bond").run()
    ok(at)
    assert at.metric[0].value == at.metric[1].value  # defaultable price == default-free price
    assert metric(at, "PV of credit loss") == "0.00000"
    at.radio(key="instrument").set_value("Credit default swap (CDS)").run()
    assert metric(at, "Par spread") == "0.00000%"


def test_recovery_in_sidebar_changes_credit_prices():
    at = fresh()
    at.radio(key="instrument").set_value("Defaultable zero-coupon bond").run()
    low = at.metric[0].value
    at.number_input(key="sb_recovery").set_value(80.0).run()
    assert not at.exception and at.metric[0].value != low


def test_state_dependent_seed_with_y_equal_one_matches_constant_hazard():
    at = fresh()
    at.radio(key="instrument").set_value("Defaultable zero-coupon bond").run()
    constant = at.metric[0].value
    at.radio(key="sb_hz_mode").set_value("State-dependent lattice (manual)").run()
    at.number_input(key="sb_hz_y").set_value(1.0).run()
    assert at.metric[0].value == constant
    at.number_input(key="sb_hz_y").set_value(1.5).run()
    ok(at)
    assert at.metric[0].value != constant


def test_calibration_options_render_and_exact_fit_on_synthetic_example():
    at = fresh(CALIBRATED)
    ok(at)
    assert float(metric(at, "Sum Error")) < 1e-10  # synthetic prices are consistent with the lattice
    at.radio(key="cal_grid").set_value("Flat between bond maturities").run()
    ok(at)
    assert metric(at, "Free directions").startswith("0 of")
    at.checkbox(key="cal_mono").set_value(True).run()
    at.number_input(key="cal_lambda").set_value(0.01).run()
    at.radio(key="cal_order").set_value("Second differences (favours straight lines)").run()
    at.checkbox(key="cal_plots").set_value(False).run()
    ok(at)
    for name in CREDIT:  # the calibrated curve feeds the existing pricers
        at.radio(key="instrument").set_value(name).run()
        ok(at)


def test_synthetic_data_regularised_calibration():
    at = fresh(CALIBRATED)
    at.number_input(key="cal_lambda").set_value(0.01).run()
    at.radio(key="cal_order").set_value("Second differences (favours straight lines)").run()
    ok(at)
    assert float(metric(at, "Sum Error")) < 1e-6


def test_forward_starting_swap_in_default_free_app():
    at = AppTest.from_file(APP, default_timeout=90).run()
    at.radio(key="instrument").set_value("Interest-rate swap").run()
    spot_start = at.metric[0].value
    at.number_input(key="swp_start").set_value(1).run()
    ok(at)
    assert at.metric[0].value != spot_start
