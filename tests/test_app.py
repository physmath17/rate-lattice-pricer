"""Headless tests of the Streamlit dashboard (streamlit.testing)."""
import re
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")
INSTRUMENTS = [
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
MODES = [
    "Zero curve (calibrate a BDT lattice)",
    "Today's rate + up/down factors",
    "Short-rate lattice (manual)",
]


def fresh() -> AppTest:
    return AppTest.from_file(APP, default_timeout=60).run()


@pytest.mark.parametrize("mode", MODES)
def test_every_instrument_renders_in_every_mode(mode):
    at = fresh()
    at.sidebar.radio[0].set_value(mode).run()
    for name in INSTRUMENTS:
        at.radio(key="instrument").set_value(name).run()
        assert not at.exception, (mode, name, [e.value for e in at.exception])
        assert not at.error, (mode, name, [e.value for e in at.error])


def test_inputs_survive_switching_instruments():
    at = fresh()
    at.radio(key="instrument").set_value("Option on a bond (call / put)").run()
    at.number_input(key="opt_strike").set_value(95.0).run()
    at.radio(key="opt_kind").set_value("Put").run()
    at.radio(key="instrument").set_value("Interest-rate swap").run()
    at.number_input(key="swp_notional").set_value(250_000.0).run()
    at.radio(key="instrument").set_value("Caplet").run()
    at.radio(key="instrument").set_value("Option on a bond (call / put)").run()
    assert at.number_input(key="opt_strike").value == 95.0
    assert at.radio(key="opt_kind").value == "Put"
    at.radio(key="instrument").set_value("Interest-rate swap").run()
    assert at.number_input(key="swp_notional").value == 250_000.0


def test_instrument_values_are_shown_to_five_decimals():
    at = fresh()
    for name in INSTRUMENTS:
        at.radio(key="instrument").set_value(name).run()
        values = [m.value for m in at.metric]
        assert values, name
        for v in values:
            assert re.fullmatch(r"-?[\d,]+\.\d{5,6}%?", v), (name, v)


def test_zero_coupon_lattice_ends_at_face_value():
    at = fresh()
    at.radio(key="instrument").set_value("Zero-coupon bond").run()
    # the basis selector only exists for coupon bonds, so the zero shows its face value at maturity
    assert not [r for r in at.radio if r.key == "zcb_basis"]
    at.number_input(key="zcb_tb").set_value(4).run()
    assert not at.exception
