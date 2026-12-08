"""Streamlit helpers shared by the dashboards (``app.py`` and ``credit_app.py``)."""
from __future__ import annotations

import numpy as np
import streamlit as st

from .display import compact_frame, lattice_figure, tree_frame


def persist_state(prefixes: tuple[str, ...]) -> None:
    """Keep widget values alive when their widget is not drawn in a run.

    Streamlit deletes the state of any widget that is not rendered, so without this the inputs of
    an instrument would reset to their defaults after visiting another instrument.  Re-assigning a
    key to itself at the top of every run stops that clean-up.
    """
    for key in list(st.session_state.keys()):
        if key.startswith(prefixes):
            st.session_state[key] = st.session_state[key]


def preset_curve(kind: str, level: float, n: int, dt: float) -> np.ndarray:
    """Default spot curve in % for periods 1..n."""
    t = dt * np.arange(1, n + 1)
    slope = 1.5 * (1.0 - np.exp(-t / 2.0))
    if kind == "Upward sloping":
        return level + slope
    if kind == "Inverted":
        return np.maximum(level - slope, 0.05)
    return np.full(n, level)


def num(container, label, min_value, max_value, value=None, step=None, *, key, **kw):
    """number_input whose default is stored in session state (not passed as ``value``).

    Passing a default *and* relying on persisted session state makes Streamlit log a warning; this
    helper initialises the state once and then lets the widget read it.
    """
    if value is not None and key not in st.session_state:
        st.session_state[key] = value
    return container.number_input(label, min_value, max_value, step=step, key=key, **kw)


def chk(container, label, value, *, key):
    """checkbox with the same default-in-session-state pattern as :func:`num`."""
    if key not in st.session_state:
        st.session_state[key] = value
    return container.checkbox(label, key=key)


def tgl(container, label, value, *, key):
    """toggle switch with the same default-in-session-state pattern as :func:`num`."""
    if key not in st.session_state:
        st.session_state[key] = value
    return container.toggle(label, key=key)


def clamp(key: str, lo: int, hi: int) -> None:
    """Keep a stored integer input inside [lo, hi] when its limits move (e.g. N was changed)."""
    if key in st.session_state:
        st.session_state[key] = int(min(max(st.session_state[key], lo), hi))


def default_once(key: str, value: float) -> None:
    """Initialise a stored input the first time only, so later edits are never overwritten."""
    if key not in st.session_state:
        st.session_state[key] = float(value)


def fmt(x: float, d: int = 5) -> str:
    """Format a number, turning floating-point noise such as -8e-15 into 0."""
    return f"{0.0 if abs(x) < 0.5 * 10 ** (-d) else x:,.{d}f}"


def show_lattice(M, T, dt, *, key, flags=None, decimals=5, scale=1.0, label="lattice", value_label="Value"):
    """Render a lattice as an interactive plot (default), tree or table, with a CSV download."""
    layout = st.radio(
        "Layout",
        ["Interactive plot", "Tree", "Table (rows = number of up-moves j)"],
        horizontal=True,
        key=f"layout_{key}",
    )
    M = M * scale
    if layout == "Interactive plot":
        fig = lattice_figure(M, T, dt, value_label=value_label, decimals=decimals, flags=flags)
        st.plotly_chart(fig, width="stretch", key=f"fig_{key}")
        st.caption("Hover over a node to see its value. Circles are coloured by value.")
    elif layout == "Tree":
        st.dataframe(tree_frame(M, T, dt, decimals, flags), hide_index=True, width="stretch")
    else:
        st.dataframe(compact_frame(M, T, dt, decimals, flags), width="stretch")
    csv = compact_frame(M, T, dt, decimals, flags).to_csv().encode()
    st.download_button("Download CSV", csv, f"{label}.csv", "text/csv", key=f"dl_{key}")
