"""Helpers that turn lattice arrays into DataFrames for display."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _cell(value: float, decimals: int, star: bool) -> str:
    if value is None or not np.isfinite(value):
        return ""
    if abs(value) < 0.5 * 10 ** (-decimals):  # avoid "-0.0000" from floating-point noise
        value = 0.0
    return f"{value:.{decimals}f}" + (" *" if star else "")


def _columns(T: int, dt: float) -> list[str]:
    return [f"t={i} ({i * dt:.2f}y)" for i in range(T + 1)]


def tree_frame(M: np.ndarray, T: int, dt: float, decimals: int = 4, flags=None) -> pd.DataFrame:
    """Lattice drawn as a tree: up-moves go up, down-moves go down (rows = 2T+1)."""
    grid = np.full((2 * T + 1, T + 1), "", dtype=object)
    for i in range(T + 1):
        for j in range(i + 1):
            star = bool(flags[i, j]) if flags is not None else False
            grid[T + i - 2 * j, i] = _cell(float(M[i, j]), decimals, star)
    return pd.DataFrame(grid, columns=_columns(T, dt))


def compact_frame(M: np.ndarray, T: int, dt: float, decimals: int = 4, flags=None) -> pd.DataFrame:
    """Lattice as a table: columns = time step i, rows = number of up-moves j."""
    rows, index = [], []
    for j in range(T, -1, -1):
        row = []
        for i in range(T + 1):
            if j > i:
                row.append("")
            else:
                star = bool(flags[i, j]) if flags is not None else False
                row.append(_cell(float(M[i, j]), decimals, star))
        rows.append(row)
        index.append(f"j={j}")
    return pd.DataFrame(rows, index=index, columns=_columns(T, dt))


def lattice_figure(
    M: np.ndarray,
    T: int,
    dt: float,
    *,
    value_label: str = "Value",
    decimals: int = 4,
    flags=None,
    colorscale: str = "Viridis",
):
    """Interactive lattice: one circle per node, coloured by value, hover shows details.

    x-axis = time step ``i``; y-axis = net up-moves ``2j - i``.  Nodes in ``flags``
    (optimal early exercise) get a blue ring.
    """
    import plotly.graph_objects as go

    xs, ys, vals, js = [], [], [], []
    for i in range(T + 1):
        for j in range(i + 1):
            xs.append(i)
            ys.append(2 * j - i)
            vals.append(float(M[i, j]))
            js.append(j)

    edge_x, edge_y = [], []
    for i in range(T):
        for j in range(i + 1):
            for dj in (0, 1):
                edge_x += [i, i + 1, None]
                edge_y += [2 * j - i, 2 * (j + dj) - (i + 1), None]

    size = int(max(9, min(26, 340 / (T + 1))))
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            line=dict(color="rgba(140,140,160,0.35)", width=1),
            hoverinfo="skip",
            showlegend=False,
        )
    )

    if flags is not None:
        rx = [x for x, j, y in zip(xs, js, ys) if flags[x, j]]
        ry = [y for x, j, y in zip(xs, js, ys) if flags[x, j]]
        if rx:
            fig.add_trace(
                go.Scatter(
                    x=rx,
                    y=ry,
                    mode="markers",
                    marker=dict(symbol="circle-open", size=size + 9, line=dict(color="#1c83e1", width=2)),
                    name="Optimal exercise",
                    hoverinfo="skip",
                )
            )

    fig.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            mode="markers",
            marker=dict(
                size=size,
                color=vals,
                colorscale=colorscale,
                showscale=True,
                colorbar=dict(title=value_label),
                line=dict(width=0),
            ),
            customdata=np.column_stack([js, vals, np.array(xs) * dt]),
            hovertemplate=(
                "<b>" + value_label + ": %{customdata[1]:." + str(decimals) + "f}</b><br>"
                "step i = %{x} (t = %{customdata[2]:.2f}y)<br>"
                "up-moves j = %{customdata[0]}<br>"
                "net up-moves 2j − i = %{y}<extra></extra>"
            ),
            showlegend=False,
        )
    )
    fig.update_layout(
        xaxis=dict(title="step i", tickmode="linear", tick0=0, dtick=max(1, T // 15), showgrid=False, zeroline=False),
        yaxis=dict(title="net up-moves (2j − i)", showgrid=False, zeroline=False),
        margin=dict(l=10, r=10, t=10, b=10),
        height=460,
        hovermode="closest",
        legend=dict(orientation="h", y=1.08),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig
