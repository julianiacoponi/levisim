"""
Shared Plotly styling, theme-neutral defaults, and compact serialisation for levisim docs.

Every interactive figure in docs/ uses these helpers so that:
- panels are stacked vertically for narrow desktop (740 px) and mobile (380 px) columns;
- backgrounds are transparent and colours read cleanly on both Furo light and Furo dark themes;
- monochrome "ink" traces carry ``meta={'ink': True}`` so ``plotly_furo_theme.js`` flips them
  between dark charcoal (light mode) and light grey (dark mode);
- numeric arrays are downcast to ``float32`` (and dense time-domain traces envelope-decimated)
  so every HTML fragment stays well under 150 KB.
"""
from __future__ import annotations

import numpy as np

# Mid-luminance accessible palette that reads cleanly on both #ffffff and #131416 (Furo dark).
COLOURS = {
    'blue': '#2563eb',
    'purple': '#9333ea',
    'red': '#dc2626',
    'orange': '#ea580c',
    'teal': '#0d9488',
    'grey': '#64748b',
    'green': '#16a34a',
    'magenta': '#db2777',
    'ink': '#111827',
}

LIGHT_INK = '#111827'
LIGHT_GRID = 'rgba(17, 24, 39, 0.08)'


def rgb_hex(rgba) -> str:
    """'#rrggbb' of a matplotlib RGBA tuple (for passing colormap colours to Plotly)."""
    return '#' + ''.join(f'{int(round(255 * c)):02x}' for c in rgba[:3])


def rgba_str(hex_colour: str, alpha: float) -> str:
    """Convert '#rrggbb' + alpha into an 'rgba(r,g,b,a)' string."""
    h = hex_colour.lstrip('#')
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f'rgba({r},{g},{b},{alpha:.3g})'


def colormap_to_plotly(name: str, n: int = 11) -> list:
    """A Plotly colorscale sampled from a matplotlib colormap, so static and interactive match."""
    import matplotlib
    cmap = matplotlib.colormaps[name]
    return [[float(x), rgb_hex(cmap(x))] for x in np.linspace(0, 1, n)]


def plotly_axes_style() -> dict:
    """Plotly axis settings echoing levisim's xmgrace style, ready for Furo theme sync."""
    return dict(
        showline=True,
        linecolor=LIGHT_INK,
        linewidth=1.3,
        mirror='ticks',
        ticks='inside',
        ticklen=6,
        tickwidth=1.1,
        tickcolor=LIGHT_INK,
        showgrid=True,
        gridcolor=LIGHT_GRID,
        gridwidth=1,
        zeroline=False,
    )


def stacked_panels(
    rows: int = 2,
    row_heights=None,
    shared_xaxes: bool = False,
    vertical_spacing: float | None = None,
    subplot_titles=None,
):
    """
    Panels stacked one above the other, each spanning the full width of the docs column.

    The docs column is ~740 px wide (and ~380 px on mobile), which is too narrow for side-by-side
    panels. Stacked panels give every plot full horizontal room and leave the right margin free
    for ``panel_colorbar`` and the vertical modebar.
    """
    from plotly.subplots import make_subplots

    if vertical_spacing is None:
        if shared_xaxes:
            vertical_spacing = 0.07
        elif rows == 2:
            vertical_spacing = 0.16
        else:
            vertical_spacing = 0.11
    return make_subplots(
        rows=rows,
        cols=1,
        row_heights=row_heights,
        shared_xaxes=shared_xaxes,
        vertical_spacing=vertical_spacing,
        subplot_titles=subplot_titles,
    )


def panel_colorbar(fig, title: str, row: int | None = None, **kwargs) -> dict:
    """
    Colourbar settings placed in the right margin alongside ``row`` (or the full figure).
    """
    if row is None:
        bottom, top = 0.0, 1.0
    else:
        bottom, top = fig.layout['yaxis' if row == 1 else f'yaxis{row}'].domain
    return dict(
        title=dict(text=title, side='right'),
        x=1.02,
        xanchor='left',
        y=(bottom + top) / 2,
        yanchor='middle',
        len=top - bottom,
        lenmode='fraction',
        thickness=14,
        outlinewidth=0,
        **kwargs,
    )


def add_panel_titles(fig, titles: list[str] | tuple[str, ...]) -> None:
    """Add clean left-aligned panel headers above each stacked row without colliding with axes."""
    for idx, text in enumerate(titles, start=1):
        if not text:
            continue
        xref = 'x domain' if idx == 1 else f'x{idx} domain'
        yref = 'y domain' if idx == 1 else f'y{idx} domain'
        fig.add_annotation(
            text=f'<b>{text}</b>',
            xref=xref,
            yref=yref,
            x=0.0,
            y=1.015,
            xanchor='left',
            yanchor='bottom',
            showarrow=False,
            font=dict(size=13),
        )


def add_log_baseline_fill(
    fig,
    x,
    y,
    y_floor: float,
    fillcolor: str,
    *,
    row: int = 1,
    col: int = 1,
    **scatter_kwargs,
) -> None:
    """
    Safe shaded area under a curve on a log y-axis (replaces broken ``fill='tozeroy'``).

    Emits a 2-point invisible baseline at ``y_floor`` followed by the curve with ``fill='tonexty'``,
    avoiding Plotly's undefined ``log10(0)`` behaviour while adding only 16 bytes.
    """
    import plotly.graph_objects as go

    x_arr = np.asarray(x)
    base_trace = go.Scatter(
        x=[float(x_arr[0]), float(x_arr[-1])],
        y=[float(y_floor), float(y_floor)],
        mode='lines',
        line=dict(width=0),
        showlegend=False,
        hoverinfo='skip',
    )
    scatter_kwargs.setdefault('fill', 'tonexty')
    scatter_kwargs.setdefault('fillcolor', fillcolor)
    main_trace = go.Scatter(x=x, y=y, **scatter_kwargs)
    if getattr(fig, '_grid_ref', None) is not None:
        fig.add_trace(base_trace, row=row, col=col)
        fig.add_trace(main_trace, row=row, col=col)
    else:
        fig.add_trace(base_trace)
        fig.add_trace(main_trace)


def add_log_linear_toggle(
    fig,
    rows: tuple[int, ...] = (1,),
    *,
    log_ranges: dict[int, list[float]] | None = None,
    linear_ranges: dict[int, list[float]] | None = None,
    y: float | None = None,
) -> None:
    """Add a compact Log / Linear y-axis toggle button for the specified stacked panel row(s)."""
    log_relayout = {}
    lin_relayout = {}
    for row in rows:
        key = 'yaxis' if row == 1 else f'yaxis{row}'
        log_relayout[f'{key}.type'] = 'log'
        lin_relayout[f'{key}.type'] = 'linear'
        if log_ranges and row in log_ranges:
            log_relayout[f'{key}.range'] = log_ranges[row]
            log_relayout[f'{key}.autorange'] = False
        else:
            log_relayout[f'{key}.autorange'] = True
        if linear_ranges and row in linear_ranges:
            lin_relayout[f'{key}.range'] = linear_ranges[row]
            lin_relayout[f'{key}.autorange'] = False
        else:
            lin_relayout[f'{key}.autorange'] = True

    if y is None:
        first_row = rows[0]
        domain = fig.layout['yaxis' if first_row == 1 else f'yaxis{first_row}'].domain
        y = float(domain[1]) + 0.008 if domain is not None else 1.008

    existing = list(fig.layout.updatemenus) if fig.layout.updatemenus else []
    existing.append(
        dict(
            type='buttons',
            direction='right',
            active=0,
            x=1.0,
            xanchor='right',
            y=y,
            yanchor='bottom',
            pad=dict(t=0, b=2, l=0, r=0),
            font=dict(size=11),
            bgcolor='rgba(148,163,184,0.16)',
            bordercolor='rgba(148,163,184,0.45)',
            borderwidth=1,
            buttons=[
                dict(label='Log y', method='relayout', args=[log_relayout]),
                dict(label='Linear y', method='relayout', args=[lin_relayout]),
            ],
        )
    )
    fig.update_layout(updatemenus=existing)


def decimate_envelope(x, y, max_bins: int = 900) -> tuple[np.ndarray, np.ndarray]:
    """
    Min-max bin envelope decimation for dense 1D traces (> 2 * max_bins points).

    Preserves exact local extrema in every bin so oscillations and narrow peaks remain visually
    identical while keeping HTML payloads small and pan/zoom responsive.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = len(x)
    if n <= 2 * max_bins:
        return x, y
    edges = np.linspace(0, n, max_bins + 1, dtype=int)
    out_x = []
    out_y = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi <= lo:
            continue
        seg_y = y[lo:hi]
        finite = np.isfinite(seg_y)
        if not np.any(finite):
            out_x.append(x[lo])
            out_y.append(np.nan)
            continue
        seg_y_f = np.where(finite, seg_y, np.inf)
        i_min = lo + int(np.argmin(seg_y_f))
        seg_y_f2 = np.where(finite, seg_y, -np.inf)
        i_max = lo + int(np.argmax(seg_y_f2))
        if i_min <= i_max:
            out_x.extend((x[i_min], x[i_max]))
            out_y.extend((y[i_min], y[i_max]))
        else:
            out_x.extend((x[i_max], x[i_min]))
            out_y.extend((y[i_max], y[i_min]))
    return np.asarray(out_x), np.asarray(out_y)


def _to_float32_if_numeric(arr):
    if arr is None:
        return None
    if isinstance(arr, np.ndarray):
        if np.issubdtype(arr.dtype, np.floating) and arr.dtype != np.float32:
            return arr.astype(np.float32)
        return arr
    if isinstance(arr, (list, tuple)) and len(arr) > 16:
        try:
            a = np.asarray(arr)
            if np.issubdtype(a.dtype, np.floating):
                return a.astype(np.float32)
        except (TypeError, ValueError):
            pass
    return arr


def compact_figure(fig, *, max_points: int = 1600, envelope_bins: int = 600):
    """
    Downcast float64 trace arrays to float32 and envelope-decimate ultra-dense line traces.

    Cuts Plotly HTML fragment sizes by ~50-80% with zero visual loss.
    """
    for trace in fig.data:
        if trace.type in ('scatter', 'scattergl'):
            x = trace.x
            y = trace.y
            mode = trace.mode or 'lines'
            if (
                x is not None
                and y is not None
                and 'lines' in mode
                and 'markers' not in mode
                and trace.customdata is None
                and len(x) > max_points
            ):
                x, y = decimate_envelope(x, y, max_bins=envelope_bins)
            if x is not None:
                trace.x = _to_float32_if_numeric(x)
            if y is not None:
                trace.y = _to_float32_if_numeric(y)
            if trace.customdata is not None:
                trace.customdata = _to_float32_if_numeric(trace.customdata)
        elif trace.type in ('heatmap', 'contour'):
            for attr in ('x', 'y', 'z', 'customdata'):
                val = getattr(trace, attr, None)
                if val is not None:
                    setattr(trace, attr, _to_float32_if_numeric(val))
    return fig


def plotly_layout(fig, height: int = 480, legend_title: str | None = None, *, legend_y: float = 1.04):
    """
    Common theme-neutral Plotly layout: transparent backgrounds, Arial, horizontal top legend,
    vertical modebar, and ``automargin=True`` on every axis.
    """
    has_legend = any(
        trace.showlegend is not False and trace.type in ('scatter', 'scattergl', 'bar')
        for trace in fig.data
    )
    has_colorbar = any(
        (getattr(trace, 'colorbar', None) is not None and getattr(trace.colorbar, 'title', None) is not None)
        or (
            getattr(trace, 'marker', None) is not None
            and getattr(trace.marker, 'colorbar', None) is not None
            and getattr(trace.marker.colorbar, 'title', None) is not None
        )
        for trace in fig.data
    )

    fig.update_layout(
        template='none',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        height=height,
        font=dict(family='Arial, Helvetica, sans-serif', size=13, color=LIGHT_INK),
        margin=dict(l=20, r=52 if (has_legend or has_colorbar) else 24, t=42, b=24),
        hovermode='closest',
        hoverlabel=dict(
            bgcolor='#ffffff',
            bordercolor='#94a3b8',
            font=dict(color=LIGHT_INK, size=12),
        ),
        legend=dict(
            orientation='h',
            x=0,
            xanchor='left',
            y=legend_y,
            yanchor='bottom',
            bgcolor='rgba(0,0,0,0)',
            borderwidth=0,
            font=dict(size=12),
            tracegroupgap=4,
            title=dict(text=legend_title, side='top') if legend_title else None,
        ),
    )
    if has_legend or has_colorbar:
        fig.update_layout(modebar=dict(orientation='v', bgcolor='rgba(0,0,0,0)'))
    else:
        fig.update_layout(modebar=dict(bgcolor='rgba(0,0,0,0)'))

    fig.update_xaxes(automargin=True, title_standoff=8, **plotly_axes_style())
    fig.update_yaxes(automargin=True, title_standoff=8, **plotly_axes_style())
    return fig
