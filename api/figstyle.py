"""Plotly figure styling for the web dashboard.

A line-for-line port of show() in dashboard/app.py, minus Streamlit: it restyles the figure the
same way, then returns plain JSON that react-plotly.js can draw. The Python chart functions in
dashboard/charts.py are reused untouched, so the web charts match the Streamlit ones.
"""
import base64
import json
import os

import numpy as np

CHART_LABELS = {
    "tenure_band": "Tenure Band", "risk_level": "Risk Level", "contract": "Contract Type",
    "internet_service": "Internet Service", "payment_method": "Payment Method",
    "tenure_months": "Tenure (Months)", "tenure": "Tenure (Months)",
    "monthly_charges": "Monthly Charges", "churn_probability": "Churn Probability",
    "churn_rate": "Churn Rate", "revenue_at_risk": "Revenue at Risk",
    "customer_id": "Customer ID", "tech_support": "Tech Support",
    "online_security": "Online Security", "count": "Count", "churn": "Churn",
    "probability": "Probability", "shap_value": "SHAP Value", "feature": "Feature",
    "value": "Value", "impact": "Impact",
}
SEM_COLORS = {"low": "#0D9488", "medium": "#D97706", "high": "#DC2626", "churned": "#DC2626",
              "churn": "#DC2626", "yes": "#DC2626", "active": "#0D9488", "retained": "#0D9488",
              "no": "#0D9488", "stayed": "#0D9488"}
CARTESIAN = {"scatter", "scattergl", "bar", "histogram", "histogram2d", "histogram2dcontour",
             "box", "violin", "heatmap", "contour", "waterfall", "ohlc", "candlestick"}
DTYPES = {"i1": "int8", "u1": "uint8", "i2": "int16", "u2": "uint16", "i4": "int32",
          "u4": "uint32", "f4": "float32", "f8": "float64", "i8": "int64", "u8": "uint64"}


def humanize(text):
    """tenure_band -> Tenure Band; leave already-human labels untouched."""
    if not isinstance(text, str) or not text:
        return text
    key = text.strip().lower()
    if key in CHART_LABELS:
        return CHART_LABELS[key]
    if "_" in text:
        return " ".join(w.capitalize() for w in text.split("_"))
    return text


# Streamlit's show() runs this whole polish inside try/except. With plotly 7.x, update_layout
# rejects itemwidth=24 (minimum is now 30) part-way through, so the layout-level styling before it
# (legend position, fonts, margins, colorway) lands but the rest (axes, trace colours, borders) is
# skipped. To look the same as the Streamlit app, we run the same code the same way, so the result
# follows whatever plotly version is installed. Set CHART_POLISH=1 to force the complete polish.
FULL_POLISH = os.getenv("CHART_POLISH", "").lower() in ("1", "true", "yes")


def polish_figure(fig, margin: dict | None = None, full: bool = False) -> None:
    """Warm Stone polish, same as show() in the Streamlit app. Raises like show()'s try block."""
    is_cart = any(getattr(t, "type", None) in CARTESIAN for t in fig.data)
    title = str(getattr(fig.layout.title, "text", None) or "")
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FAF9F6" if is_cart else "rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#111827", size=12),
        margin=margin if margin is not None else dict(l=10, r=28, t=54, b=46),
        title_font=dict(family="Plus Jakarta Sans, Inter, sans-serif", color="#111827",
                        size=12 if len(title) > 40 else 14),
        colorway=["#0D9488", "#D97706", "#DC2626", "#0F766E", "#B45309", "#B91C1C",
                  "#5EEAD4", "#FBBF24"],
        legend=dict(orientation="h", xanchor="center", x=0.5, y=-0.16, yanchor="top",
                    font=dict(color="#3F3F46", size=11), bgcolor="rgba(0,0,0,0)",
                    itemsizing="constant", itemwidth=30 if full else 24, borderwidth=0,
                    traceorder="normal"),
    )
    if is_cart:
        axis = dict(gridcolor="#E8E8EA", zerolinecolor="#E8E8EA", linecolor="#CBD5E1",
                    tickfont=dict(color="#3F3F46", size=11),
                    title_font=dict(color="#111827", size=12))
        fig.update_xaxes(**axis)
        fig.update_yaxes(**axis)
    for trace in fig.data:
        kind = getattr(trace, "type", None)
        if kind in ("treemap", "pie", "sunburst"):
            trace.marker.line.width = 2
            trace.marker.line.color = "#FFFFFF"
        else:
            color = SEM_COLORS.get((getattr(trace, "name", None) or "").strip().lower())
            if color:
                for target in (trace.marker, trace.line):
                    try:
                        target.color = color
                    except Exception:
                        pass
        if kind == "treemap":
            trace.pathbar.visible = False


def humanize_figure(fig) -> None:
    """tenure_band -> Tenure Band on axes, legend and trace names (always applied)."""
    for name in ("xaxis", "yaxis", "xaxis2", "yaxis2", "xaxis3", "yaxis3"):
        axis_obj = getattr(fig.layout, name, None)
        if axis_obj is not None and getattr(axis_obj.title, "text", None):
            axis_obj.title.text = humanize(axis_obj.title.text)
    if getattr(fig.layout.legend.title, "text", None):
        fig.layout.legend.title.text = humanize(fig.layout.legend.title.text)
    for trace in fig.data:
        name = getattr(trace, "name", None)
        if isinstance(name, str) and humanize(name) != name:
            trace.name = humanize(name)
        colorbar = getattr(getattr(trace, "marker", None), "colorbar", None)
        if colorbar is not None and getattr(colorbar.title, "text", None):
            colorbar.title.text = humanize(colorbar.title.text)


def _decode(node):
    """Plotly 6+ packs numeric arrays as {dtype, bdata}. Turn them back into plain lists so
    any plotly.js version can read the figure."""
    if isinstance(node, dict):
        if "bdata" in node and "dtype" in node:
            array = np.frombuffer(base64.b64decode(node["bdata"]), dtype=DTYPES[node["dtype"]])
            shape = node.get("shape")
            if shape:
                array = array.reshape([int(n) for n in str(shape).split(",")])
            return array.tolist()
        return {key: _decode(value) for key, value in node.items()}
    if isinstance(node, list):
        return [_decode(value) for value in node]
    return node


def to_plotly_json(fig, margin: dict | None = None, full: bool | None = None) -> dict:
    """Style the figure the way show() does in the Streamlit app and return a JSON-safe dict."""
    full = FULL_POLISH if full is None else full
    try:
        polish_figure(fig, margin, full)
    except Exception:
        pass                      # same as show(): keep whatever was applied before the failure
    try:
        humanize_figure(fig)
    except Exception:
        pass
    return _decode(json.loads(fig.to_json()))


def raw_plotly_json(fig) -> dict:
    """For charts the Streamlit app draws with st.plotly_chart directly (no show() polish)."""
    return _decode(json.loads(fig.to_json()))
