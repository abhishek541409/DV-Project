"""Plotly visualization builders for the Space Tech & Satellite Dashboard."""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

PALETTE = {
    "cyan": "#38BDF8",
    "emerald": "#34D399",
    "amber": "#FBBF24",
    "coral": "#FB7185",
    "violet": "#A78BFA",
    "slate": "#94A3B8",
    "grid": "rgba(148, 163, 184, 0.14)",
    "paper": "rgba(0,0,0,0)",
    "plot": "rgba(15, 23, 42, 0.45)",
}

OUTCOME_COLORS = {
    "Success": PALETTE["emerald"],
    "Partial Failure": PALETTE["amber"],
    "Failure": PALETTE["coral"],
}

SECTOR_COLORS = {
    "Public": PALETTE["cyan"],
    "Private": PALETTE["violet"],
}

RISK_COLORS = {
    "Low": PALETTE["emerald"],
    "Medium": PALETTE["amber"],
    "High": PALETTE["coral"],
    "Nominal": PALETTE["emerald"],
    "Watch": PALETTE["amber"],
    "Critical": PALETTE["coral"],
}


def _apply_theme(fig: go.Figure, title: str = "", height: int = 380) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#F1F5F9")),
        height=height,
        margin=dict(l=24, r=20, t=48 if title else 24, b=24),
        paper_bgcolor=PALETTE["paper"],
        plot_bgcolor=PALETTE["plot"],
        font=dict(color="#E2E8F0", size=12),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(0,0,0,0)",
        ),
    )
    fig.update_xaxes(gridcolor=PALETTE["grid"], zeroline=False)
    fig.update_yaxes(gridcolor=PALETTE["grid"], zeroline=False)
    return fig


def chart_telemetry(telemetry_df: pd.DataFrame, sat_name: str) -> go.Figure:
    """1. Multi-panel satellite telemetry (battery, orbit stability, temperature) with anomaly markers."""
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        subplot_titles=("Battery State of Charge (%)", "Orbit Stability Index (%)", "Internal Temperature (°C)"),
    )
    anomalies = telemetry_df[telemetry_df["anomaly_flag"]]

    series_specs = [
        (1, "battery_pct", PALETTE["emerald"], "Battery %", 65.0, "Min Threshold (65%)"),
        (2, "orbit_stability", PALETTE["cyan"], "Orbit Stability %", 82.0, "Min Stability (82%)"),
        (3, "temperature_c", PALETTE["amber"], "Temp °C", 42.0, "Thermal Warn (42°C)"),
    ]
    for row_idx, col, color, label, thresh, thresh_label in series_specs:
        fig.add_trace(
            go.Scatter(
                x=telemetry_df["timestamp"],
                y=telemetry_df[col],
                mode="lines",
                name=label,
                line=dict(color=color, width=2),
            ),
            row=row_idx,
            col=1,
        )
        fig.add_hline(
            y=thresh,
            line_dash="dot",
            line_color="rgba(251, 113, 133, 0.65)",
            annotation_text=thresh_label,
            annotation_font_size=10,
            row=row_idx,
            col=1,
        )
        if not anomalies.empty:
            fig.add_trace(
                go.Scatter(
                    x=anomalies["timestamp"],
                    y=anomalies[col],
                    mode="markers",
                    name="Detected Anomaly" if row_idx == 1 else None,
                    showlegend=(row_idx == 1),
                    marker=dict(color=PALETTE["coral"], size=8, symbol="diamond"),
                ),
                row=row_idx,
                col=1,
            )

    fig = _apply_theme(fig, f"Live Telemetry Stream — {sat_name}", height=540)
    return fig


def chart_anomaly_timeline(telemetry_df: pd.DataFrame) -> go.Figure:
    """7a. IsolationForest anomaly score over time."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=telemetry_df["timestamp"],
            y=telemetry_df["anomaly_score"],
            mode="lines",
            fill="tozeroy",
            fillcolor="rgba(167, 139, 250, 0.20)",
            line=dict(color=PALETTE["violet"], width=2),
            name="Anomaly Score",
        )
    )
    fig.add_hline(y=72, line_dash="dash", line_color=PALETTE["coral"], annotation_text="Alert Threshold (72)")
    return _apply_theme(fig, "Predicted Anomaly Risk Score (Isolation Forest)", height=340)


def chart_subsystem_risks(anomaly_df: pd.DataFrame) -> go.Figure:
    """7b. Average & peak anomaly probability by satellite subsystem."""
    agg = (
        anomaly_df.groupby("subsystem", as_index=False)
        .agg(mean_prob=("predicted_prob_pct", "mean"), max_prob=("predicted_prob_pct", "max"))
        .sort_values("mean_prob", ascending=True)
    )
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=agg["subsystem"],
            x=agg["mean_prob"],
            orientation="h",
            name="Mean Risk %",
            marker_color=PALETTE["cyan"],
        )
    )
    fig.add_trace(
        go.Scatter(
            y=agg["subsystem"],
            x=agg["max_prob"],
            mode="markers",
            name="Peak Fleet Risk %",
            marker=dict(color=PALETTE["coral"], size=10, symbol="diamond"),
        )
    )
    fig.update_xaxes(title="Predicted Failure Probability (%)")
    return _apply_theme(fig, "Subsystem Anomaly Risk Profile", height=340)


def chart_mission_trends(missions_df: pd.DataFrame) -> go.Figure:
    """2. Mission success vs failure counts and rolling success rate by year."""
    yearly = (
        missions_df.groupby(["year", "outcome"], as_index=False)
        .size()
        .pivot(index="year", columns="outcome", values="size")
        .fillna(0)
    )
    for col in ["Success", "Partial Failure", "Failure"]:
        if col not in yearly.columns:
            yearly[col] = 0
    yearly["Total"] = yearly["Success"] + yearly["Partial Failure"] + yearly["Failure"]
    yearly["Success Rate %"] = (yearly["Success"] / yearly["Total"].replace(0, np.nan) * 100.0).round(1)
    yearly = yearly.reset_index()

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    for outcome in ["Success", "Partial Failure", "Failure"]:
        fig.add_trace(
            go.Bar(
                x=yearly["year"],
                y=yearly[outcome],
                name=outcome,
                marker_color=OUTCOME_COLORS[outcome],
            ),
            secondary_y=False,
        )
    fig.add_trace(
        go.Scatter(
            x=yearly["year"],
            y=yearly["Success Rate %"],
            mode="lines+markers",
            name="Success Rate (%)",
            line=dict(color="#F8FAFC", width=2.5),
            marker=dict(size=6),
        ),
        secondary_y=True,
    )
    fig.update_layout(barmode="stack")
    fig.update_yaxes(title_text="Mission Count", secondary_y=False)
    fig.update_yaxes(title_text="Success Rate (%)", range=[50, 102], secondary_y=True, showgrid=False)
    return _apply_theme(fig, "Annual Mission Outcomes & Success Rate Trend", height=390)


def chart_country_comparison(missions_df: pd.DataFrame) -> go.Figure:
    """4. Compare satellite launches and success rates by country."""
    agg = (
        missions_df.groupby("country", as_index=False)
        .agg(
            total_launches=("mission_id", "count"),
            success_rate=("is_success", lambda s: round(s.mean() * 100.0, 1)),
            avg_cost=("cost_musd", "mean"),
        )
        .sort_values("total_launches", ascending=True)
    )
    fig = px.bar(
        agg,
        y="country",
        x="total_launches",
        color="success_rate",
        orientation="h",
        text="total_launches",
        color_continuous_scale=[[0.0, PALETTE["coral"]], [0.5, PALETTE["amber"]], [1.0, PALETTE["emerald"]]],
        labels={"total_launches": "Total Launches", "country": "", "success_rate": "Success %"},
    )
    fig.update_traces(textposition="outside")
    return _apply_theme(fig, "Launches & Success Rate by Country", height=390)


def chart_cost_vs_outcome(missions_df: pd.DataFrame) -> go.Figure:
    """5. Track mission cost vs outcome across payload mass and orbit."""
    fig = px.scatter(
        missions_df,
        x="cost_musd",
        y="payload_kg",
        color="outcome",
        symbol="sector",
        color_discrete_map=OUTCOME_COLORS,
        opacity=0.78,
        hover_data=["mission_id", "country", "orbit", "mission_type", "year"],
        labels={"cost_musd": "Mission Cost ($M USD)", "payload_kg": "Payload Mass (kg)"},
    )
    return _apply_theme(fig, "Mission Cost vs Payload & Outcome", height=390)


def chart_public_vs_private(missions_df: pd.DataFrame) -> go.Figure:
    """8. Compare Public vs Private sector mission volume and average cost."""
    yearly = (
        missions_df.groupby(["year", "sector"], as_index=False)
        .agg(launches=("mission_id", "count"), avg_cost=("cost_musd", "mean"))
    )
    fig = px.area(
        yearly,
        x="year",
        y="launches",
        color="sector",
        color_discrete_map=SECTOR_COLORS,
        labels={"launches": "Annual Missions", "year": "Year"},
    )
    return _apply_theme(fig, "Public vs Private Sector Launch Cadence", height=390)


def chart_environmental_trends(env_df: pd.DataFrame, metric_col: str, metric_label: str) -> go.Figure:
    """3. Monitor climate & environmental impacts via Earth-observation satellite data."""
    fig = px.line(
        env_df,
        x="date",
        y=metric_col,
        color="region",
        labels={"date": "Observation Month", metric_col: metric_label, "region": "Region"},
    )
    return _apply_theme(fig, f"Satellite Earth Observation — {metric_label}", height=400)


def chart_imagery_sequence(labels: List[str], frames: List[np.ndarray], colorscale: str) -> go.Figure:
    """6a. Display observed + forecasted spatiotemporal satellite image frames."""
    fig = make_subplots(rows=1, cols=len(frames), subplot_titles=labels, horizontal_spacing=0.025)
    for idx, frame in enumerate(frames, start=1):
        fig.add_trace(
            go.Heatmap(
                z=frame,
                colorscale=colorscale,
                showscale=(idx == len(frames)),
                zmin=0.0,
                zmax=1.0,
            ),
            row=1,
            col=idx,
        )
        fig.update_xaxes(showticklabels=False, showgrid=False, row=1, col=idx)
        fig.update_yaxes(showticklabels=False, showgrid=False, row=1, col=idx)

    fig = _apply_theme(fig, "Observed (T-3..T0) → Forecasted (T+1..T+3) Satellite Raster Sequence", height=290)
    fig.update_annotations(font_size=11)
    return fig


def chart_imagery_forecast_curve(metrics_df: pd.DataFrame) -> go.Figure:
    """6b. Plot extracted index trajectory from satellite imagery with forecast confidence band."""
    obs = metrics_df[metrics_df["kind"] == "Observed"]
    fcst = metrics_df[metrics_df["kind"] == "Forecast"]
    bridge = pd.concat([obs.tail(1), fcst])
    metric_name = metrics_df["metric_name"].iloc[0]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=obs["step"],
            y=obs["value"],
            mode="lines+markers",
            name="Observed",
            line=dict(color=PALETTE["cyan"], width=2.5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=bridge["step"],
            y=bridge["value"],
            mode="lines+markers",
            name="Forecast",
            line=dict(color=PALETTE["amber"], width=2.5, dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=list(fcst["step"]) + list(fcst["step"][::-1]),
            y=list(fcst["ci_upper"]) + list(fcst["ci_lower"][::-1]),
            fill="toself",
            fillcolor="rgba(251, 191, 36, 0.18)",
            line=dict(color="rgba(0,0,0,0)"),
            name="90% Forecast CI",
        )
    )
    fig.update_yaxes(title_text=metric_name)
    return _apply_theme(fig, f"Predicted {metric_name} Trajectory", height=320)


def chart_debris_distribution(debris_df: pd.DataFrame) -> go.Figure:
    """9. Orbital debris altitude vs inclination & conjunction risk scatter."""
    fig = px.scatter(
        debris_df,
        x="altitude_km",
        y="inclination_deg",
        color="risk_level",
        size="rcs_m2",
        size_max=18,
        color_discrete_map=RISK_COLORS,
        hover_data=["debris_id", "source_event", "orbit_regime", "miss_distance_km", "conjunction_prob"],
        labels={"altitude_km": "Altitude (km)", "inclination_deg": "Inclination (°)", "risk_level": "Conjunction Risk"},
    )
    return _apply_theme(fig, "Tracked Orbital Debris Shells (Altitude vs Inclination)", height=410)


def chart_debris_sources(debris_df: pd.DataFrame) -> go.Figure:
    """9b. Debris count by fragmentation source event."""
    agg = debris_df.groupby(["source_event", "risk_level"], as_index=False).size()
    fig = px.bar(
        agg,
        y="source_event",
        x="size",
        color="risk_level",
        orientation="h",
        color_discrete_map=RISK_COLORS,
        labels={"size": "Tracked Fragments", "source_event": ""},
    )
    fig.update_layout(barmode="stack")
    return _apply_theme(fig, "Debris Catalog by Breakup Source", height=410)


def chart_lifespan_timeline(sat_plan_df: pd.DataFrame) -> go.Figure:
    """10a. Satellite operational lifespan vs projected end-of-life (EOL)."""
    df = sat_plan_df.sort_values("projected_eol_year").copy()
    fig = go.Figure()
    for status, color in RISK_COLORS.items():
        if status not in ("Nominal", "Watch", "Critical"):
            continue
        sub = df[df["status"] == status]
        if sub.empty:
            continue
        fig.add_trace(
            go.Bar(
                y=sub["name"],
                x=sub["projected_eol_year"] - sub["launch_year"],
                base=sub["launch_year"],
                orientation="h",
                name=status,
                marker_color=color,
                customdata=np.stack([sub["projected_eol_year"], sub["rul_years"], sub["battery_health_pct"]], axis=-1),
                hovertemplate=(
                    "<b>%{y}</b><br>Launch: %{base}<br>Projected EOL: %{customdata[0]}"
                    "<br>Remaining Life: %{customdata[1]} yrs<br>Battery: %{customdata[2]}%<extra></extra>"
                ),
            )
        )
    fig.add_vline(x=2026, line_dash="dash", line_color="#F8FAFC", annotation_text="Current (2026)")
    fig.update_xaxes(title="Year", range=[2016, 2040])
    return _apply_theme(fig, "Satellite Fleet Lifespan & Projected EOL Window", height=520)


def chart_replacement_capex(annual_df: pd.DataFrame) -> go.Figure:
    """10b. Annual replacement count and projected CAPEX by sector."""
    df = annual_df.copy()
    df["bar_label"] = df["satellites_to_replace"].apply(lambda v: f"{int(v)} sat" if v > 0 else "")
    fig = px.bar(
        df,
        x="year",
        y="estimated_capex_musd",
        color="sector",
        text="bar_label",
        color_discrete_map=SECTOR_COLORS,
        labels={"year": "Replacement Year", "estimated_capex_musd": "Estimated CAPEX ($M USD)"},
    )
    fig.update_traces(textposition="outside")
    fig.update_xaxes(dtick=1)
    fig.update_layout(barmode="stack")
    return _apply_theme(fig, "Forecasted Annual Replacement Demand & CAPEX", height=520)
