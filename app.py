"""Space Tech & Satellite Dashboard — Streamlit Application."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from charts import (
    chart_anomaly_timeline,
    chart_cost_vs_outcome,
    chart_country_comparison,
    chart_debris_distribution,
    chart_debris_sources,
    chart_environmental_trends,
    chart_imagery_forecast_curve,
    chart_imagery_sequence,
    chart_lifespan_timeline,
    chart_mission_trends,
    chart_public_vs_private,
    chart_replacement_capex,
    chart_subsystem_risks,
    chart_telemetry,
)
from data_generator import (
    COUNTRIES,
    ORBITS,
    SECTORS,
    get_anomaly_predictions,
    get_debris_catalog,
    get_environmental_impacts,
    get_missions_data,
    get_replacement_forecast,
    get_satellite_fleet,
    get_satellite_imagery_forecast,
    get_telemetry_series,
)

st.set_page_config(
    page_title="Space Tech & Satellite Dashboard",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at top right, #0f172a 0%, #060913 65%);
        color: #E2E8F0;
    }
    div[data-testid="stMetric"] {
        background: rgba(15, 23, 42, 0.72);
        border: 1px solid rgba(56, 189, 248, 0.22);
        border-radius: 10px;
        padding: 12px 16px;
    }
    .section-badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: rgba(56, 189, 248, 0.14);
        border: 1px solid rgba(56, 189, 248, 0.35);
        color: #7DD3FC;
        margin-bottom: 6px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_base_datasets(seed: int):
    fleet = get_satellite_fleet(seed=seed)
    missions = get_missions_data(seed=seed)
    env = get_environmental_impacts(seed=seed)
    anomalies = get_anomaly_predictions(fleet, seed=seed)
    debris = get_debris_catalog(seed=seed)
    return fleet, missions, env, anomalies, debris


def main() -> None:
    st.sidebar.title("🛰️ Mission Control")
    st.sidebar.caption("Filter orbital fleet, launch history, and risk models.")

    seed = st.sidebar.number_input("Simulation Seed", min_value=1, max_value=9999, value=42, step=1)
    fleet_df, missions_df, env_df, anomaly_df, debris_df = load_base_datasets(int(seed))

    selected_countries = st.sidebar.multiselect("Countries / Agencies", COUNTRIES, default=COUNTRIES)
    selected_sectors = st.sidebar.multiselect("Sector", SECTORS, default=SECTORS)
    selected_orbits = st.sidebar.multiselect("Orbit Regime", ORBITS, default=ORBITS)
    year_range = st.sidebar.slider("Mission Year Range", 2012, 2026, (2015, 2026))
    telemetry_hours = st.sidebar.slider("Telemetry Window (Hours)", 48, 240, 168, step=24)

    fleet_filtered = fleet_df[
        fleet_df["country"].isin(selected_countries)
        & fleet_df["sector"].isin(selected_sectors)
        & fleet_df["orbit_type"].isin(selected_orbits)
    ]
    missions_filtered = missions_df[
        missions_df["country"].isin(selected_countries)
        & missions_df["sector"].isin(selected_sectors)
        & missions_df["orbit"].isin(selected_orbits)
        & missions_df["year"].between(year_range[0], year_range[1])
    ]
    debris_filtered = debris_df[debris_df["orbit_regime"].isin(selected_orbits)]
    anomaly_filtered = anomaly_df[
        anomaly_df["country"].isin(selected_countries)
        & anomaly_df["orbit_type"].isin(selected_orbits)
    ]

    st.title("🛰️ Space Tech & Satellite Dashboard")
    st.caption(
        "Unified orbital operations, launch analytics, Earth observation, debris conjunctions, and fleet lifecycle forecasting."
    )

    # Executive KPI Strip
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Active Tracked Satellites", len(fleet_filtered), f"{(fleet_filtered['status'] == 'Nominal').sum()} Nominal")
    if not missions_filtered.empty:
        succ_rate = missions_filtered["is_success"].mean() * 100.0
        k2.metric("Mission Success Rate", f"{succ_rate:.1f}%", f"{len(missions_filtered)} missions")
    else:
        k2.metric("Mission Success Rate", "—", "0 missions")
    high_anom = int((anomaly_filtered["severity"] == "High").sum()) if not anomaly_filtered.empty else 0
    k3.metric("High-Risk Anomalies", high_anom, "Predicted < 72h")
    high_deb = int((debris_filtered["risk_level"] == "High").sum()) if not debris_filtered.empty else 0
    k4.metric("High-Risk Debris Objects", high_deb, f"{len(debris_filtered)} cataloged")
    near_eol = int((fleet_filtered["rul_years"] <= 2.5).sum()) if not fleet_filtered.empty else 0
    k5.metric("Replacements Due (≤2.5y)", near_eol, "EOL Watchlist")

    tabs = st.tabs(
        [
            "1 & 7 · Telemetry & Anomalies",
            "2, 4, 5 & 8 · Launches, Cost & Sectors",
            "3 & 6 · Earth Impact & Image Forecast",
            "9 · Space Debris Tracking",
            "10 · Lifespan & Replacements",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: Telemetry (1) & Anomaly Predictions (7)
    # ------------------------------------------------------------------
    with tabs[0]:
        if fleet_filtered.empty:
            st.warning("No satellites match your current sidebar filters. Broaden Country, Sector, or Orbit selections.")
        else:
            st.markdown('<span class="section-badge">Topic 1 · Satellite Telemetry</span>', unsafe_allow_html=True)
            sat_options = fleet_filtered.apply(lambda r: f"{r['sat_id']} — {r['name']} ({r['orbit_type']}, {r['status']})", axis=1).tolist()
            selected_label = st.selectbox("Select Satellite for Telemetry Stream", sat_options)
            selected_sat_id = selected_label.split(" — ")[0]
            sat_row = fleet_filtered[fleet_filtered["sat_id"] == selected_sat_id].iloc[0]

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Battery Health", f"{sat_row['battery_health_pct']}%")
            c2.metric("Orbit Stability", f"{sat_row['orbit_stability_pct']}%")
            c3.metric("Internal Temp", f"{sat_row['internal_temp_c']} °C")
            c4.metric("Operational Status", sat_row["status"], f"Risk {sat_row['anomaly_risk_score']}/100")

            telemetry_df = get_telemetry_series(fleet_df, selected_sat_id, hours=telemetry_hours, seed=int(seed))
            st.plotly_chart(chart_telemetry(telemetry_df, sat_row["name"]), width="stretch")

            st.divider()
            st.markdown('<span class="section-badge">Topic 7 · Satellite Anomaly Predictions</span>', unsafe_allow_html=True)
            left, right = st.columns(2)
            with left:
                st.plotly_chart(chart_anomaly_timeline(telemetry_df), width="stretch")
            with right:
                if not anomaly_filtered.empty:
                    st.plotly_chart(chart_subsystem_risks(anomaly_filtered), width="stretch")

            st.subheader("Predictive Maintenance & Anomaly Alert Queue")
            st.dataframe(
                anomaly_filtered,
                width="stretch",
                hide_index=True,
                column_config={
                    "predicted_prob_pct": st.column_config.ProgressColumn("Failure Prob %", min_value=0, max_value=100, format="%.1f%%"),
                    "lead_time_hours": st.column_config.NumberColumn("Lead Time (hrs)", format="%d h"),
                },
            )

    # ------------------------------------------------------------------
    # TAB 2: Mission Trends (2), Countries (4), Cost vs Outcome (5), Public vs Private (8)
    # ------------------------------------------------------------------
    with tabs[1]:
        if missions_filtered.empty:
            st.warning("No missions match your current sidebar filters.")
        else:
            r1c1, r1c2 = st.columns(2)
            with r1c1:
                st.markdown('<span class="section-badge">Topic 2 · Mission Success vs Failure Trends</span>', unsafe_allow_html=True)
                st.plotly_chart(chart_mission_trends(missions_filtered), width="stretch")
            with r1c2:
                st.markdown('<span class="section-badge">Topic 4 · Satellite Launches by Country</span>', unsafe_allow_html=True)
                st.plotly_chart(chart_country_comparison(missions_filtered), width="stretch")

            r2c1, r2c2 = st.columns(2)
            with r2c1:
                st.markdown('<span class="section-badge">Topic 5 · Mission Cost vs Outcome</span>', unsafe_allow_html=True)
                st.plotly_chart(chart_cost_vs_outcome(missions_filtered), width="stretch")
            with r2c2:
                st.markdown('<span class="section-badge">Topic 8 · Public vs Private Sector Missions</span>', unsafe_allow_html=True)
                st.plotly_chart(chart_public_vs_private(missions_filtered), width="stretch")

            sector_summary = (
                missions_filtered.groupby("sector", as_index=False)
                .agg(
                    Missions=("mission_id", "count"),
                    Success_Rate_Pct=("is_success", lambda s: round(s.mean() * 100.0, 1)),
                    Avg_Cost_MUSD=("cost_musd", lambda s: round(s.mean(), 1)),
                    Total_Payload_Tons=("payload_kg", lambda s: round(s.sum() / 1000.0, 1)),
                )
            )
            st.subheader("Public vs Private Sector Performance Summary")
            st.dataframe(sector_summary, width="stretch", hide_index=True)

            st.download_button(
                "Download Filtered Mission Dataset (CSV)",
                data=missions_filtered.to_csv(index=False).encode("utf-8"),
                file_name="filtered_satellite_missions.csv",
                mime="text/csv",
            )

    # ------------------------------------------------------------------
    # TAB 3: Environmental Impacts (3) & Satellite Image Forecasting (6)
    # ------------------------------------------------------------------
    with tabs[2]:
        st.markdown('<span class="section-badge">Topic 3 · Climate & Environmental Impacts via Satellite Data</span>', unsafe_allow_html=True)
        metric_map = {
            "Surface Temperature Anomaly (°C)": ("temp_anomaly_c", "Temperature Anomaly (°C)"),
            "Vegetation Health (NDVI Index)": ("ndvi_index", "NDVI Index (0-1)"),
            "Deforestation Area (Hectares/mo)": ("deforestation_ha", "Deforestation (ha)"),
            "Wildfire Hotspots Detected": ("wildfire_hotspots", "Active Hotspots"),
            "Atmospheric CO₂ (ppm)": ("co2_ppm", "CO₂ (ppm)"),
            "Global Mean Sea Level Anomaly (mm)": ("sea_level_rise_mm", "Sea Level Rise (mm)"),
        }
        chosen_metric_label = st.selectbox("Select Earth-Observation Indicator", list(metric_map.keys()))
        metric_col, axis_label = metric_map[chosen_metric_label]

        regions = sorted(env_df["region"].unique().tolist())
        chosen_regions = st.multiselect("Monitor Regions", regions, default=regions)
        env_filtered = env_df[env_df["region"].isin(chosen_regions)]

        if env_filtered.empty:
            st.warning("Select at least one region to display satellite impact trends.")
        else:
            st.plotly_chart(chart_environmental_trends(env_filtered, metric_col, axis_label), width="stretch")

        st.divider()
        st.markdown('<span class="section-badge">Topic 6 · Forecast from Satellite Images</span>', unsafe_allow_html=True)
        phenomenon = st.radio(
            "Select Satellite Imagery Forecast Mode",
            ["Cyclone & Cloud Cover", "Vegetation NDVI Stress", "Thermal Anomaly"],
            horizontal=True,
        )
        colorscale_map = {
            "Cyclone & Cloud Cover": "Blues",
            "Vegetation NDVI Stress": "YlGn",
            "Thermal Anomaly": "Inferno",
        }
        fcst_result = get_satellite_imagery_forecast(phenomenon=phenomenon, seed=int(seed))

        m1, m2, m3 = st.columns(3)
        m1.metric("Forecast Horizon", "T+1 to T+3 Steps")
        m2.metric("Spatial RMSE", f"{fcst_result.rmse}")
        m3.metric("Structural Similarity (SSIM)", f"{fcst_result.ssim_estimate}")

        st.plotly_chart(
            chart_imagery_sequence(fcst_result.labels, fcst_result.frames, colorscale_map[phenomenon]),
            width="stretch",
        )
        st.plotly_chart(chart_imagery_forecast_curve(fcst_result.metrics_df), width="stretch")

    # ------------------------------------------------------------------
    # TAB 4: Space Debris Tracking (9)
    # ------------------------------------------------------------------
    with tabs[3]:
        st.markdown('<span class="section-badge">Topic 9 · Space Debris Tracking & Conjunction Risk</span>', unsafe_allow_html=True)
        if debris_filtered.empty:
            st.warning("No orbital debris objects match the selected orbit regimes.")
        else:
            risk_filter = st.multiselect("Filter Risk Level", ["High", "Medium", "Low"], default=["High", "Medium", "Low"])
            deb_view = debris_filtered[debris_filtered["risk_level"].isin(risk_filter)]

            d1, d2 = st.columns(2)
            with d1:
                st.plotly_chart(chart_debris_distribution(deb_view), width="stretch")
            with d2:
                st.plotly_chart(chart_debris_sources(deb_view), width="stretch")

            st.subheader("Closest Approach Conjunction Watchlist")
            st.dataframe(
                deb_view.sort_values("miss_distance_km").head(25),
                width="stretch",
                hide_index=True,
                column_config={
                    "conjunction_prob": st.column_config.NumberColumn("Collision Prob", format="%.6f"),
                    "miss_distance_km": st.column_config.NumberColumn("Miss Dist (km)", format="%.2f km"),
                },
            )

    # ------------------------------------------------------------------
    # TAB 5: Lifespan & Replacement Forecasting (10)
    # ------------------------------------------------------------------
    with tabs[4]:
        st.markdown('<span class="section-badge">Topic 10 · Forecast Satellite Lifespan & Replacements</span>', unsafe_allow_html=True)
        if fleet_filtered.empty:
            st.warning("No satellites match your current sidebar filters.")
        else:
            sat_plan, annual_plan = get_replacement_forecast(fleet_filtered)
            l1, l2, l3 = st.columns(3)
            l1.metric("Avg Remaining Useful Life", f"{sat_plan['rul_years'].mean():.1f} yrs")
            l2.metric("Total Projected CAPEX (2026–2038)", f"${annual_plan['estimated_capex_musd'].sum():,.1f}M")
            l3.metric("Satellites Needing Replacement ≤2028", int((sat_plan["eol_year_int"] <= 2028).sum()))

            c_left, c_right = st.columns([1.2, 1.0])
            with c_left:
                st.plotly_chart(chart_lifespan_timeline(sat_plan), width="stretch")
            with c_right:
                st.plotly_chart(chart_replacement_capex(annual_plan), width="stretch")

            st.subheader("Fleet End-of-Life (EOL) & Replacement Schedule")
            st.dataframe(
                sat_plan[
                    [
                        "sat_id",
                        "name",
                        "country",
                        "sector",
                        "orbit_type",
                        "launch_year",
                        "design_life_years",
                        "projected_eol_year",
                        "rul_years",
                        "battery_health_pct",
                        "replacement_cost_musd",
                        "status",
                    ]
                ],
                width="stretch",
                hide_index=True,
            )


if __name__ == "__main__":
    main()
