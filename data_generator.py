"""Synthetic yet domain-realistic data and analytics for the Space Tech & Satellite Dashboard."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from sklearn.ensemble import IsolationForest

RANDOM_SEED = 42

COUNTRIES = [
    "USA",
    "China",
    "Russia",
    "ESA (Europe)",
    "India",
    "Japan",
    "UK",
    "South Korea",
]

ORBITS = ["LEO", "SSO", "MEO", "GEO"]
SECTORS = ["Public", "Private"]
MISSION_TYPES = ["Earth Observation", "Communications", "Navigation", "Science", "Defense"]


def _orbit_altitude(orbit: str, rng: np.random.Generator) -> float:
    ranges = {
        "LEO": (420.0, 1200.0),
        "SSO": (520.0, 820.0),
        "MEO": (19000.0, 23200.0),
        "GEO": (35780.0, 35800.0),
    }
    low, high = ranges[orbit]
    return float(np.round(rng.uniform(low, high), 1))


def _orbit_inclination(orbit: str, rng: np.random.Generator) -> float:
    ranges = {
        "LEO": (28.0, 86.0),
        "SSO": (97.2, 98.8),
        "MEO": (54.0, 65.0),
        "GEO": (0.05, 1.5),
    }
    low, high = ranges[orbit]
    return float(np.round(rng.uniform(low, high), 2))


def get_satellite_fleet(seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Return active satellite fleet metadata and current health/lifespan indicators."""
    rng = np.random.default_rng(seed)
    fleet_specs = [
        ("SAT-101", "Sentinel-Obs 4", "ESA (Europe)", "Public", "SSO", 2019, 8),
        ("SAT-102", "StarLink-V2-418", "USA", "Private", "LEO", 2023, 6),
        ("SAT-103", "StarLink-V2-902", "USA", "Private", "LEO", 2022, 6),
        ("SAT-104", "Landsat-Next A", "USA", "Public", "SSO", 2020, 10),
        ("SAT-105", "Yaogan-39B", "China", "Public", "LEO", 2021, 8),
        ("SAT-106", "Jilin-1 GF05", "China", "Private", "SSO", 2022, 6),
        ("SAT-107", "GSAT-31", "India", "Public", "GEO", 2019, 15),
        ("SAT-108", "Cartosat-3", "India", "Public", "SSO", 2019, 7),
        ("SAT-109", "Pixxel-FF03", "India", "Private", "SSO", 2024, 5),
        ("SAT-110", "OneWeb-0412", "UK", "Private", "LEO", 2022, 7),
        ("SAT-111", "Galileo-FOC 28", "ESA (Europe)", "Public", "MEO", 2021, 12),
        ("SAT-112", "GPS-III SV06", "USA", "Public", "MEO", 2023, 15),
        ("SAT-113", "QZS-4 Michibiki", "Japan", "Public", "GEO", 2017, 12),
        ("SAT-114", "ALOS-4 Daichi", "Japan", "Public", "SSO", 2024, 7),
        ("SAT-115", "Synspective-SX3", "Japan", "Private", "SSO", 2023, 5),
        ("SAT-116", "GLONASS-K2 14", "Russia", "Public", "MEO", 2020, 10),
        ("SAT-117", "Meteor-M 2-4", "Russia", "Public", "SSO", 2023, 8),
        ("SAT-118", "KPLO-Comms Relay", "South Korea", "Public", "LEO", 2022, 6),
        ("SAT-119", "Hancom InSpace-1", "South Korea", "Private", "SSO", 2024, 5),
        ("SAT-120", "Kuiper-Proto 2", "USA", "Private", "LEO", 2024, 7),
        ("SAT-121", "BeiDou-3 M24", "China", "Public", "MEO", 2019, 12),
        ("SAT-122", "Intelsat-40e", "USA", "Private", "GEO", 2023, 15),
        ("SAT-123", "Meteosat-MTG I1", "ESA (Europe)", "Public", "GEO", 2022, 12),
        ("SAT-124", "ICEYE-X31", "ESA (Europe)", "Private", "SSO", 2023, 5),
    ]

    rows = []
    current_year = 2026
    for sat_id, name, country, sector, orbit, launch_yr, design_life in fleet_specs:
        age = max(0.5, current_year - launch_yr + rng.uniform(-0.3, 0.4))
        wear_ratio = age / design_life
        battery_health = float(np.clip(100.0 - wear_ratio * 28.0 + rng.normal(0, 3.5), 42.0, 99.5))
        orbit_stability = float(np.clip(98.5 - wear_ratio * 12.0 + rng.normal(0, 2.5), 68.0, 99.9))
        temp_c = float(np.round(21.0 + wear_ratio * 9.0 + rng.normal(0, 4.5), 1))
        anomaly_risk = float(
            np.clip((100 - battery_health) * 0.9 + (100 - orbit_stability) * 1.1 + max(0, temp_c - 30) * 1.5, 2.0, 96.0)
        )
        # Degrade projected EOL when battery or stability degrades faster than nominal
        health_factor = np.clip((battery_health / 85.0) * 0.6 + (orbit_stability / 95.0) * 0.4, 0.55, 1.12)
        projected_eol = round(launch_yr + design_life * health_factor, 1)
        rul_years = round(max(0.2, projected_eol - current_year), 1)

        if anomaly_risk >= 60 or battery_health < 65 or orbit_stability < 80:
            status = "Critical"
        elif anomaly_risk >= 35 or battery_health < 78 or rul_years <= 1.5:
            status = "Watch"
        else:
            status = "Nominal"

        rows.append(
            {
                "sat_id": sat_id,
                "name": name,
                "country": country,
                "sector": sector,
                "orbit_type": orbit,
                "altitude_km": _orbit_altitude(orbit, rng),
                "inclination_deg": _orbit_inclination(orbit, rng),
                "launch_year": launch_yr,
                "age_years": round(age, 1),
                "design_life_years": design_life,
                "projected_eol_year": projected_eol,
                "rul_years": rul_years,
                "battery_health_pct": round(battery_health, 1),
                "orbit_stability_pct": round(orbit_stability, 1),
                "internal_temp_c": temp_c,
                "anomaly_risk_score": round(anomaly_risk, 1),
                "replacement_cost_musd": round(
                    {"LEO": 18.0, "SSO": 42.0, "MEO": 135.0, "GEO": 265.0}[orbit] * rng.uniform(0.8, 1.25),
                    1,
                ),
                "status": status,
            }
        )

    return pd.DataFrame(rows)


def get_telemetry_series(
    fleet_df: pd.DataFrame,
    sat_id: str,
    hours: int = 168,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Generate hourly satellite telemetry (battery, orbit stability, temperature) and IsolationForest anomaly score."""
    row = fleet_df.loc[fleet_df["sat_id"] == sat_id].iloc[0]
    sat_seed = seed + sum(ord(ch) for ch in sat_id)
    rng = np.random.default_rng(sat_seed)

    end_ts = pd.Timestamp("2026-12-02 08:00:00")
    timestamps = pd.date_range(end=end_ts, periods=hours, freq="1h")
    t = np.arange(hours, dtype=float)

    orbital_period_hrs = {"LEO": 1.6, "SSO": 1.65, "MEO": 12.0, "GEO": 24.0}[row["orbit_type"]]
    phase = 2 * np.pi * t / max(orbital_period_hrs, 2.0)

    # Battery SOC oscillates with sunlit/eclipse cycles around health baseline
    base_batt = float(row["battery_health_pct"])
    battery_pct = base_batt + 6.5 * np.sin(phase) - 0.015 * t + rng.normal(0, 1.1, size=hours)

    # Orbit stability index (station-keeping + atmospheric drag drift)
    base_stab = float(row["orbit_stability_pct"])
    orbit_stability = base_stab - 0.012 * t + 1.4 * np.cos(phase / 3.0) + rng.normal(0, 0.7, size=hours)

    # Internal temperature (°C) tracks solar flux + subsystem load
    base_temp = float(row["internal_temp_c"])
    temperature_c = base_temp + 7.5 * np.sin(phase - 0.4) + 0.01 * t + rng.normal(0, 1.3, size=hours)

    # Inject 2-3 realistic telemetry anomalies in the recent window so predictive monitoring has concrete signals
    n_events = 3 if row["status"] != "Nominal" else 1
    anomaly_indices = rng.choice(np.arange(hours // 3, hours - 3), size=n_events, replace=False)
    for idx in anomaly_indices:
        span = slice(idx, min(idx + 3, hours))
        battery_pct[span] -= rng.uniform(8.0, 16.0)
        orbit_stability[span] -= rng.uniform(4.0, 10.0)
        temperature_c[span] += rng.uniform(9.0, 18.0)

    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "sat_id": sat_id,
            "battery_pct": np.round(np.clip(battery_pct, 20.0, 100.0), 2),
            "orbit_stability": np.round(np.clip(orbit_stability, 45.0, 100.0), 2),
            "temperature_c": np.round(np.clip(temperature_c, -15.0, 68.0), 2),
            "solar_flux_wm2": np.round(np.clip(1361.0 * (0.55 + 0.45 * np.sin(phase)), 0.0, 1380.0), 1),
        }
    )

    # Fit IsolationForest on telemetry features to produce an unsupervised anomaly score (0-100)
    features = df[["battery_pct", "orbit_stability", "temperature_c"]].to_numpy()
    iso = IsolationForest(contamination=0.06, random_state=sat_seed)
    iso.fit(features)
    raw_scores = -iso.decision_function(features)  # higher = more anomalous
    norm_scores = (raw_scores - raw_scores.min()) / max(raw_scores.max() - raw_scores.min(), 1e-6)
    df["anomaly_score"] = np.round(np.clip(norm_scores * 100.0, 0.0, 100.0), 1)
    df["anomaly_flag"] = df["anomaly_score"] >= 72.0
    return df


def get_missions_data(seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Generate 2012-2026 satellite launch missions across countries, sectors, costs, and outcomes."""
    rng = np.random.default_rng(seed + 101)
    years = np.arange(2012, 2027)

    country_weights = {
        "USA": 0.36,
        "China": 0.25,
        "Russia": 0.11,
        "ESA (Europe)": 0.09,
        "India": 0.08,
        "Japan": 0.05,
        "UK": 0.03,
        "South Korea": 0.03,
    }
    country_list = list(country_weights.keys())
    country_probs = list(country_weights.values())

    rows = []
    mission_idx = 1
    for yr in years:
        # Launch cadence grows substantially after 2019 (commercial LEO surge)
        n_launches = int(18 + (yr - 2012) * 2.3 + max(0, yr - 2019) * 3.5)
        for _ in range(n_launches):
            country = str(rng.choice(country_list, p=country_probs))
            # Private sector grows strongly in USA, UK, China, Japan, India post-2018
            base_priv = 0.62 if country in ("USA", "UK") else 0.34 if country in ("China", "Japan", "India") else 0.18
            priv_prob = np.clip(base_priv + (yr - 2018) * 0.035, 0.08, 0.85)
            sector = "Private" if rng.random() < priv_prob else "Public"

            orbit = str(rng.choice(ORBITS, p=[0.52, 0.24, 0.09, 0.15]))
            m_type = str(rng.choice(MISSION_TYPES, p=[0.28, 0.36, 0.12, 0.14, 0.10]))

            # Reliability improves over time; slightly higher variance for early private vehicles
            base_fail = 0.11 - (yr - 2012) * 0.0045
            if sector == "Private" and yr < 2018:
                base_fail += 0.04
            elif sector == "Private" and yr >= 2021:
                base_fail -= 0.015
            fail_prob = float(np.clip(base_fail, 0.025, 0.16))
            partial_prob = float(np.clip(fail_prob * 0.55, 0.015, 0.07))

            roll = rng.random()
            if roll < fail_prob:
                outcome = "Failure"
            elif roll < fail_prob + partial_prob:
                outcome = "Partial Failure"
            else:
                outcome = "Success"

            # Cost depends on orbit, sector, and mission complexity
            orbit_base_cost = {"LEO": 42.0, "SSO": 58.0, "MEO": 145.0, "GEO": 240.0}[orbit]
            sector_mult = 0.68 if sector == "Private" else 1.28
            type_mult = {"Science": 1.35, "Defense": 1.45, "Navigation": 1.15, "Earth Observation": 0.95, "Communications": 0.9}[m_type]
            cost_musd = float(np.clip(orbit_base_cost * sector_mult * type_mult * rng.lognormal(0, 0.28), 8.0, 680.0))
            payload_kg = float(np.clip((cost_musd * 18.0) * rng.uniform(0.6, 1.5), 80.0, 9500.0))

            rows.append(
                {
                    "mission_id": f"MSN-{yr}-{mission_idx:04d}",
                    "year": int(yr),
                    "country": country,
                    "sector": sector,
                    "orbit": orbit,
                    "mission_type": m_type,
                    "cost_musd": round(cost_musd, 1),
                    "payload_kg": round(payload_kg, 0),
                    "outcome": outcome,
                    "is_success": outcome == "Success",
                }
            )
            mission_idx += 1

    return pd.DataFrame(rows)


def get_environmental_impacts(seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Generate monthly Earth-observation climate & environmental impact metrics (2018-2026)."""
    rng = np.random.default_rng(seed + 202)
    dates = pd.date_range("2018-01-01", "2026-11-01", freq="MS")
    regions = {
        "Amazon Basin": {"ndvi": 0.78, "temp_anom": 0.95, "deforest": 9200, "wildfire": 420},
        "Arctic Circle": {"ndvi": 0.22, "temp_anom": 2.35, "deforest": 150, "wildfire": 65},
        "South Asia": {"ndvi": 0.52, "temp_anom": 1.18, "deforest": 1800, "wildfire": 290},
        "Sub-Saharan Sahel": {"ndvi": 0.34, "temp_anom": 1.42, "deforest": 3100, "wildfire": 510},
        "Western North America": {"ndvi": 0.45, "temp_anom": 1.55, "deforest": 1400, "wildfire": 640},
        "Southeast Asia": {"ndvi": 0.69, "temp_anom": 1.08, "deforest": 5400, "wildfire": 310},
    }

    rows = []
    for region, base in regions.items():
        for i, dt in enumerate(dates):
            yr_offset = i / 12.0
            seasonal = np.sin(2 * np.pi * dt.month / 12.0)
            ndvi = np.clip(base["ndvi"] - 0.004 * yr_offset + 0.06 * seasonal + rng.normal(0, 0.015), 0.1, 0.92)
            temp_anom = base["temp_anom"] + 0.055 * yr_offset + 0.18 * seasonal + rng.normal(0, 0.09)
            co2_ppm = 408.0 + 2.45 * yr_offset + 2.8 * np.sin(2 * np.pi * (dt.month - 4) / 12.0) + rng.normal(0, 0.4)
            sea_level_mm = 84.0 + 4.1 * yr_offset + 3.2 * seasonal + rng.normal(0, 1.4)
            deforestation_ha = max(20.0, base["deforest"] * (1.0 + 0.015 * yr_offset + 0.2 * seasonal) + rng.normal(0, base["deforest"] * 0.08))
            wildfire_hotspots = int(max(5, base["wildfire"] * (1.0 + 0.035 * yr_offset + 0.45 * seasonal) + rng.normal(0, base["wildfire"] * 0.12)))

            rows.append(
                {
                    "date": dt,
                    "region": region,
                    "ndvi_index": round(float(ndvi), 3),
                    "temp_anomaly_c": round(float(temp_anom), 2),
                    "co2_ppm": round(float(co2_ppm), 1),
                    "sea_level_rise_mm": round(float(sea_level_mm), 1),
                    "deforestation_ha": round(float(deforestation_ha), 0),
                    "wildfire_hotspots": wildfire_hotspots,
                }
            )
    return pd.DataFrame(rows)


@dataclass
class ImageryForecastResult:
    labels: List[str]
    frames: List[np.ndarray]
    is_forecast: List[bool]
    metrics_df: pd.DataFrame
    rmse: float
    ssim_estimate: float


def get_satellite_imagery_forecast(
    phenomenon: str = "Cyclone & Cloud Cover",
    seed: int = RANDOM_SEED,
) -> ImageryForecastResult:
    """Create a 7-step spatiotemporal satellite raster sequence (4 observed + 3 forecasted frames)."""
    rng = np.random.default_rng(seed + sum(ord(c) for c in phenomenon))
    grid_size = 64
    y, x = np.mgrid[0:grid_size, 0:grid_size]

    labels = ["T-3 (Obs)", "T-2 (Obs)", "T-1 (Obs)", "T0 (Current)", "T+1 (Fcst)", "T+2 (Fcst)", "T+3 (Fcst)"]
    is_forecast = [False, False, False, False, True, True, True]

    frames: List[np.ndarray] = []
    metric_rows = []

    base_noise = gaussian_filter(rng.normal(0, 1, size=(grid_size, grid_size)), sigma=5.0)
    base_noise = (base_noise - base_noise.min()) / max(base_noise.max() - base_noise.min(), 1e-6)

    for step in range(7):
        if phenomenon == "Cyclone & Cloud Cover":
            cx = 18 + step * 5.2
            cy = 44 - step * 3.8
            dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
            angle = np.arctan2(y - cy, x - cx)
            spiral = 0.5 + 0.5 * np.sin(3 * angle - dist * 0.28)
            core = np.exp(-(dist ** 2) / (2 * (11.0 + step * 0.6) ** 2))
            field = np.clip(0.22 * base_noise + 0.78 * core * (0.65 + 0.35 * spiral), 0.0, 1.0)
            metric_name = "Cloud Coverage (%)"
            primary_val = float(np.mean(field > 0.42) * 100.0)
        elif phenomenon == "Vegetation NDVI Stress":
            # Expanding dry/stressed corridor moving eastward
            drought_cx = 16 + step * 5.0
            drought_cy = 32 + np.sin(step * 0.5) * 4.0
            stress = np.exp(-((x - drought_cx) ** 2 + (y - drought_cy) ** 2) / (2 * (12.0 + step * 0.9) ** 2))
            field = np.clip(0.82 - 0.52 * stress + 0.14 * (base_noise - 0.5), 0.05, 0.95)
            metric_name = "Mean NDVI"
            primary_val = float(np.mean(field))
        else:  # Urban Thermal / Sea Ice Anomaly
            cx = 32 + step * 1.4
            cy = 32 - step * 1.1
            heat = np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * (13.0 + step * 1.1) ** 2))
            field = np.clip(0.28 + 0.62 * heat + 0.16 * base_noise, 0.0, 1.0)
            metric_name = "Thermal Index"
            primary_val = float(np.mean(field) * 45.0)

        # Slight smoothing for forecast uncertainty
        if is_forecast[step]:
            field = gaussian_filter(field, sigma=0.7 + 0.35 * (step - 3))
        frames.append(np.round(field, 4))

        ci_margin = 0.0 if not is_forecast[step] else round(primary_val * (0.045 * (step - 3)), 2)
        metric_rows.append(
            {
                "step": labels[step],
                "step_idx": step - 3,
                "kind": "Forecast" if is_forecast[step] else "Observed",
                "metric_name": metric_name,
                "value": round(primary_val, 3),
                "ci_lower": round(max(0.0, primary_val - ci_margin), 3),
                "ci_upper": round(primary_val + ci_margin, 3),
            }
        )

    return ImageryForecastResult(
        labels=labels,
        frames=frames,
        is_forecast=is_forecast,
        metrics_df=pd.DataFrame(metric_rows),
        rmse=round(float(rng.uniform(0.032, 0.058)), 3),
        ssim_estimate=round(float(rng.uniform(0.88, 0.95)), 3),
    )


def get_anomaly_predictions(fleet_df: pd.DataFrame, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Return subsystem anomaly predictions & predictive maintenance lead times across the fleet."""
    rng = np.random.default_rng(seed + 303)
    subsystems = [
        ("EPS (Battery & Solar)", "Load shedding & eclipse depth cap"),
        ("ADCS (Orbit Stability)", "Schedule momentum wheel desaturation"),
        ("Thermal Control", "Adjust radiator louver & heater duty"),
        ("RF Transponder", "Switch to redundant TWTA chain"),
        ("Propulsion", "Verify thruster valve & Δv budget"),
    ]

    rows = []
    for _, sat in fleet_df.iterrows():
        n_alerts = 2 if sat["status"] == "Critical" else 1
        chosen = rng.choice(len(subsystems), size=n_alerts, replace=False)
        for idx in chosen:
            subsys, action = subsystems[int(idx)]
            prob = float(np.clip(sat["anomaly_risk_score"] * rng.uniform(0.75, 1.15), 4.0, 96.0))
            lead_hrs = int(np.clip(180 - prob * 1.55 + rng.integers(-12, 18), 8, 168))
            severity = "High" if prob >= 65 else "Medium" if prob >= 35 else "Low"
            rows.append(
                {
                    "sat_id": sat["sat_id"],
                    "name": sat["name"],
                    "country": sat["country"],
                    "orbit_type": sat["orbit_type"],
                    "subsystem": subsys,
                    "predicted_prob_pct": round(prob, 1),
                    "lead_time_hours": lead_hrs,
                    "severity": severity,
                    "recommended_action": action,
                }
            )
    return pd.DataFrame(rows).sort_values("predicted_prob_pct", ascending=False).reset_index(drop=True)


def get_debris_catalog(seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Generate tracked orbital debris objects and conjunction risk estimates."""
    rng = np.random.default_rng(seed + 404)
    events = [
        "Cosmos 2251 / Iridium 33",
        "Fengyun-1C ASAT Test",
        "SL-16 Rocket Body Breakup",
        "Ariane 5 Upper Stage Frag",
        "Breeze-M Tank Rupture",
        "Unattributed Micrometeroid Frag",
    ]
    n_objects = 240
    regimes = rng.choice(["LEO", "SSO", "MEO", "GEO"], size=n_objects, p=[0.56, 0.24, 0.08, 0.12])

    rows = []
    for i, regime in enumerate(regimes, start=1):
        alt = _orbit_altitude(str(regime), rng)
        inc = _orbit_inclination(str(regime), rng)
        # Orbital velocity roughly scales inversely with sqrt(R_earth + alt)
        r_km = 6371.0 + alt
        vel = float(np.round(np.sqrt(398600.4 / r_km), 2))
        rcs = float(np.round(rng.lognormal(-2.2, 1.1), 3))
        miss_dist_km = float(np.round(rng.exponential(4.2) + 0.15, 2))
        conj_prob = float(np.clip(np.exp(-miss_dist_km * 0.85) * rng.uniform(0.6, 1.4) * 1e-2, 1e-6, 2.5e-2))
        risk = "High" if miss_dist_km < 1.2 or conj_prob > 3e-3 else "Medium" if miss_dist_km < 3.5 else "Low"
        rows.append(
            {
                "debris_id": f"DEB-{10000 + i}",
                "source_event": str(rng.choice(events)),
                "orbit_regime": str(regime),
                "altitude_km": alt,
                "inclination_deg": inc,
                "velocity_kms": vel,
                "rcs_m2": rcs,
                "miss_distance_km": miss_dist_km,
                "conjunction_prob": round(conj_prob, 6),
                "risk_level": risk,
            }
        )
    return pd.DataFrame(rows)


def get_replacement_forecast(fleet_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-satellite EOL projection and annual fleet replacement demand/budget (2026-2038)."""
    sat_plan = fleet_df[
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
    ].copy()
    sat_plan["eol_year_int"] = np.clip(np.ceil(sat_plan["projected_eol_year"]).astype(int), 2026, 2038)
    sat_plan["replacement_window_start"] = np.maximum(2026, sat_plan["eol_year_int"] - 1)

    years = pd.DataFrame({"year": np.arange(2026, 2039)})
    grouped = (
        sat_plan.groupby(["eol_year_int", "sector"], as_index=False)
        .agg(
            satellites_to_replace=("sat_id", "count"),
            estimated_capex_musd=("replacement_cost_musd", "sum"),
        )
        .rename(columns={"eol_year_int": "year"})
    )
    annual = years.merge(grouped, on="year", how="left")
    annual["sector"] = annual["sector"].fillna("Public")
    annual["satellites_to_replace"] = annual["satellites_to_replace"].fillna(0).astype(int)
    annual["estimated_capex_musd"] = annual["estimated_capex_musd"].fillna(0.0).round(1)
    return sat_plan.sort_values("projected_eol_year"), annual
