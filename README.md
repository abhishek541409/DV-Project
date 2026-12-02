# Space Tech & Satellite Dashboard

Interactive Streamlit dashboard covering orbital telemetry, launch analytics, Earth-observation impacts, satellite imagery forecasting, space debris tracking, and fleet lifespan/replacement planning.

## Implemented Dashboard Modules (Topics 1–10)
1. **Satellite Telemetry**: Hourly battery state-of-charge, orbit stability index, and internal temperature streams with warning thresholds and detected anomaly markers.
2. **Mission Success vs Failure Trends**: Annual launch outcomes (Success, Partial Failure, Failure) and rolling success-rate trendlines.
3. **Environmental & Climate Impacts**: Multi-region Earth-observation indicators (temperature anomaly, NDVI vegetation health, deforestation, wildfire hotspots, CO₂, sea level).
4. **Launches by Country**: Launch volume, average cost, and success-rate comparison across spacefaring nations/agencies.
5. **Mission Cost vs Outcome**: Cost vs payload mass scatter analysis segmented by mission outcome and sector.
6. **Forecast from Satellite Images**: Spatiotemporal satellite raster sequence (`T-3..T0` observed → `T+1..T+3` forecast) with confidence intervals, RMSE, and SSIM metrics.
7. **Satellite Anomaly Predictions**: `IsolationForest` anomaly scoring and subsystem failure-probability alert queue with lead times and mitigation actions.
8. **Public vs Private Sector Missions**: Launch cadence, cost efficiency, and reliability comparison between public agencies and commercial operators.
9. **Space Debris Tracking**: Orbital debris shell distribution (altitude vs inclination), breakup source breakdown, and closest-approach conjunction watchlist.
10. **Satellite Lifespan & Replacements**: Remaining useful life (RUL), projected end-of-life (EOL) timeline, and annual replacement CAPEX forecast.

## Run Locally

```bash
cd /Users/abhishekkumar/.gemini/antigravity/scratch/space-tech-satellite-dashboard
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
