import json
import io
import base64
import numpy as np
import pandas as pd
import streamlit as st
import altair as alt
import plotly.graph_objects as go
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# ===========================================================================
# A. CONTACT CONFIG & SAVED K-MEANS MODEL
# ===========================================================================
COMPANY_NAME = "Rice Owl Energy"
SALES_REP_PHONE = "+598 99 123 456"
SALES_REP_PHONE_RAW = "+59899123456"
COMPANY_EMAIL = "contacto@riceowlenergy.com.uy"
COMPANY_ADDRESS = "Av. Italia 6201, Edificio Los Robles, Of. 304, 11500 Montevideo, Uruguay"
COMPANY_HOURS = "Monday – Friday: 9:00 AM – 6:00 PM (UYT)"

# Load saved model parameters from human-readable tables (no model fitting here).
model_table = pd.read_csv(BASE_DIR / "data" / "clustering_parameters.csv")
tariff_table = pd.read_csv(BASE_DIR / "data" / "hourly_tariffs.csv").sort_values("hour")
size_table = pd.read_csv(BASE_DIR / "data" / "household_size_thresholds.csv")

FEATURE_NAMES = model_table["feature"].tolist()
SEGMENT_NAMES = [c for c in model_table.columns
                 if c not in ("feature", "scaler_mean", "scaler_scale")]
CLUSTER_CENTERS = model_table[SEGMENT_NAMES].to_numpy(dtype=float).T
SCALER_MEAN = model_table["scaler_mean"].to_numpy(dtype=float)
SCALER_SCALE = model_table["scaler_scale"].to_numpy(dtype=float)
HOURLY_RATES = tariff_table["rate_usd_per_kwh"].to_numpy(dtype=float)
HOURLY_FEATURES = tariff_table["feature"].to_numpy()
SIZE_CUTOFFS = {
    row.segment: [row.small_upper_kwh, row.medium_upper_kwh, row.big_upper_kwh]
    for row in size_table.itertuples(index=False)
}
SIZE_NAMES = ["Small", "Medium", "Big", "Very Big"]

# Fail clearly if the tables have been accidentally corrupted or misaligned.
if (len(FEATURE_NAMES) != 3 or set(FEATURE_NAMES) != {"daytime_cost_share", "peak_cost_share", "other_hours_cost_share"}
    or len(SEGMENT_NAMES) != 3
    or set(SEGMENT_NAMES) != {"Off-Peak Baseline Users", "Rooftop Solar Candidates", "Prime Battery Candidates"}
    or not np.isfinite(CLUSTER_CENTERS).all()
    or not np.isfinite(SCALER_MEAN).all()
    or not np.isfinite(SCALER_SCALE).all() or (SCALER_SCALE <= 0).any()):
    raise ValueError("Invalid clustering_parameters.csv: check features, centroids and scaler parameters.")
if (tariff_table["hour"].tolist() != list(range(24))
    or not np.isfinite(HOURLY_RATES).all() or (HOURLY_RATES <= 0).any()
    or set(HOURLY_FEATURES) != set(FEATURE_NAMES)):
    raise ValueError("Invalid hourly_tariffs.csv: expected 24 unique hours, positive rates and matching model features.")
if (size_table.segment.duplicated().any()
    or set(SIZE_CUTOFFS) != set(SEGMENT_NAMES) - {"Off-Peak Baseline Users"}
    or any(not np.isfinite(v).all() or not (0 < v[0] < v[1] < v[2]) for v in SIZE_CUTOFFS.values())):
    raise ValueError("Invalid household_size_thresholds.csv: expected increasing positive thresholds for solar and battery.")

TEAM_MEMBERS = [
    {
        "prefix": "bruno",
        "initials": "BR",
        "name": "Bruno Renteros",
        "role": "Electrical Distribution Expert",
        "experience": "5+ Years Experience",
    },
    {
        "prefix": "rodrigo",
        "initials": "RS",
        "name": "Rodrigo Sanchez",
        "role": "Energy Transition Expert",
        "experience": "5+ Years Experience",
    },
    {
        "prefix": "pooja",
        "initials": "PS",
        "name": "Pooja Somasundaram",
        "role": "Enterprise Systems Expert",
        "experience": "6+ Years Experience",
    },
]

# ===========================================================================
# B. HELPER FUNCTIONS
# ===========================================================================
def read_hourly_csv(content):
    original = pd.read_csv(io.BytesIO(content))
    names = {c.lower().strip(): c for c in original.columns}
    time_col = next((names[k] for k in
                     ["timestamp", "datetime_1hr_uruguay", "datetime", "date"] if k in names), None)
    load_col = next((names[k] for k in
                     ["load_kwh", "kwh_consumed", "consumption_kwh", "value", "kwh"] if k in names), None)
    if not time_col or not load_col:
        raise ValueError("CSV must have timestamp and hourly kWh columns.")
    df = pd.DataFrame({
        "timestamp": pd.to_datetime(original[time_col], errors="coerce"),
        "kwh": pd.to_numeric(original[load_col], errors="coerce")
    }).dropna().sort_values("timestamp")
    df = df[(df.kwh >= 0) & np.isfinite(df.kwh)].reset_index(drop=True)
    if len(df) < 168:
        raise ValueError("At least 168 hourly readings (7 days) are required.")
    if df.timestamp.duplicated().any():
        raise ValueError("Duplicate timestamps detected.")
    if df.kwh.sum() <= 0:
        raise ValueError("Consumption must be positive.")
    # The saved classifier and charts expect hourly interval energy in kWh.
    if not (df.timestamp.dt.floor("h") == df.timestamp).all():
        raise ValueError("Please upload hourly kWh readings timestamped on the hour, not 30-minute or irregular interval data.")
    # Naive timestamps are interpreted as local Uruguay time.
    if df.timestamp.dt.tz is not None:
        df["timestamp"] = df.timestamp.dt.tz_convert("America/Montevideo").dt.tz_localize(None)
    df["hour"] = df.timestamp.dt.hour
    return df


def classify_customer(df):
    h = df.hour.to_numpy()
    hourly_cost = df.kwh.to_numpy() * HOURLY_RATES[h]
    # Use feature order from the model table and hour-to-feature mapping from the tariff table.
    hourly_features = HOURLY_FEATURES[h]
    shares = 100 * np.array([
        hourly_cost[hourly_features == feature].sum() for feature in FEATURE_NAMES
    ]) / hourly_cost.sum()

    scaled = (shares - SCALER_MEAN) / SCALER_SCALE
    distances = np.linalg.norm(CLUSTER_CENTERS - scaled, axis=1)
    segment = SEGMENT_NAMES[np.argmin(distances)]

    annual_kwh = df.kwh.mean() * 8760
    size = "Standard Baseline"
    if segment in SIZE_CUTOFFS:
        idx = np.searchsorted(SIZE_CUTOFFS[segment], annual_kwh, side="right")
        size = SIZE_NAMES[idx]

    span_h = (df.timestamp.iloc[-1] - df.timestamp.iloc[0]).total_seconds() / 3600 + 1
    return {
        "segment": segment,
        "size": size,
        "annual_kwh": annual_kwh,
        "shares": shares,
        "observations": len(df),
        "coverage": 100 * len(df) / span_h,
        "span_days": span_h / 24,
        "hourly_profile": df.groupby("hour").kwh.mean().reindex(range(24), fill_value=0)
    }


def example_csv(kind):
    rng = np.random.default_rng(42)
    ts = pd.date_range("2025-01-01", periods=8760, freq="h")
    h = ts.hour.to_numpy()
    if kind == "solar":
        load = np.where((h >= 7) & (h < 18), 1.45,
                        np.where((h >= 18) & (h < 22), 0.60, 0.35))
    elif kind == "battery":
        load = np.where((h >= 18) & (h < 22), 2.30,
                        np.where((h >= 7) & (h < 18), 0.50, 0.35))
    else:
        load = np.where((h < 7) | (h >= 22), 0.85, 0.30)
    load = np.round(load * np.clip(rng.normal(1, 0.12, 8760), 0.5, 1.6), 3)
    return pd.DataFrame({"timestamp": ts, "load_kwh": load}).to_csv(index=False).encode()


# Customer-specific consumption charts. Missing readings are never imputed.
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
HOURS = [f"{h:02d}:00" for h in range(24)]


def weekly_heatmap_data(df):
    data = df.assign(day_num=df.timestamp.dt.dayofweek, hour=df.timestamp.dt.hour)
    summary = data.groupby(["day_num", "hour"]).kwh.agg(avg_kwh="mean", readings="size")
    full_grid = pd.MultiIndex.from_product([range(7), range(24)], names=["day_num", "hour"])
    summary = summary.reindex(full_grid).reset_index()
    summary["readings"] = summary.readings.fillna(0).astype(int)
    summary["day"] = summary.day_num.map(dict(enumerate(DAYS)))
    summary["time"] = summary.hour.map(dict(enumerate(HOURS)))
    return summary


def monthly_profile_data(df, months):
    data = df.assign(month=df.timestamp.dt.strftime("%Y-%m"), hour=df.timestamp.dt.hour)
    data = data[data.month.isin(months)]
    summary = data.groupby(["month", "hour"]).kwh.agg(avg_kwh="mean", readings="size")
    grid = pd.MultiIndex.from_product([months, range(24)], names=["month", "hour"])
    summary = summary.reindex(grid).reset_index()
    summary["readings"] = summary.readings.fillna(0).astype(int)
    # Separate line segments at missing hours, rather than connecting across gaps.
    summary["run"] = summary.groupby("month", sort=False).avg_kwh.transform(lambda s: s.isna().cumsum()).astype(int)
    summary["time"] = summary.hour.map(dict(enumerate(HOURS)))
    return summary


def measured_consumption(df):
    """Report measured energy; never present annualized data as measured."""
    ts = df.timestamp
    # If the entire upload is a complete rolling 365/366-day period, use its sum.
    duration = ts.iloc[-1] - ts.iloc[0] + pd.Timedelta(hours=1)
    if duration in (pd.Timedelta(days=365), pd.Timedelta(days=366)) and len(df) == duration / pd.Timedelta(hours=1):
        return "Annual consumption", float(df.kwh.sum()), f"Measured electricity from {ts.iloc[0]:%d %b %Y %H:%M} to {ts.iloc[-1]:%d %b %Y %H:%M}."
    # For longer uploads, display the latest complete calendar year if available.
    for year in sorted(ts.dt.year.unique(), reverse=True):
        subset = df[ts.dt.year == year]
        expected = (pd.Timestamp(year=int(year)+1, month=1, day=1) - pd.Timestamp(year=int(year), month=1, day=1)) / pd.Timedelta(hours=1)
        if len(subset) == expected:
            return "Annual consumption", float(subset.kwh.sum()), f"Measured electricity for calendar year {year}. Charts use all uploaded readings."
    return "Recorded consumption", float(df.kwh.sum()), f"Measured electricity over the available readings ({ts.iloc[0]:%d %b %Y}–{ts.iloc[-1]:%d %b %Y}); no complete annual total is available."


def simulate_battery_day(load_24, battery_kwh, rte, power_ratio, soc_min, soc_max):
    """One-hour intervals; charge 00–07, discharge 18–22, as in course chart."""
    load = np.asarray(load_24, dtype=float)
    if load.shape != (24,) or not np.isfinite(load).all() or (load < 0).any():
        raise ValueError("The selected day must have 24 valid hourly consumption readings.")
    if not (battery_kwh > 0 and 0 < rte <= 1 and power_ratio > 0 and 0 <= soc_min < soc_max <= 1):
        raise ValueError("Invalid battery simulation parameters.")
    eta = np.sqrt(rte)
    power = battery_kwh * power_ratio
    stored = battery_kwh * soc_min
    supply = np.zeros(24)
    charge = np.zeros(24)
    soc = np.zeros(24)
    for h in range(24):
        if h < 7:
            charge[h] = min(power, max(0, (battery_kwh * soc_max - stored) / eta))
            stored += charge[h] * eta
        if 18 <= h < 22:
            supply[h] = min(load[h], power, max(0, (stored - battery_kwh * soc_min) * eta))
            stored -= supply[h] / eta
        soc[h] = stored / battery_kwh * 100
    return pd.DataFrame({"hour": np.arange(24), "load": load, "grid": load - supply,
                         "battery": supply, "charge": charge, "soc": soc})


def render_battery_chart(df):
    st.divider()
    st.markdown("#### 🔋 See how a battery could power your home")
    st.caption("Choose a day from your actual consumption history and explore how overnight charging could reduce the electricity you draw from the grid during evening hours.")
    config_path = BASE_DIR / "data" / "battery_preview_config.json"
    cfg = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {"RTE": .85, "POWER_RATIO": .50, "SOC_MIN": .15, "SOC_MAX": .85, "uses_preview_defaults": ["RTE", "POWER_RATIO", "SOC_MIN", "SOC_MAX"]}
    rte, ratio, lo, hi = (cfg[k] for k in ("RTE", "POWER_RATIO", "SOC_MIN", "SOC_MAX"))
    daily = df.assign(day=df.timestamp.dt.date).pivot(index="day", columns="hour", values="kwh").reindex(columns=range(24)).dropna()
    if daily.empty:
        st.info("Upload at least one complete day with all 24 hourly readings to explore battery operation.")
        return
    peak = daily.loc[:, 18:21].sum(axis=1)
    representative = (peak - peak.median()).abs().idxmin()
    dates = list(daily.index)
    # Notebook sizing rule: P25 of daily energy and power capacity requirements.
    peak_loads = daily.loc[:, 18:21]
    required = np.maximum(peak / ((hi-lo)*np.sqrt(rte)), peak_loads.max(axis=1) / ratio)
    suggested = round(max(1.5, float(required.quantile(.25))), 2)
    left, right = st.columns(2)
    with left:
        day = st.selectbox("Choose a day", dates, index=dates.index(representative), format_func=lambda d: d.strftime("%d %B %Y"), key="battery_day")
    with right:
        capacity = st.number_input("Battery capacity (kWh)", min_value=.1, value=suggested, step=.5, key="battery_capacity", help="Initial capacity follows the notebook sizing rule: 25th percentile of daily evening capacity needs, including efficiency, usable state of charge and power limits, with a 1.5 kWh minimum. Change it to explore different battery sizes.")
    st.caption(f"Starting size: {suggested:.2f} kWh, estimated using the course sizing rule on your complete days. This is not a personalized financial assessment.")
    sim = simulate_battery_day(daily.loc[day].to_numpy(), capacity, rte, ratio, lo, hi)
    sim["time"] = sim.hour.map(dict(enumerate(HOURS)))
    sim["charging_negative"] = -sim.charge
    long = pd.concat([
        sim.assign(flow="Grid → Home", energy=sim.grid, layer_order=0),
        sim.assign(flow="Battery → Home", energy=sim.battery, layer_order=1),
        sim.assign(flow="Grid → Battery (charging)", energy=sim.charging_negative, layer_order=2),
    ], ignore_index=True)
    x = alt.X("hour:O", title="Hour of day (local time)", sort=list(range(24)), axis=alt.Axis(labelAngle=0))
    bars = alt.Chart(long).mark_bar().encode(
        x=x, y=alt.Y("energy:Q", title="Energy (kWh per hour)", stack="zero"),
        color=alt.Color("flow:N", title="Energy flow", scale=alt.Scale(domain=["Grid → Home", "Battery → Home", "Grid → Battery (charging)"], range=["#94A3B8", "#159A61", "#4169E1"]), legend=alt.Legend(orient="bottom")),
        order=alt.Order("layer_order:Q", sort="ascending"),
        tooltip=[alt.Tooltip("time:N", title="Hour"), alt.Tooltip("flow:N", title="Energy flow"), alt.Tooltip("energy:Q", title="Energy (signed kWh)", format=".3f"), alt.Tooltip("soc:Q", title="End-hour state of charge (%)", format=".1f")])
    line = alt.Chart(sim).mark_line(point=alt.OverlayMarkDef(filled=True, size=35), strokeDash=[5,3], strokeWidth=2).encode(
        x=x, y=alt.Y("load:Q", title="Energy (kWh per hour)"),
        color=alt.value("#172C43"), tooltip=[alt.Tooltip("time:N", title="Hour"), alt.Tooltip("load:Q", title="Measured home consumption (kWh)", format=".3f"), alt.Tooltip("soc:Q", title="End-hour state of charge (%)", format=".1f")])
    zero = alt.Chart(pd.DataFrame({"zero":[0]})).mark_rule(color="#64748B").encode(y="zero:Q")
    st.altair_chart((bars + line + zero).properties(height=340).configure_view(stroke=None), use_container_width=True)
    st.caption("Dashed line = measured household consumption. Positive bars show electricity supplied to the home; negative blue bars show grid energy used to charge the battery. Battery flows are simulated.")
    a,b,c = st.columns(3)
    a.metric("Battery supplied", f"{sim.battery.sum():.2f} kWh")
    b.metric("Grid charging", f"{sim.charge.sum():.2f} kWh")
    peak_load = float(sim.loc[sim.hour.between(18,21), "load"].sum())
    reduction = 100*sim.battery.sum()/peak_load if peak_load else 0
    c.metric("Evening grid energy reduction", f"{reduction:.1f}%")
    st.caption(f"Simulation: {rte:.0%} round-trip efficiency, {ratio:g} kW/kWh power-to-capacity ratio, {lo:.0%}–{hi:.0%} state of charge; starts at minimum state of charge at midnight. Charge 00:00–07:00; discharge 18:00–22:00 (course dispatch schedule; financial peak pricing applies on weekdays only).")
    if cfg.get("uses_preview_defaults"):
        st.caption("Illustrative parameter defaults used for: " + ", ".join(cfg["uses_preview_defaults"]) + ". Replace them with the economic-model parameters when available.")
    st.caption("Single-day scenario, not a guaranteed outcome or a full-year financial simulation.")


def complete_daily_load(df):
    return df.assign(day=df.timestamp.dt.date).pivot(index="day", columns="hour", values="kwh").reindex(columns=range(24)).dropna()


def read_pv_reference(path):
    if not path.exists():
        return pd.DataFrame(columns=range(24))
    pv = pd.read_csv(path, parse_dates=["timestamp"])
    pv = pv.assign(day=pv.timestamp.dt.date, hour=pv.timestamp.dt.hour)
    return pv.pivot(index="day", columns="hour", values="pv_kwh").reindex(columns=range(24)).dropna()


def solar_unit_profile(day, reference):
    """Hourly kWh per kWp, exact course day or same-month historical mean."""
    if day in reference.index:
        return reference.loc[day].to_numpy(dtype=float), "Course PV profile for the selected date (modeled/reference generation)."
    if not reference.empty:
        month_rows = reference[[d.month == day.month for d in reference.index]]
        if not month_rows.empty:
            return month_rows.mean(axis=0).to_numpy(dtype=float), f"Historical course PV profile: average of {len(month_rows)} complete days in the same calendar month; not weather for the selected date."
    # Explicitly illustrative fallback: a smooth daylight shape, not meteorological data.
    h = np.arange(24) + .5
    season = np.cos(2*np.pi*(day.timetuple().tm_yday - 355)/365.25)
    daylight = 12 + 2*season
    sunrise = 12.5 - daylight/2
    raw = np.where((h >= sunrise) & (h <= sunrise+daylight), np.sin(np.pi*(h-sunrise)/daylight), 0)
    raw = np.maximum(raw, 0)
    yield_kwh = 4 + 1.25*season
    return raw/raw.sum()*yield_kwh, "Illustrative seasonal solar curve (assumed 2.75–5.25 kWh/kWp/day); no matching course PV reference. Not a weather-based prediction."


def simulate_solar_day(load_24, pv_1kwp, pv_kwp):
    load = np.asarray(load_24, dtype=float)
    unit = np.asarray(pv_1kwp, dtype=float)
    if load.shape != (24,) or unit.shape != (24,) or not np.isfinite(load).all() or not np.isfinite(unit).all() or (load < 0).any() or (unit < 0).any() or not np.isfinite(pv_kwp) or pv_kwp <= 0:
        raise ValueError("Solar simulation requires 24 valid nonnegative hourly readings and a positive PV capacity.")
    generation = unit * pv_kwp
    direct = np.minimum(load, generation)
    return pd.DataFrame({"hour": np.arange(24), "load": load, "solar": generation,
                         "direct": direct, "export": np.maximum(0, generation-load),
                         "grid": np.maximum(0, load-generation)})


def build_solar_balance_chart(sim, capacity, view="Stacked bars"):
    """Interactive hourly solar balance; render all flows and both reference curves."""
    hours = sim.hour.to_numpy()
    # All flow components are nonnegative. At a given hour, export and import
    # are mutually exclusive, so direct + export + grid = max(load, generation).
    flows = [
        ("Direct self-consumption", "direct", "rgba(21,154,97,0.62)"),
        ("Solar surplus (potential export)", "export", "rgba(232,172,54,0.60)"),
        ("Grid electricity import", "grid", "rgba(217,92,89,0.48)"),
    ]
    fig = go.Figure()
    for name, column, color in flows:
        values = sim[column].to_numpy(dtype=float)
        if view == "Shaded areas":
            lower = np.zeros(len(sim)) if column == "direct" else sim.direct.to_numpy(dtype=float)
            upper = lower + values
            # Each region is an explicit closed polygon, rather than relying on
            # implicit stacking or a shared y2 scale. This also keeps fills visible.
            fig.add_trace(go.Scatter(
                x=np.r_[hours, hours[::-1]], y=np.r_[upper, lower[::-1]],
                mode="lines", line=dict(width=0, color=color), fill="toself",
                fillcolor=color, name=name, hoverinfo="skip",
            ))
        else:
            fig.add_trace(go.Bar(
                x=hours, y=values, name=name, marker_color=color,
                marker_line_width=0,
                hovertemplate="%{y:.2f} kWh<extra>" + name + "</extra>",
            ))
    detail = sim[["direct", "export", "grid"]].to_numpy()
    fig.add_trace(go.Scatter(
        x=hours, y=sim.load.to_numpy(), name="Household demand (measured)",
        mode="lines+markers", line=dict(color="#0B1D35", width=2.8, dash="dash"),
        marker=dict(color="#0B1D35", size=5), customdata=detail,
        hovertemplate="Demand: %{y:.2f} kWh<br>Direct solar: %{customdata[0]:.2f} kWh"
                      "<br>Grid import: %{customdata[2]:.2f} kWh<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=hours, y=sim.solar.to_numpy(), name=f"Solar generation ({capacity:g} kWp)",
        mode="lines+markers", line=dict(color="#E58B0B", width=3),
        marker=dict(color="#E58B0B", size=5), customdata=detail,
        hovertemplate="Solar generation: %{y:.2f} kWh<br>Direct solar: %{customdata[0]:.2f} kWh"
                      "<br>Solar surplus: %{customdata[1]:.2f} kWh<extra></extra>",
    ))
    fig.update_layout(
        template="plotly_white", barmode="stack", bargap=.14,
        height=500, margin=dict(l=15, r=15, t=12, b=110),
        hovermode="x unified", font=dict(color="#334155", size=12),
        xaxis=dict(title="Hour of day (local time)", tickmode="array",
                   tickvals=list(range(24)), ticktext=[f"{h:02d}:00" for h in range(24)],
                   tickangle=-45, range=[-.5, 23.5], showgrid=False),
        yaxis=dict(title="Energy (kWh per hour)", rangemode="tozero", gridcolor="#E2E8F0"),
        legend=dict(orientation="h", x=0, y=-.25, xanchor="left", yanchor="top",
                    font=dict(size=11), traceorder="normal"),
    )
    return fig


def render_solar_chart(df):
    st.divider()
    st.markdown("#### ☀️ See how solar could power your home")
    st.caption("Discover how rooftop solar could supply your home during the day, reduce grid purchases and generate surplus electricity.")
    daily = complete_daily_load(df)
    if daily.empty:
        st.info("Upload at least one complete day with all 24 hourly readings to explore solar operation.")
        return
    reference = read_pv_reference(BASE_DIR / "data" / "solar_reference_1kwp.csv")
    dates = list(daily.index)
    daytime = daily.loc[:, 7:17].sum(axis=1)
    representative = (daytime - daytime.median()).abs().idxmin()
    # Illustrative sizing: match median daytime energy to median reference daytime yield.
    # This is not the course's NPV optimization, nor a roof feasibility study.
    yields = [solar_unit_profile(d, reference)[0][7:18].sum() for d in dates]
    positive_yields = [y for y in yields if y > 0]
    typical_yield = float(np.median(positive_yields)) if positive_yields else 4.0
    suggested = round(max(.5, float(daytime.median()) / typical_yield), 2)
    left, right = st.columns(2)
    with left:
        day = st.selectbox("Choose a day", dates, index=dates.index(representative), format_func=lambda d: d.strftime("%d %B %Y"), key="solar_day")
    with right:
        capacity = st.number_input("Solar PV capacity (kWp)", min_value=.1, value=suggested, step=.5, key="solar_capacity", help="Illustrative starting capacity based on typical daytime demand and reference daytime generation. Adjust to explore different system sizes; not an economically optimized system.")
    unit, source = solar_unit_profile(day, reference)
    sim = simulate_solar_day(daily.loc[day].to_numpy(), unit, capacity)
    st.markdown(f"**24-hour solar energy balance · {day:%d %B %Y} · {capacity:g} kWp**")
    view = st.radio("Chart style", ["Stacked bars", "Shaded areas"], horizontal=True, key="solar_chart_style")
    st.plotly_chart(build_solar_balance_chart(sim, capacity, view),
                    use_container_width=True, theme=None,
                    config={"displaylogo": False, "responsive": True, "scrollZoom": False},
                    key="solar_energy_balance")
    st.caption("Dashed navy line: measured household demand. Orange line: simulated solar generation. Green: solar used at home; gold: surplus; red: grid imports. Hover for hourly values; click a legend item to show or hide it.")
    total_load, total_pv, direct, surplus, grid = (float(sim[c].sum()) for c in ("load", "solar", "direct", "export", "grid"))
    a,b,c = st.columns(3)
    a.metric("Household demand", f"{total_load:.2f} kWh")
    b.metric("Solar generation", f"{total_pv:.2f} kWh")
    c.metric("Solar used at home", f"{direct:.2f} kWh")
    a,b,c = st.columns(3)
    a.metric("Solar surplus", f"{surplus:.2f} kWh")
    b.metric("Grid electricity import", f"{grid:.2f} kWh")
    c.metric("Demand covered by solar", f"{100*direct/total_load:.1f}%" if total_load else "N/A")
    if total_pv > 0:
        st.caption(f"Solar self-consumption: {100*direct/total_pv:.1f}% of the electricity generated by the PV system is used directly in your home on this day.")
    st.caption(source)
    st.caption(f"Illustrative starting capacity: {suggested:g} kWp. This is a single-day scenario, not an optimized PV design or guaranteed savings. Potential export depends on interconnection permission and contract terms; otherwise surplus may be curtailed.")


def render_customer_charts(df):
    st.divider()
    st.markdown("#### 🌡️ Weekly electricity consumption heatmap")
    st.caption("Identify when your household consumes the most electricity. Each cell averages the valid readings for that weekday and hour over the uploaded period.")
    heat = weekly_heatmap_data(df)
    base = alt.Chart(heat).encode(
        x=alt.X("time:O", title="Hour of day (local time)", sort=HOURS,
                axis=alt.Axis(values=HOURS[::2], labelAngle=0)),
        y=alt.Y("day:O", title=None, sort=DAYS),
    )
    missing = base.mark_rect(color="#E5E7EB", stroke="white", strokeWidth=0.6).encode(
        tooltip=[alt.Tooltip("day:N", title="Day"), alt.Tooltip("time:N", title="Hour"),
                 alt.Tooltip("readings:Q", title="Valid readings", format="d")]
    )
    observed = base.transform_filter("isValid(datum.avg_kwh)").mark_rect(stroke="white", strokeWidth=0.6).encode(
        color=alt.Color("avg_kwh:Q", title="Average kWh", scale=alt.Scale(scheme="yelloworangered", zero=True),
                        legend=alt.Legend(orient="bottom", direction="horizontal", gradientLength=220)),
        tooltip=[alt.Tooltip("day:N", title="Day"), alt.Tooltip("time:N", title="Hour"),
                 alt.Tooltip("avg_kwh:Q", title="Average hourly consumption (kWh)", format=".3f"),
                 alt.Tooltip("readings:Q", title="Valid readings", format="d")]
    )
    st.altair_chart((missing + observed).properties(height=280).configure_view(stroke=None), use_container_width=True)
    peak = heat.loc[heat.avg_kwh.idxmax()]
    st.caption(f"Highest average consumption: {peak.day} at {peak.time} — {peak.avg_kwh:.3f} kWh per hour, based on {int(peak.readings)} readings. Gray cells indicate no readings.")

    st.divider()
    st.markdown("#### 📅 Monthly electricity consumption comparison")
    st.caption("Compare your average 24-hour electricity consumption profiles for any two months in your uploaded data.")
    months = sorted(df.timestamp.dt.strftime("%Y-%m").unique().tolist())
    def month_label(m):
        return pd.Period(m, freq="M").strftime("%B %Y")
    if len(months) == 1:
        selected_months = months
        st.info("Your CSV contains one month of data. Its average daily profile is shown below; upload data covering two or more months to compare them.")
    else:
        left, right = st.columns(2)
        july = next((m for m in months if m.endswith("-07")), months[0])
        with left:
            first = st.selectbox("First month", months, index=months.index(july), format_func=month_label, key="customer_month_1")
        other = [m for m in months if m != first]
        january = next((m for m in reversed(other) if m.endswith("-01")), other[-1])
        with right:
            second = st.selectbox("Second month", other, index=other.index(january), format_func=month_label, key="customer_month_2")
        selected_months = [first, second]
    monthly = monthly_profile_data(df, selected_months)
    monthly["month_label"] = monthly.month.map(month_label)
    labels = [month_label(m) for m in selected_months]
    profile = alt.Chart(monthly).transform_filter("isValid(datum.avg_kwh)").mark_line(point=True, strokeWidth=2.5).encode(
        x=alt.X("hour:Q", title="Hour of day (local time)", scale=alt.Scale(domain=[0, 23]),
                axis=alt.Axis(values=list(range(0,24,2))+[23], labelExpr="format(datum.value, '02d') + ':00'", labelAngle=0)),
        y=alt.Y("avg_kwh:Q", title="Average hourly consumption (kWh)", scale=alt.Scale(zero=True)),
        color=alt.Color("month_label:N", title="Month", sort=labels,
                        scale=alt.Scale(domain=labels, range=["#1f77b4", "#ff7f0e"][:len(labels)]),
                        legend=alt.Legend(orient="top")),
        detail="run:N", order="hour:Q",
        tooltip=[alt.Tooltip("month_label:N", title="Month"), alt.Tooltip("time:N", title="Hour"),
                 alt.Tooltip("avg_kwh:Q", title="Average hourly consumption (kWh)", format=".3f"),
                 alt.Tooltip("readings:Q", title="Valid readings", format="d")]
    ).properties(height=325).configure_view(stroke=None)
    st.altair_chart(profile, use_container_width=True)
    coverage_cols = st.columns(len(selected_months))
    for col, month in zip(coverage_cols, selected_months):
        readings = int((df.timestamp.dt.strftime("%Y-%m") == month).sum())
        expected = pd.Period(month, freq="M").days_in_month * 24
        col.caption(f"{month_label(month)}: {readings:,} of {expected:,} hourly readings ({100*readings/expected:.1f}% of month).")
    st.caption("Profiles are averages of available readings, not total monthly energy. Partial months and missing readings may affect comparisons; missing hours are not treated as zero.")


def find_image(prefix: str):
    img_dir = BASE_DIR / "images"
    if img_dir.exists():
        for file_path in sorted(img_dir.iterdir()):
            if file_path.is_file() and file_path.stem.lower().startswith(prefix.lower()):
                return file_path
    return None


def logo_badge_html() -> str:
    logo_file = BASE_DIR / "images" / "logo.png"
    if not logo_file.exists():
        logo_file = find_image("logo")
    if logo_file is not None:
        ext = logo_file.suffix.lower().lstrip(".")
        mime = "jpeg" if ext in ("jpg", "jpeg") else ext
        b64 = base64.b64encode(logo_file.read_bytes()).decode("utf-8")
        return (
            f'<img src="data:image/{mime};base64,{b64}" alt="{COMPANY_NAME} Logo" '
            f'style="width:148px; max-width:100%; aspect-ratio:1 / 1; height:auto; border-radius:50%; object-fit:contain; '
            f'background:#FFFFFF; padding:0; border:0; display:block; '
            f'flex-shrink:0;" />'
        )
    return ""


def team_avatar_html(prefix: str, initials: str) -> str:
    file_path = find_image(prefix)
    if file_path is not None:
        ext = file_path.suffix.lower().lstrip(".")
        mime = "jpeg" if ext in ("jpg", "jpeg") else ext
        b64 = base64.b64encode(file_path.read_bytes()).decode("utf-8")
        return (
            f'<img src="data:image/{mime};base64,{b64}" '
            f'style="width:148px; height:148px; border-radius:50%; object-fit:cover; '
            f'object-position:center top; border:0; '
            f'margin-bottom:0.9rem;" />'
        )
    return (
        f'<div style="width:148px; height:148px; border-radius:50%; background:#E2E8F0; '
        f'color:#0B1D35; font-size:2rem; font-weight:800; display:flex; align-items:center; '
        f'justify-content:center; margin:0 auto 0.9rem auto; border:0;">'
        f'{initials}</div>'
    )


# ===========================================================================
# C. PAGE STYLING & LAYOUT
# ===========================================================================
logo_path = BASE_DIR / "images" / "logo.png"
if not logo_path.exists():
    logo_path = find_image("logo")
st.set_page_config(
    page_title=f"{COMPANY_NAME} | Smart Energy Solutions",
    page_icon=str(logo_path) if logo_path else "🦉",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    .block-container {max-width:1120px; padding-top:1.8rem; padding-bottom:2.5rem;}
    .hero {position:relative; overflow:hidden; background:linear-gradient(112deg,#0B1D35 0%,#123A56 68%,#087F83 100%); color:#fff; padding:2.3rem 2.6rem;
        border-radius:0; display:flex; flex-wrap:wrap; align-items:flex-start; gap:2rem; margin-bottom:1.25rem; border-bottom:4px solid #43B9A6;}
    .hero-eyebrow {color:#A7DCD6; font-size:.76rem; font-weight:700; letter-spacing:.12em;
        text-transform:uppercase; margin-bottom:.7rem;}
    .hero h1 {color:#fff; font-size:clamp(2rem,4vw,3rem); line-height:1.1; font-weight:750; margin:0 0 .7rem;}
    .hero p {color:#E2EFF3; font-size:1.04rem; line-height:1.65; max-width:740px; margin:0;}
    .promise {display:flex; flex-wrap:wrap; gap:.8rem 1.5rem; margin-top:1.25rem;
        padding-top:1rem; border-top:1px solid #496174; font-size:.85rem; color:#D8F2EF;}
    .feature {padding:1rem .85rem .9rem 1rem; border-left:3px solid #169A95; margin:.55rem 0 1rem; min-height:140px; transition:background .18s ease;}
    .feature:hover {background:rgba(22,154,149,.075);}
    .feature.solar {border-left-color:#E8AC36;}
    .feature.analytics {border-left-color:#527CA5;}
    .feature-icon {font-size:1.65rem; display:block; margin-bottom:.45rem;}
    .step-label {color:#087F83; font-size:.76rem; text-transform:uppercase; letter-spacing:.12em; font-weight:800; margin-top:1.25rem;}
    .result-banner {background:#E7F4F0; border-left:5px solid #087F83; color:#0B1D35; padding:1.25rem 1.45rem; margin:1rem 0;}
    .result-banner.solar {background:#FFF4D9; border-color:#E8AC36;}
    .result-banner.baseline {background:#EAF0F7; border-color:#527CA5;}
    .result-banner h3 {color:#0B1D35; margin:.2rem 0; font-size:1.5rem;}
    .result-banner p {margin:0; font-size:.95rem; color:#294354;}
    .result-kicker {font-size:.74rem; font-weight:800; letter-spacing:.09em; text-transform:uppercase;}
    .hero-brand {flex:1; min-width:230px;}
    .hero-logo {flex-shrink:0; align-self:flex-start; margin-left:auto;}
    .hero-logo-fallback {font-size:3rem; line-height:1;}
    .stDownloadButton button:hover, .stButton button:hover {border-color:#087F83; color:#087F83;}

    .feature h4 {color:inherit; margin:0 0 .45rem; font-size:1.03rem; font-weight:700;}
    .feature p {color:inherit; opacity:.83; margin:0; font-size:.92rem; line-height:1.6;}
    .section-title {color:inherit; font-size:1.45rem; font-weight:700; margin:1.25rem 0 .35rem;}
    .section-sub {color:inherit; opacity:.8; font-size:.95rem; margin-bottom:.9rem;}
    .qualify-card {border-top:2px solid #16877E; border-bottom:1px solid rgba(125,145,160,.45);
        padding:1.25rem 0 1.4rem; margin:.9rem 0 1.1rem;}
    .qualify-title {color:inherit; font-size:1.3rem; font-weight:700; margin-bottom:.65rem;}
    .qualify-text {color:inherit; font-size:.97rem; line-height:1.65; margin-bottom:1.2rem;}
    .savings-highlight {display:flex; flex-wrap:wrap; gap:1.1rem 2rem; margin-bottom:.75rem;}
    .savings-pill {border-left:2px solid #16877E; padding:.2rem .9rem; flex:1; min-width:220px;}
    .savings-pill-label {font-size:.76rem; font-weight:650; text-transform:uppercase;
        letter-spacing:.05em; color:inherit; opacity:.8; margin-bottom:.35rem;}
    .savings-pill-value {font-size:1.75rem; font-weight:750; color:#087F83; line-height:1.2;}
    .result-note {font-size:.82rem; color:inherit; opacity:.8; margin:.7rem 0 1.15rem; line-height:1.5;}
    .esco-box {padding:1rem 0; border-top:1px solid rgba(125,145,160,.45); color:inherit;
        font-size:.96rem; line-height:1.6; margin:.5rem 0;}
    .cta-bar {background:#0B1D35; color:white; padding:1rem 1.2rem; border-radius:0;
        display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:.9rem;}
    .phone-btn {background:#A7DCD6; color:#0B1D35 !important; font-weight:750; font-size:1rem;
        padding:.65rem 1rem; border-radius:3px; text-decoration:none !important; display:inline-block;}
    .team-profile {padding:1rem .5rem; text-align:center;}
    .team-name {font-size:1.13rem; font-weight:750; margin-bottom:.25rem;}
    .team-role {font-size:.94rem; font-weight:600; margin-bottom:.35rem;}
    .team-exp {font-size:.85rem; opacity:.75;}
    .contact-card {padding:.6rem 0 1rem;}
    .contact-grid {display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr));
        gap:1.3rem; margin:0 0 1.25rem;}
    .contact-item {padding:.5rem 0; border-top:1px solid rgba(125,145,160,.45);}
    .contact-item-label {font-size:.75rem; font-weight:750; text-transform:uppercase;
        letter-spacing:.06em; margin-bottom:.4rem; opacity:.8;}
    .contact-item-val {font-size:.96rem; line-height:1.55; overflow-wrap:anywhere;}
    .trust-strip {background:#07565E; color:#FFFFFF; border-top:4px solid #41B7A6; padding:2rem 1.4rem 1.5rem; margin-top:2rem; text-align:center;}
    .trust-label {font-size:1.1rem; font-weight:750; color:#FFFFFF; margin-bottom:1.3rem;}
    .logo-grid {display:grid; grid-template-columns:repeat(auto-fit,minmax(125px,1fr)); gap:0; align-items:stretch;}
    .partner-logo {font-weight:700; font-size:.78rem; letter-spacing:.04em; color:#FFFFFF; padding:.75rem .45rem; border-right:1px solid rgba(255,255,255,.23); transition:transform .18s ease,background .18s ease;}
    .partner-logo:last-child {border-right:none;}
    .partner-logo:hover {background:rgba(255,255,255,.08); transform:translateY(-3px);}
    .partner-icon {display:block; font-size:1.9rem; margin-bottom:.55rem;}
    .trust-note {font-size:.76rem; color:#D1EAE8; margin-top:1.25rem;}
    @media(max-width:700px) {.partner-logo {border:0;} .hero-brand {min-width:190px;} .hero-logo {margin-left:auto;}}
    @media(prefers-reduced-motion:reduce) {.partner-logo,.feature {transition:none;} .partner-logo:hover {transform:none;}}
    div[data-testid="stMetric"] {background:transparent; padding:.5rem 0; border:0; border-radius:0;}
    div[data-testid="stMetricValue"] {white-space:normal; overflow-wrap:anywhere;}
    .stButton button, div[data-testid="stFileUploader"] section {border-radius:3px; box-shadow:none;}
    @media (max-width:700px) {.hero {padding:1.5rem; gap:1rem;} .hero img {width:100px !important;height:100px !important;}}
</style>
""", unsafe_allow_html=True)

st.markdown(f"""
<div class="hero">
  <div class="hero-brand">
    <div class="hero-eyebrow">Smart Energy Solutions • Zero Upfront Investment</div>
    <h1>{COMPANY_NAME}</h1>
    <p><strong>Lower energy bills. Smarter energy choices. Zero upfront investment.</strong>
       Upload your hourly electricity consumption to discover whether your home qualifies for
       <strong>Rooftop Solar</strong> or <strong>Battery Storage</strong>. Under our proposed ESCO model, <strong>we fund the equipment and you pay through energy savings</strong>, subject to a detailed assessment.</p>
    <div class="promise">
      <span>✓ No upfront equipment investment</span>
      <span>✓ Savings-based payments</span>
      <span>✓ Free initial assessment</span>
    </div>
  </div>
  <div class="hero-logo">{logo_badge_html() or '<span class="hero-logo-fallback">🦉</span>'}</div>
</div>

""", unsafe_allow_html=True)

BENCHMARKS = pd.read_csv(BASE_DIR / "data" / "city_benchmarks_summary.csv")
BENCHMARKS["client_size"] = BENCHMARKS.client_size.str.strip().str.title()

tab_assess, tab_about = st.tabs(["⚡ Free Energy Assessment", "🏢 About Us"])

with tab_assess:
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        st.markdown("""<div class="feature"><span class="feature-icon">💰</span><h4>We Assume the Investment</h4>
        <p>You do not need to pay for equipment or installation upfront. We fund 100%
        of the project, and you pay with the savings generated on your bill.</p></div>""",
        unsafe_allow_html=True)
    with c2:
        st.markdown("""<div class="feature solar"><span class="feature-icon">☀️ 🔋</span><h4>Rooftop Solar & Storage</h4>
        <p>We analyze your hourly consumption pattern and household size category
        to match your home with the highest-impact clean-energy technology.</p></div>""",
        unsafe_allow_html=True)
    with c3:
        st.markdown("""<div class="feature analytics"><span class="feature-icon">📊</span><h4>Data-Driven Assessment</h4>
        <p>Our initial screening uses historical city consumption profiles and Monte Carlo financial simulations.</p></div>""",
        unsafe_allow_html=True)

    st.markdown('<div class="section-title">Find your home’s energy opportunity</div>',
                unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Upload your hourly electricity consumption CSV (<code>timestamp</code> and <code>load_kwh</code>) to check your eligibility and lifetime savings potential.</div>',
                unsafe_allow_html=True)

    st.markdown('<div class="step-label">01 / Your electricity data</div>', unsafe_allow_html=True)
    file = st.file_uploader("Upload your electricity consumption (CSV)", type=["csv"],
                            help="Provide hourly readings with timestamp and load_kwh columns.")
    with st.expander("Need an example CSV format?"):
        st.caption("Choose a synthetic one-year profile to test each screening outcome. Download the CSV and upload it above. These are not actual customer records.")
        examples = {"Solar candidate": "solar", "Battery candidate": "battery", "Off-peak baseline": "baseline"}
        selected_example = st.selectbox("Example profile", list(examples))
        kind = examples[selected_example]
        st.download_button("↓ Download sample CSV", data=example_csv(kind),
                           file_name=f"sample_{kind}_hourly_consumption.csv", mime="text/csv")
    content = file.getvalue() if file is not None else None

    if content is not None:
        try:
            df = read_hourly_csv(content)
            r = classify_customer(df)
            recommendation = {
                "Rooftop Solar Candidates": "Rooftop Solar Panels",
                "Prime Battery Candidates": "Battery Energy Storage",
                "Off-Peak Baseline Users": "Energy Use Review"
            }[r["segment"]]

            st.markdown('<div class="step-label">02 / Your energy opportunity</div>', unsafe_allow_html=True)
            style, symbol = {"Rooftop Solar Candidates": ("solar", "☀️"),
                             "Prime Battery Candidates": ("battery", "🔋"),
                             "Off-Peak Baseline Users": ("baseline", "🌙")}[r["segment"]]
            st.markdown(f"""<div class="result-banner {style}">
                <div class="result-kicker">Initial screening · Potential solution</div>
                <h3>{symbol} {recommendation}</h3><p>Household size category: <strong>{r['size']}</strong></p>
            </div>""", unsafe_allow_html=True)
            a, b, c = st.columns(3)
            consumption_label, consumption_value, consumption_note = measured_consumption(df)
            a.metric(consumption_label, f"{consumption_value:,.0f} kWh", help=consumption_note)
            b.metric("Data coverage", f"{r['coverage']:.1f}%", help=f"{r['span_days']:,.0f} calendar days in the uploaded period.")
            c.metric("Hourly readings", f"{r['observations']:,}")
            st.caption(consumption_note)
            st.caption(f"Screening annualized consumption: {r['annual_kwh']:,.0f} kWh/year (mean hourly consumption × 8,760). Used for household size classification, not a measured annual total.")

            peer = BENCHMARKS[
                (BENCHMARKS.segment == r["segment"]) &
                (BENCHMARKS.client_size == r["size"])
            ]

            if r["segment"] == "Off-Peak Baseline Users":
                st.info(
                    f"Your consumption pattern falls into **Off-Peak Baseline Users**, a segment associated with a larger relative share of costs outside the daytime and evening peak windows. "
                    f"This is not a finding that a battery or solar investment would necessarily be unprofitable. Please **get a free consultation with a specialist** "
                    f"at **{SALES_REP_PHONE}** for a personalized tariff review."
                )
            elif not peer.empty:
                x = peer.iloc[0]
                st.markdown(f"""
                <div class="qualify-card">
                  <div class="qualify-title">
                    Your home is a candidate for {recommendation}.
                  </div>
                  <div class="qualify-text">
                    Our historical Montevideo analysis evaluated households in the same consumption segment and size category.
                    In our analysis, <strong>{x.pct_clients_prob_gt80:.1f}%</strong> of {int(x.total_clients):,} comparable households
                    demonstrated at least an 80% modeled probability of a positive net present value (NPV),
                    The average of their household-level median NPVs was <strong>${x.mean_npv_usd:,.2f} USD</strong>.
                    A personalized assessment is needed before deciding whether the investment is viable.
                  </div>
                  <div class="savings-highlight">
                    <div class="savings-pill">
                      <div class="savings-pill-label">Highest historical peer median NPV</div>
                      <div class="savings-pill-value">${x.max_npv_usd:,.2f} USD</div>
                    </div>
                    <div class="savings-pill">
                      <div class="savings-pill-label">Comparable homes with ≥80% probability of positive NPV</div>
                      <div class="savings-pill-value">{x.pct_clients_prob_gt80:.1f}% of cases</div>
                    </div>
                  </div>
                  <div class="result-note">Based on historical peer-group simulations (12 years for batteries; 23 years for solar), using financial scenario rates of $0.063/$0.129/$0.331 per kWh and weekday peak pricing. These differ from the screening rates. The highest value and average describe peer results, not the uploaded home. They are neither guaranteed savings nor a personalized quote. Project NPV is not necessarily the household’s net benefit under an ESCO contract.</div>
                  <div class="esco-box">
                    <strong>Our proposed ESCO model:</strong> You do not need to assume
                    the initial investment. As an Energy Service Company (ESCO), <strong>we make the investment for you</strong>,
                    handle installation and maintenance, and <strong>you pay with the savings</strong> generated on your bill, subject to project-specific contract terms.
                  </div>
                  <div class="cta-bar">
                    <div>
                      <div style="font-size: .8rem; color: #94A3B8; letter-spacing: .06em; text-transform: uppercase;">
                        Next Step
                      </div>
                      <div style="font-size: 1.08rem; font-weight: 700;">
                        Get a free consultation with a specialist:
                      </div>
                    </div>
                    <a class="phone-btn" href="tel:{SALES_REP_PHONE_RAW}">
                      📞 {SALES_REP_PHONE}
                    </a>
                  </div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown('<div class="step-label">03 / Understand your electricity use</div>', unsafe_allow_html=True)
            st.markdown("#### Your daily electricity pattern")
            st.caption("Explore your average hourly demand and how it relates to the tariff assumed by our model. Hover over a dot for details.")
            view = st.radio("Chart view", ["Electricity demand", "Estimated energy cost"], horizontal=True)
            period = st.radio("Days to include", ["All days", "Weekdays", "Weekends"], horizontal=True)
            selected = df if period == "All days" else df[df.timestamp.dt.dayofweek < 5] if period == "Weekdays" else df[df.timestamp.dt.dayofweek >= 5]
            if selected.empty:
                st.info("No readings for the selected days.")
            else:
                chart_data = selected.groupby("hour", as_index=False).kwh.mean()
                chart_data["rate"] = HOURLY_RATES[chart_data.hour.to_numpy()]
                chart_data["cost"] = chart_data.kwh * chart_data.rate
                chart_data["period"] = pd.Series(HOURLY_FEATURES[chart_data.hour.to_numpy()], index=chart_data.index).map({"peak_cost_share": "Evening peak", "daytime_cost_share": "Daytime", "other_hours_cost_share": "Other hours"})
                metric = "kwh" if view == "Electricity demand" else "cost"
                ytitle = "Average hourly consumption (kWh)" if metric == "kwh" else "Average hourly energy cost (USD)"
                base = alt.Chart(chart_data).encode(
                    x=alt.X("hour:O", title="Hour of day", sort=list(range(24)), axis=alt.Axis(labelAngle=0)),
                    y=alt.Y(f"{metric}:Q", title=ytitle, scale=alt.Scale(zero=True)),
                    color=alt.Color("period:N", title="Model time window", scale=alt.Scale(domain=["Other hours","Daytime","Evening peak"], range=["#527CA5","#159A91","#E8AC36"])),
                    tooltip=[alt.Tooltip("hour:O", title="Hour"),alt.Tooltip("kwh:Q",title="Average kWh",format=".3f"),alt.Tooltip("rate:Q",title="Model rate (USD/kWh)",format=".3f"),alt.Tooltip("cost:Q",title="Average cost (USD)",format=".3f")]
                )
                stems = base.mark_rule(strokeWidth=2.4).encode(y2=alt.datum(0))
                dots = base.mark_circle(size=115, opacity=1)
                chart = (stems + dots).properties(height=300).configure_view(stroke=None)
                st.altair_chart(chart, use_container_width=True)
                st.caption("Cost view uses classification rates every day: $0.061/kWh (00:00–07:00), $0.129/kWh (07:00–18:00 and 22:00–24:00), and $0.301/kWh (18:00–22:00). Financial benchmarks use a separate tariff scenario. Neither is a verified current tariff or a full electricity bill.")
            render_customer_charts(df)
            if r["segment"] == "Prime Battery Candidates":
                render_battery_chart(df)
            elif r["segment"] == "Rooftop Solar Candidates":
                render_solar_chart(df)

            if r["span_days"] < 365 or r["coverage"] < 99.9:
                st.warning("The uploaded data covers less than a full year or has missing readings. Results are preliminary.")

        except (ValueError, KeyError, TypeError) as exc:
            st.error(f"We couldn't assess this file: {exc}")

with tab_about:
    st.markdown(f"## About {COMPANY_NAME}")
    st.write(
        f"**{COMPANY_NAME}** is an Energy Service Company (ESCO) that helps households reduce "
        "their electricity bills without upfront equipment investment under the proposed ESCO model."
    )
    st.markdown("""
- **You Do Not Assume the Investment:** We fund 100% of the solar panels or battery storage system, including engineering, permitting, and maintenance.
- **You Pay With the Savings:** Your project is financed directly out of the verified electricity savings generated over the lifetime of the system.
- **Tailored to Your Home:** We match your hourly electricity profile and household size category against city-wide benchmarks so you only move forward when the numbers work in your favor.
    """)

    st.divider()
    st.markdown('<div class="section-title">Meet Our Team</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">Specialists in electrical distribution, energy transition, and enterprise systems.</div>',
        unsafe_allow_html=True,
    )

    cols = st.columns(3, gap="large")
    for col, member in zip(cols, TEAM_MEMBERS):
        with col:
            avatar = team_avatar_html(member["prefix"], member["initials"])
            st.markdown(
                f"""
                <div class="team-profile">
                    {avatar}
                    <div class="team-name">
                        {member['name']}
                    </div>
                    <div class="team-role">
                        {member['role']}
                    </div>
                    <span class="team-exp">
                        {member['experience']}
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.divider()
    st.markdown('<div class="section-title">Contact Us & Free Consultation</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">Reach our Montevideo office or speak directly with an energy specialist to evaluate your home.</div>',
        unsafe_allow_html=True,
    )
    st.markdown(f"""
<div class="contact-card">
  <div class="contact-grid">
    <div class="contact-item">
      <div class="contact-item-label">📍 Headquarters (Uruguay)</div>
      <div class="contact-item-val">{COMPANY_ADDRESS}</div>
    </div>
    <div class="contact-item">
      <div class="contact-item-label">✉️ Email</div>
      <div class="contact-item-val">
        <a href="mailto:{COMPANY_EMAIL}" style="color:inherit; font-weight:650;">{COMPANY_EMAIL}</a>
      </div>
    </div>
    <div class="contact-item">
      <div class="contact-item-label">🕒 Office Hours</div>
      <div class="contact-item-val">{COMPANY_HOURS}</div>
    </div>
  </div>
  <div class="cta-bar">
    <div>
      <div style="font-size: .8rem; color: #94A3B8; letter-spacing: .06em; text-transform: uppercase;">
        Free Specialist Consultation
      </div>
      <div style="font-size: 1.08rem; font-weight: 700;">
        Get a free consultation with a specialist:
      </div>
    </div>
    <a class="phone-btn" href="tel:{SALES_REP_PHONE_RAW}">
      📞 {SALES_REP_PHONE}
    </a>
  </div>
</div>
""", unsafe_allow_html=True)

# Shared footer, visible below both tabs
st.markdown("""
<div class="trust-strip">
  <div class="trust-label">Illustrative Industry Partners</div>
  <div class="logo-grid">
    <div class="partner-logo"><span class="partner-icon">🏭</span>ZONAMERICA LOGISTICS</div>
    <div class="partner-logo"><span class="partner-icon">🏥</span>MÉDICA URUGUAYA</div>
    <div class="partner-logo"><span class="partner-icon">🛒</span>TIENDA INGLESA</div>
    <div class="partner-logo"><span class="partner-icon">🏢</span>WTC MONTEVIDEO</div>
    <div class="partner-logo"><span class="partner-icon">🏨</span>HOTEL CARRASCO</div>
  </div>
  <div class="trust-note">Illustrative names for the academic prototype; not verified clients or endorsements.</div>
</div>
""", unsafe_allow_html=True)
st.caption("Rice Owl Energy | Academic demonstration. Contact details and commercial terms are illustrative unless independently verified.")
