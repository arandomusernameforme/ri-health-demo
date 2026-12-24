from __future__ import annotations
import io
import numpy as np
import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from scipy.optimize import linprog
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

COUNTIES = [
    "Providence", "Kent", "Washington", "Newport", "Bristol"
]
FACILITIES = [
    ("RI001", "Providence"), ("RI002", "Providence"),
    ("RI003", "Kent"), ("RI004", "Washington"),
    ("RI005", "Newport"), ("RI006", "Bristol"),
]

def make_demo_demand(seed: int = 17, months: int = 48) -> pd.DataFrame:
    """Create explicitly synthetic monthly facility/service demand."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end=pd.Timestamp.today().to_period("M").to_timestamp(),
                          periods=months, freq="MS")
    rows = []
    service_base = {"Emergency": 460, "Primary Care": 700, "Pediatrics": 280}
    for facility_id, county in FACILITIES:
        facility_factor = rng.uniform(0.65, 1.35)
        for service, base in service_base.items():
            phase = rng.uniform(0, 2*np.pi)
            for i, month in enumerate(dates):
                seasonal = 1 + 0.12 * np.sin(2*np.pi*i/12 + phase)
                trend = 1 + 0.0015*i
                noise = rng.normal(0, 0.07)
                visits = max(0, int(base * facility_factor * seasonal * trend * (1+noise)))
                rows.append({
                    "month": month, "facility_id": facility_id,
                    "county": county, "service_line": service, "visits": visits
                })
    return pd.DataFrame(rows)

def make_demo_workforce(seed: int = 23) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    occupations = ["Registered Nurse", "Physician", "Medical Assistant"]
    rows = []
    for facility_id, county in FACILITIES:
        for occupation in occupations:
            needed = float(rng.integers(8, 31))
            available = max(0.0, needed * float(rng.uniform(0.72, 1.08)))
            rows.append({
                "facility_id": facility_id, "county": county,
                "occupation": occupation, "fte_available": round(available, 1),
                "fte_needed": round(needed, 1)
            })
    return pd.DataFrame(rows)

def make_demo_allocation(seed: int = 31) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for facility_id, county in FACILITIES:
        need = float(rng.integers(40, 120))
        available = float(rng.integers(25, 130))
        rows.append({
            "facility_id": facility_id, "county": county,
            "resource": "General supply units",
            "available_units": available, "need_units": need
        })
    return pd.DataFrame(rows)


FDA_URL = "https://api.fda.gov/drug/shortages.json"

def fetch_fda_shortages(limit: int = 100) -> pd.DataFrame:
    """Fetch a bounded sample of FDA-listed national drug-shortage records."""
    response = requests.get(FDA_URL, params={"limit": min(max(limit, 1), 100)}, timeout=25)
    response.raise_for_status()
    payload = response.json()
    results = payload.get("results", [])
    if not results:
        return pd.DataFrame()
    df = pd.json_normalize(results)
    preferred = [
        "generic_name", "brand_name", "dosage_form", "strength",
        "presentation", "company", "availability", "status",
        "update_type", "initial_posting_date", "change_date",
        "discontinued_date", "shortage_reason"
    ]
    available = [c for c in preferred if c in df.columns]
    if available:
        df = df[available]
    return df


REQUIRED = {"month", "facility_id", "service_line", "visits"}

def validate_demand(df: pd.DataFrame) -> pd.DataFrame:
    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError(f"Demand CSV is missing columns: {', '.join(sorted(missing))}")
    out = df.copy()
    out["month"] = pd.to_datetime(out["month"], errors="coerce")
    out["visits"] = pd.to_numeric(out["visits"], errors="coerce")
    out = out.dropna(subset=["month", "facility_id", "service_line", "visits"])
    out = out[out["visits"] >= 0]
    out["month"] = out["month"].dt.to_period("M").dt.to_timestamp()
    out = out.groupby(["month", "facility_id", "service_line"], as_index=False)["visits"].sum()
    return out.sort_values("month")

def _features(series: pd.Series) -> pd.DataFrame:
    x = pd.DataFrame({"y": series.astype(float)})
    x["month_num"] = x.index.month
    x["time_idx"] = np.arange(len(x))
    for lag in [1, 2, 3, 12]:
        x[f"lag_{lag}"] = x["y"].shift(lag)
    x["rolling_3"] = x["y"].shift(1).rolling(3).mean()
    return x.dropna()

def _wape(actual, predicted) -> float:
    denom = float(np.abs(actual).sum())
    return float(np.abs(np.asarray(actual)-np.asarray(predicted)).sum()/denom*100) if denom else float("nan")

def forecast_one_group(group: pd.DataFrame, horizon: int = 3) -> tuple[pd.DataFrame, dict]:
    s = group.set_index("month")["visits"].sort_index().asfreq("MS")
    s = s.interpolate(limit_direction="both")
    if len(s) < 18:
        raise ValueError("At least 18 monthly observations are required for this forecasting model.")
    features = _features(s)
    if len(features) < 8:
        raise ValueError("Not enough usable lagged observations.")
    split = max(6, int(len(features)*0.8))
    train, test = features.iloc[:split], features.iloc[split:]
    if test.empty:
        raise ValueError("Not enough observations for a chronological test set.")
    model = RandomForestRegressor(
        n_estimators=250, max_depth=6, min_samples_leaf=2,
        random_state=42, n_jobs=-1
    )
    model.fit(train.drop(columns="y"), train["y"])
    pred = model.predict(test.drop(columns="y"))
    actual = test["y"].to_numpy()
    rf_mae = mean_absolute_error(actual, pred)
    rf_wape = _wape(actual, pred)

    # Seasonal-naive benchmark: use the value from 12 months earlier.
    test_dates = test.index
    baseline = []
    for dt in test_dates:
        prior = dt - pd.DateOffset(months=12)
        baseline.append(float(s.loc[prior]) if prior in s.index else float(s.loc[:dt].iloc[-1]))
    base_mae = mean_absolute_error(actual, baseline)
    base_wape = _wape(actual, baseline)

    # Refit and recursively forecast future months.
    full = _features(s)
    final_model = RandomForestRegressor(
        n_estimators=250, max_depth=6, min_samples_leaf=2,
        random_state=42, n_jobs=-1
    )
    final_model.fit(full.drop(columns="y"), full["y"])
    history = s.astype(float)
    future_rows = []
    for _ in range(horizon):
        dt = history.index[-1] + pd.offsets.MonthBegin(1)
        vals = {
            "month_num": dt.month,
            "time_idx": len(history),
            "lag_1": float(history.iloc[-1]),
            "lag_2": float(history.iloc[-2]),
            "lag_3": float(history.iloc[-3]),
            "lag_12": float(history.iloc[-12]),
            "rolling_3": float(history.iloc[-3:].mean())
        }
        estimate = max(0.0, float(final_model.predict(pd.DataFrame([vals]))[0]))
        future_rows.append({"month": dt, "forecast_visits": estimate})
        history.loc[dt] = estimate

    forecast = pd.DataFrame(future_rows)
    metrics = {
        "model": "Random Forest",
        "test_months": len(test),
        "random_forest_mae": float(rf_mae),
        "random_forest_wape_pct": rf_wape,
        "seasonal_naive_mae": float(base_mae),
        "seasonal_naive_wape_pct": base_wape,
        "beats_baseline_wape": bool(rf_wape < base_wape)
    }
    return forecast, metrics

def run_forecasts(df: pd.DataFrame, horizon: int = 3):
    clean = validate_demand(df)
    forecasts, metrics = [], []
    for (facility, service), group in clean.groupby(["facility_id", "service_line"]):
        try:
            fc, met = forecast_one_group(group, horizon=horizon)
            fc["facility_id"] = facility
            fc["service_line"] = service
            forecasts.append(fc)
            met.update({"facility_id": facility, "service_line": service})
            metrics.append(met)
        except ValueError as exc:
            metrics.append({
                "facility_id": facility, "service_line": service,
                "error": str(exc)
            })
    forecast_df = pd.concat(forecasts, ignore_index=True) if forecasts else pd.DataFrame()
    metrics_df = pd.DataFrame(metrics)
    return clean, forecast_df, metrics_df


REQUIRED_WORKFORCE = {"facility_id", "county", "occupation", "fte_available", "fte_needed"}

def validate_workforce(df: pd.DataFrame) -> pd.DataFrame:
    missing = REQUIRED_WORKFORCE - set(df.columns)
    if missing:
        raise ValueError(f"Workforce CSV is missing columns: {', '.join(sorted(missing))}")
    out = df.copy()
    for c in ["fte_available", "fte_needed"]:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out = out.dropna(subset=["facility_id", "county", "occupation", "fte_available", "fte_needed"])
    out = out[(out["fte_available"] >= 0) & (out["fte_needed"] >= 0)]
    out["fte_gap"] = (out["fte_needed"] - out["fte_available"]).clip(lower=0)
    out["coverage_pct"] = out.apply(
        lambda r: 100*r["fte_available"]/r["fte_needed"] if r["fte_needed"] > 0 else 100,
        axis=1
    )
    return out

def workforce_summary(df: pd.DataFrame) -> pd.DataFrame:
    clean = validate_workforce(df)
    return clean.groupby(["county", "occupation"], as_index=False).agg(
        available_fte=("fte_available", "sum"),
        needed_fte=("fte_needed", "sum"),
        estimated_gap_fte=("fte_gap", "sum")
    )


REQUIRED_ALLOCATION = {"facility_id", "county", "resource", "available_units", "need_units"}

def optimize_allocation(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    missing = REQUIRED_ALLOCATION - set(df.columns)
    if missing:
        raise ValueError(f"Allocation CSV is missing columns: {', '.join(sorted(missing))}")
    d = df.copy()
    for c in ["available_units", "need_units"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=list(REQUIRED_ALLOCATION))
    d = d[(d["available_units"] >= 0) & (d["need_units"] >= 0)]
    if d.empty:
        raise ValueError("No valid allocation rows.")
    # Independent scenario by resource type. Each available unit can be assigned
    # to at most one facility. Shortfall variables are penalized in the objective.
    results = []
    for resource, g in d.groupby("resource"):
        g = g.reset_index(drop=True)
        n = len(g)
        total_supply = float(g["available_units"].sum())
        # Variables: allocations x_i, unmet need u_i.
        # Minimize sum(u_i), subject to x_i + u_i >= need_i and sum(x_i)<= supply.
        c = np.concatenate([np.zeros(n), np.ones(n)])
        A_ub, b_ub = [], []
        supply_row = np.concatenate([np.ones(n), np.zeros(n)])
        A_ub.append(supply_row); b_ub.append(total_supply)
        for i in range(n):
            row = np.zeros(2*n)
            row[i] = -1
            row[n+i] = -1
            A_ub.append(row); b_ub.append(-float(g.loc[i, "need_units"]))
        bounds = [(0, None)]*n + [(0, None)]*n
        res = linprog(c, A_ub=np.array(A_ub), b_ub=np.array(b_ub),
                      bounds=bounds, method="highs")
        if not res.success:
            raise RuntimeError(f"Allocation optimization failed for {resource}: {res.message}")
        g["scenario_allocated_units"] = res.x[:n]
        g["scenario_unmet_units"] = res.x[n:]
        g["baseline_unmet_units"] = (g["need_units"]-g["available_units"]).clip(lower=0)
        g["scenario_coverage_pct"] = np.where(
            g["need_units"] > 0,
            100*g["scenario_allocated_units"]/g["need_units"], 100
        )
        results.append(g)
    out = pd.concat(results, ignore_index=True)
    summary = {
        "total_need": float(out["need_units"].sum()),
        "total_available": float(out["available_units"].sum()),
        "baseline_unmet": float(out["baseline_unmet_units"].sum()),
        "scenario_unmet": float(out["scenario_unmet_units"].sum()),
        "note": "This mathematical scenario assumes resources are fungible and transferable within each resource category. Real logistics, eligibility, safety stock, contracts, travel time, and clinical constraints are not represented."
    }
    return out, summary



st.set_page_config(page_title="RI Healthcare Resource Intelligence", page_icon="🏥", layout="wide")

st.title("Rhode Island Healthcare Resource Intelligence")
st.caption("Statewide research prototype | Demand • Workforce • Supply risk • Allocation")
st.warning(
    "Research prototype only. Demo datasets are synthetic. FDA shortage records are national, "
    "not Rhode Island facility inventory. Do not use outputs for clinical or operational decisions."
)

def csv_download(df: pd.DataFrame, filename: str, label: str):
    st.download_button(label, df.to_csv(index=False).encode("utf-8"), filename, "text/csv")

with st.sidebar:
    st.header("Data mode")
    mode = st.radio("Choose data", ["Synthetic demonstration data", "Upload aggregate CSV data"])
    st.caption("Never upload patient-identifiable, protected health, or confidential personnel data.")
    horizon = st.selectbox("Forecast horizon (months)", [1, 2, 3, 6], index=2)

if mode == "Synthetic demonstration data":
    demand = make_demo_demand()
    workforce = make_demo_workforce()
    allocation = make_demo_allocation()
    st.info("You are viewing reproducible synthetic data. It is not real Rhode Island facility data.")
else:
    st.subheader("Upload aggregate data")
    c1, c2, c3 = st.columns(3)
    with c1:
        demand_file = st.file_uploader("Demand CSV", type=["csv"], key="demand")
    with c2:
        workforce_file = st.file_uploader("Workforce CSV", type=["csv"], key="workforce")
    with c3:
        allocation_file = st.file_uploader("Allocation CSV", type=["csv"], key="allocation")
    demand = pd.read_csv(demand_file) if demand_file else pd.DataFrame()
    workforce = pd.read_csv(workforce_file) if workforce_file else pd.DataFrame()
    allocation = pd.read_csv(allocation_file) if allocation_file else pd.DataFrame()

st.divider()
tab_overview, tab_demand, tab_workforce, tab_supply, tab_allocation, tab_data = st.tabs([
    "Overview", "Patient demand", "Workforce", "Drug shortages", "Allocation", "Data & methodology"
])

with tab_overview:
    st.subheader("Statewide overview")
    a, b, c, d = st.columns(4)
    facility_count = demand["facility_id"].nunique() if not demand.empty and "facility_id" in demand else 0
    a.metric("Facilities in selected data", facility_count)
    b.metric("Demand observations", len(demand))
    c.metric("Workforce records", len(workforce))
    d.metric("Allocation records", len(allocation))
    if not demand.empty and {"month", "visits"}.issubset(demand.columns):
        dd = validate_demand(demand)
        monthly = dd.groupby("month", as_index=False)["visits"].sum()
        st.plotly_chart(px.line(monthly, x="month", y="visits", title="Historical monthly visits (selected data)"), use_container_width=True)
    st.markdown("**Current data status**")
    st.write({
        "Demand": "Synthetic demo" if mode.startswith("Synthetic") else ("Uploaded" if not demand.empty else "Not supplied"),
        "Workforce": "Synthetic demo" if mode.startswith("Synthetic") else ("Uploaded" if not workforce.empty else "Not supplied"),
        "Allocation": "Synthetic demo" if mode.startswith("Synthetic") else ("Uploaded" if not allocation.empty else "Not supplied"),
        "FDA": "Retrieved separately in Drug shortages tab"
    })

with tab_demand:
    st.subheader("Patient demand forecasting")
    if demand.empty:
        st.info("Select synthetic demo data or upload a demand CSV.")
    else:
        try:
            clean, forecasts, metrics = run_forecasts(demand, horizon=horizon)
            st.caption("Forecasts are grouped by facility and service line. Evaluation uses a chronological holdout.")
            hist = clean.groupby("month", as_index=False)["visits"].sum()
            st.plotly_chart(px.line(hist, x="month", y="visits", title="Historical monthly demand"), use_container_width=True)
            if not forecasts.empty:
                future = forecasts.groupby("month", as_index=False)["forecast_visits"].sum()
                st.plotly_chart(px.line(future, x="month", y="forecast_visits", markers=True,
                                        title=f"Aggregate forecast: next {horizon} month(s)"), use_container_width=True)
                st.dataframe(forecasts, use_container_width=True)
                csv_download(forecasts, "demand_forecasts.csv", "Download forecasts")
            st.subheader("Out-of-sample evaluation")
            st.dataframe(metrics, use_container_width=True)
            if "beats_baseline_wape" in metrics:
                st.caption("beats_baseline_wape compares the Random Forest WAPE with the seasonal-naive WAPE. Lower is better.")
        except Exception as e:
            st.error(str(e))

with tab_workforce:
    st.subheader("Workforce availability indicators")
    if workforce.empty:
        st.info("Select synthetic demo data or upload a workforce CSV.")
    else:
        try:
            clean_w = validate_workforce(workforce)
            summary = workforce_summary(clean_w)
            total_gap = clean_w["fte_gap"].sum()
            x, y, z = st.columns(3)
            x.metric("Available FTE", f"{clean_w['fte_available'].sum():,.1f}")
            y.metric("Estimated required FTE", f"{clean_w['fte_needed'].sum():,.1f}")
            z.metric("Estimated FTE gap", f"{total_gap:,.1f}")
            st.plotly_chart(px.bar(summary, x="county", y="estimated_gap_fte", color="occupation",
                                   barmode="group", title="Estimated FTE gap by county and occupation"),
                            use_container_width=True)
            st.dataframe(clean_w, use_container_width=True)
            csv_download(clean_w, "workforce_gap_analysis.csv", "Download workforce analysis")
            st.caption("These are only as reliable as the uploaded FTE definitions. Licensed-provider counts alone are not shift availability.")
        except Exception as e:
            st.error(str(e))

with tab_supply:
    st.subheader("FDA-listed drug shortage monitoring")
    st.write("This view retrieves national records from the FDA openFDA Drug Shortages API.")
    if st.button("Refresh FDA shortage records"):
        with st.spinner("Contacting openFDA..."):
            try:
                st.session_state["fda_data"] = fetch_fda_shortages(limit=100)
                st.session_state["fda_error"] = None
            except Exception as e:
                st.session_state["fda_error"] = str(e)
    if "fda_error" in st.session_state and st.session_state["fda_error"]:
        st.error(f"FDA request failed: {st.session_state['fda_error']}")
    if "fda_data" in st.session_state:
        fda_df = st.session_state["fda_data"]
        st.metric("Records returned", len(fda_df))
        if not fda_df.empty:
            search = st.text_input("Filter records by drug, company, or status")
            view = fda_df.copy()
            if search:
                mask = view.astype(str).apply(lambda col: col.str.contains(search, case=False, na=False)).any(axis=1)
                view = view[mask]
            st.dataframe(view, use_container_width=True)
            csv_download(view, "fda_national_shortage_records.csv", "Download FDA records")
    else:
        st.info("Press Refresh to retrieve the current national FDA records.")
    st.caption("FDA records are not facility-level stock data and cannot confirm local availability. Verify directly with suppliers and facilities.")

with tab_allocation:
    st.subheader("Resource allocation scenario")
    st.write("The optimizer reallocates a shared pool within each resource category to minimize total unmet need.")
    if allocation.empty:
        st.info("Select synthetic demo data or upload an allocation CSV.")
    else:
        try:
            result, summary = optimize_allocation(allocation)
            p, q, r = st.columns(3)
            p.metric("Total need", f"{summary['total_need']:,.1f}")
            q.metric("Available pool", f"{summary['total_available']:,.1f}")
            r.metric("Scenario unmet need", f"{summary['scenario_unmet']:,.1f}",
                     delta=f"{summary['scenario_unmet']-summary['baseline_unmet']:,.1f} vs baseline",
                     delta_color="inverse")
            st.plotly_chart(px.bar(result, x="facility_id",
                                   y=["baseline_unmet_units", "scenario_unmet_units"],
                                   barmode="group", title="Baseline vs optimized scenario unmet need"),
                            use_container_width=True)
            st.dataframe(result, use_container_width=True)
            csv_download(result, "allocation_scenario.csv", "Download allocation scenario")
            st.warning(summary["note"])
        except Exception as e:
            st.error(str(e))

with tab_data:
    st.subheader("Data templates")
    st.write("Download templates, populate them with de-identified aggregate data, then select Upload aggregate CSV data.")
    demand_template = pd.DataFrame(columns=["month", "facility_id", "service_line", "visits"])
    workforce_template = pd.DataFrame(columns=["facility_id", "county", "occupation", "fte_available", "fte_needed"])
    allocation_template = pd.DataFrame(columns=["facility_id", "county", "resource", "available_units", "need_units"])
    c1, c2, c3 = st.columns(3)
    with c1: csv_download(demand_template, "demand_template.csv", "Demand CSV template")
    with c2: csv_download(workforce_template, "workforce_template.csv", "Workforce CSV template")
    with c3: csv_download(allocation_template, "allocation_template.csv", "Allocation CSV template")
    st.markdown("**Model evaluation**")
    st.write("The demand module reports MAE and WAPE on a chronological holdout. Compare all candidate models against simple baselines. Do not report synthetic-data metrics as evidence of real-world accuracy.")
    st.markdown("**Official source references**")
    st.markdown("- [FDA openFDA Drug Shortages API](https://open.fda.gov/apis/drug/drugshortages/)")
    st.markdown("- [CMS Hospital General Information](https://data.cms.gov/provider-data/dataset/xubh-q36u)")
    st.markdown("- [CMS API documentation](https://data.cms.gov/api-docs)")
    st.markdown("- [HRSA Area Health Resources Files](https://data.hrsa.gov/topics/health-workforce/ahrf)")
    st.markdown("- [Rhode Island Department of Health](https://health.ri.gov/)")
    st.markdown("- [Rhode Island EOHHS](https://eohhs.ri.gov/)")
