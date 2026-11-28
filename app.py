import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path

# ---------------------------------------------------------
# 1. PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="UAC System Capacity & Care Load Analytics",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("UAC System Capacity & Care Load Analytics")
st.markdown(
    "Healthcare systems analytics framework monitoring intake, transfers, "
    "active care load, and sponsor discharges across CBP and HHS."
)

# ---------------------------------------------------------
# 2. DATA GENERATION & COLUMN NORMALIZATION
# ---------------------------------------------------------
@st.cache_data
def generate_sample_data():
    """Generates realistic 2023-2025 daily UAC pipeline data as fallback."""
    np.random.seed(42)
    dates = pd.date_range(start="2023-01-01", end="2025-12-31", freq="D")
    n = len(dates)

    seasonal = 120 * np.sin(2 * np.pi * np.arange(n) / 365.25)
    apprehended = np.clip(np.random.normal(350, 60, n) + seasonal, 100, 800).astype(int)

    cbp_custody = np.zeros(n, dtype=int)
    transfers_out = np.zeros(n, dtype=int)
    hhs_care = np.zeros(n, dtype=int)
    discharges = np.zeros(n, dtype=int)

    cbp_custody[0] = 1200
    hhs_care[0] = 8500

    for i in range(n):
        if i > 0:
            cbp_custody[i] = cbp_custody[i - 1] + apprehended[i]
            hhs_care[i] = hhs_care[i - 1]

        transfer_rate = np.random.uniform(0.22, 0.35)
        transfers_out[i] = min(cbp_custody[i], int(cbp_custody[i] * transfer_rate))
        cbp_custody[i] -= transfers_out[i]
        hhs_care[i] += transfers_out[i]

        discharge_rate = np.random.uniform(0.032, 0.048)
        discharges[i] = min(hhs_care[i], int(hhs_care[i] * discharge_rate))
        hhs_care[i] -= discharges[i]

    return pd.DataFrame({
        "Date": dates,
        "Children apprehended and placed in CBP custody": apprehended,
        "Children in CBP custody": cbp_custody,
        "Children transferred out of CBP custody": transfers_out,
        "Children in HHS Care": hhs_care,
        "Children discharged from HHS Care": discharges,
    })


def normalize_columns(raw_df):
    """Automatically maps CSV columns using keyword matching and displays diagnostics if mismatched."""
    df = raw_df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    # Check if the first row is actually the header (common in Excel/government exports)
    if any("unnamed" in c.lower() for c in df.columns):
        df.columns = [str(v).strip() for v in df.iloc[0]]
        df = df[1:].reset_index(drop=True)

    col_mapping = {}
    for col in df.columns:
        c_low = col.lower()
        if "date" in c_low:
            col_mapping[col] = "Date"
        elif "apprehend" in c_low or "intake" in c_low:
            col_mapping[col] = "Children apprehended and placed in CBP custody"
        elif "transfer" in c_low:
            col_mapping[col] = "Children transferred out of CBP custody"
        elif "discharge" in c_low or "sponsor" in c_low:
            col_mapping[col] = "Children discharged from HHS Care"
        elif "cbp" in c_low and ("custody" in c_low or "care" in c_low or "in " in c_low):
            col_mapping[col] = "Children in CBP custody"
        elif "hhs" in c_low and ("care" in c_low or "custody" in c_low or "in " in c_low):
            col_mapping[col] = "Children in HHS Care"

    df = df.rename(columns=col_mapping)

    required_cols = [
        "Date",
        "Children apprehended and placed in CBP custody",
        "Children in CBP custody",
        "Children transferred out of CBP custody",
        "Children in HHS Care",
        "Children discharged from HHS Care",
    ]

    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        st.error("Column Name Mismatch Detected!")
        st.write("**Missing expected columns:**", missing)
        st.write("**Actual columns found in your CSV:**", list(raw_df.columns))
        st.dataframe(raw_df.head(5))
        st.stop()

    # Clean commas and convert numeric columns
    for col in required_cols:
        if col != "Date":
            df[col] = (
                df[col]
                .astype(str)
                .str.replace(",", "", regex=False)
                .str.strip()
            )
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    return df


def process_and_validate_data(raw_df):
    """Performs ingestion structuring, validation, and derived metric calculation."""
    df = normalize_columns(raw_df)

    # Chronological structuring & complete daily index
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).sort_values("Date").reset_index(drop=True)

    duplicate_dates = df["Date"].duplicated().sum()
    df = df.drop_duplicates(subset=["Date"], keep="last")

    full_idx = pd.date_range(df["Date"].min(), df["Date"].max(), freq="D")
    missing_dates = len(full_idx.difference(df["Date"]))
    df = df.set_index("Date").reindex(full_idx).rename_axis("Date").reset_index()

    # Interpolate numeric gaps after reindexing for continuity
    num_cols = [c for c in df.columns if c != "Date"]
    df[num_cols] = df[num_cols].interpolate(method="linear").fillna(0)

    # Logical constraint checks
    transfer_anomalies = (
        df["Children transferred out of CBP custody"]
        > (df["Children in CBP custody"] + df["Children apprehended and placed in CBP custody"])
    ).sum()
    discharge_anomalies = (
        df["Children discharged from HHS Care"]
        > (df["Children in HHS Care"] + df["Children transferred out of CBP custody"])
    ).sum()

    # Derived Healthcare Capacity Metrics
    df["Total System Load"] = df["Children in CBP custody"] + df["Children in HHS Care"]
    df["Net Daily Intake"] = (
        df["Children transferred out of CBP custody"] - df["Children discharged from HHS Care"]
    )
    df["Care Load Growth Rate (%)"] = df["Total System Load"].pct_change().fillna(0) * 100
    df["Cumulative Backlog"] = df["Net Daily Intake"].cumsum()
    df["Discharge Offset Ratio"] = np.where(
        df["Children transferred out of CBP custody"] > 0,
        df["Children discharged from HHS Care"] / df["Children transferred out of CBP custody"],
        1.0,
    )

    # Rolling averages & strain indicators
    df["Total Load (7D Rolling)"] = df["Total System Load"].rolling(7, min_periods=1).mean()
    df["Total Load (14D Rolling)"] = df["Total System Load"].rolling(14, min_periods=1).mean()
    df["Net Intake (7D Rolling)"] = df["Net Daily Intake"].rolling(7, min_periods=1).mean()

    load_threshold = df["Total System Load"].quantile(0.75)
    df["High Strain Window"] = (df["Net Intake (7D Rolling)"] > 0) & (
        df["Total System Load"] >= load_threshold
    )

    validation_report = {
        "missing_dates": int(missing_dates),
        "duplicate_dates": int(duplicate_dates),
        "transfer_anomalies": int(transfer_anomalies),
        "discharge_anomalies": int(discharge_anomalies),
        "strain_days": int(df["High Strain Window"].sum()),
    }

    return df, validation_report


# ---------------------------------------------------------
# 3. SIDEBAR CONTROLS (DIRECT LOAD FROM data/)
# ---------------------------------------------------------
st.sidebar.header("Data & Filter Controls")

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

available_files = sorted([f.name for f in DATA_DIR.glob("*.csv")])

if available_files:
    selected_file = st.sidebar.selectbox(
        "Select Dataset from data/",
        options=available_files,
        index=0,
    )
    file_path = DATA_DIR / selected_file
    raw_df = pd.read_csv(file_path)
    st.sidebar.success(f"Loaded: `{file_path}`")
else:
    st.sidebar.warning("No CSV files found in `data/`. Using built-in 2023–2025 dataset.")
    raw_df = generate_sample_data()

df, val_report = process_and_validate_data(raw_df)

# Date Range Selector
min_date = df["Date"].min().date()
max_date = df["Date"].max().date()

date_range = st.sidebar.date_input(
    "Select Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)

if len(date_range) == 2:
    start_date, end_date = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
else:
    start_date, end_date = pd.to_datetime(min_date), pd.to_datetime(max_date)

filtered_df = df[(df["Date"] >= start_date) & (df["Date"] <= end_date)].copy()

# Time Granularity Filter
granularity = st.sidebar.radio(
    "Time Granularity",
    options=["Daily", "Weekly", "Monthly"],
    index=0,
)

# Metric Toggles
st.sidebar.subheader("Overlay & Display Options")
show_rolling = st.sidebar.checkbox("Show 7-Day & 14-Day Rolling Averages", value=True)
show_validation = st.sidebar.checkbox("Show Data Quality & Audit Log", value=False)

# Resample based on granularity
freq_map = {"Daily": "D", "Weekly": "W", "Monthly": "ME"}
if granularity == "Daily":
    plot_df = filtered_df.set_index("Date")
else:
    plot_df = (
        filtered_df.set_index("Date")
        .resample(freq_map[granularity])
        .agg({
            "Children apprehended and placed in CBP custody": "sum",
            "Children in CBP custody": "mean",
            "Children transferred out of CBP custody": "sum",
            "Children in HHS Care": "mean",
            "Children discharged from HHS Care": "sum",
            "Total System Load": "mean",
            "Net Daily Intake": "sum",
            "Care Load Growth Rate (%)": "mean",
            "Cumulative Backlog": "last",
            "Discharge Offset Ratio": "mean",
            "Total Load (7D Rolling)": "mean",
            "Total Load (14D Rolling)": "mean",
            "High Strain Window": "sum",
        })
    )

# ---------------------------------------------------------
# 4. KPI SUMMARY CARDS
# ---------------------------------------------------------
st.subheader("Key Performance Indicators (KPIs)")

if not filtered_df.empty:
    latest_load = int(filtered_df["Total System Load"].iloc[-1])
    prev_load = int(filtered_df["Total System Load"].iloc[0])
    load_delta = latest_load - prev_load

    avg_net_intake = filtered_df["Net Daily Intake"].mean()
    mean_load = filtered_df["Total System Load"].mean()
    volatility_idx = (
        (filtered_df["Total System Load"].std() / mean_load) * 100 if mean_load > 0 else 0.0
    )
    backlog_rate = filtered_df["Net Daily Intake"].sum() / max(len(filtered_df), 1)
    offset_ratio = filtered_df["Discharge Offset Ratio"].mean()

    k1, k2, k3, k4, k5 = st.columns(5)

    k1.metric(
        label="Total Children Under Care",
        value=f"{latest_load:,}",
        delta=f"{load_delta:+,} over period",
        delta_color="inverse",
    )
    k2.metric(
        label="Net Intake Pressure (Avg/Day)",
        value=f"{avg_net_intake:+.1f}",
        delta="Inflow > Outflow" if avg_net_intake > 0 else "Net Relief",
        delta_color="inverse",
    )
    k3.metric(
        label="Care Load Volatility Index",
        value=f"{volatility_idx:.1f}%",
        help="Coefficient of variation (Std Dev / Mean) of Total System Load.",
    )
    k4.metric(
        label="Backlog Accumulation Rate",
        value=f"{backlog_rate:+.1f} / day",
        help="Average daily net change in HHS care population.",
    )
    k5.metric(
        label="Discharge Offset Ratio",
        value=f"{offset_ratio:.2f}",
        delta="Balanced (>=1.0)" if offset_ratio >= 1.0 else "Accumulating (<1.0)",
        delta_color="normal" if offset_ratio >= 1.0 else "inverse",
    )

st.divider()

# ---------------------------------------------------------
# 5. CORE ANALYTICAL MODULES (NATIVE STREAMLIT CHARTS)
# ---------------------------------------------------------

# Pane 1: System Load Overview Pane
st.subheader(f"1. System Load Overview ({granularity})")
load_cols = ["Total System Load"]
if show_rolling and granularity == "Daily":
    load_cols += ["Total Load (7D Rolling)", "Total Load (14D Rolling)"]

st.line_chart(plot_df[load_cols], use_container_width=True)

# Pane 2: CBP vs HHS Load Comparison
st.subheader(f"2. CBP Custody vs. HHS Care Load Comparison ({granularity})")
col_left, col_right = st.columns(2)

with col_left:
    st.markdown("**Active Care Load Distribution**")
    st.area_chart(
        plot_df[["Children in CBP custody", "Children in HHS Care"]],
        use_container_width=True,
    )

with col_right:
    st.markdown("**Pipeline Flow: Apprehensions, Transfers & Discharges**")
    st.line_chart(
        plot_df[
            [
                "Children apprehended and placed in CBP custody",
                "Children transferred out of CBP custody",
                "Children discharged from HHS Care",
            ]
        ],
        use_container_width=True,
    )

# Pane 3: Net Intake & Backlog Trends
st.subheader(f"3. Net Intake Pressure & Cumulative Backlog ({granularity})")
col_net, col_backlog = st.columns(2)

with col_net:
    st.markdown("**Net Daily Intake (Transfers In − Discharges Out)**")
    st.bar_chart(plot_df[["Net Daily Intake"]], use_container_width=True)

with col_backlog:
    st.markdown("**Cumulative Backlog Trajectory**")
    st.line_chart(plot_df[["Cumulative Backlog"]], use_container_width=True)

# ---------------------------------------------------------
# 6. EARLY VS. LATE TIMELINE & DATA AUDIT
# ---------------------------------------------------------
st.divider()
st.subheader("4. Timeline Period Comparison & Stress Summary")

mid_idx = len(filtered_df) // 2
early_df = filtered_df.iloc[:mid_idx]
late_df = filtered_df.iloc[mid_idx:]

comp_table = pd.DataFrame({
    "Metric": [
        "Avg Total System Load",
        "Avg CBP Custody",
        "Avg HHS Care Load",
        "Avg Net Daily Intake",
        "Avg Discharge Offset Ratio",
        "High Strain Days Detected",
    ],
    "Early Period": [
        f"{early_df['Total System Load'].mean():,.0f}",
        f"{early_df['Children in CBP custody'].mean():,.0f}",
        f"{early_df['Children in HHS Care'].mean():,.0f}",
        f"{early_df['Net Daily Intake'].mean():+.1f}",
        f"{early_df['Discharge Offset Ratio'].mean():.2f}",
        f"{int(early_df['High Strain Window'].sum())}",
    ],
    "Late Period": [
        f"{late_df['Total System Load'].mean():,.0f}",
        f"{late_df['Children in CBP custody'].mean():,.0f}",
        f"{late_df['Children in HHS Care'].mean():,.0f}",
        f"{late_df['Net Daily Intake'].mean():+.1f}",
        f"{late_df['Discharge Offset Ratio'].mean():.2f}",
        f"{int(late_df['High Strain Window'].sum())}",
    ],
})

st.dataframe(comp_table, use_container_width=True, hide_index=True)

if show_validation:
    st.subheader("Data Quality & Validation Report")
    v1, v2, v3, v4 = st.columns(4)
    v1.metric("Missing Dates Reindexed", val_report["missing_dates"])
    v2.metric("Duplicate Dates Removed", val_report["duplicate_dates"])
    v3.metric("Transfer Constraint Flags", val_report["transfer_anomalies"])
    v4.metric("Discharge Constraint Flags", val_report["discharge_anomalies"])

    st.dataframe(filtered_df.tail(30), use_container_width=True, hide_index=True)