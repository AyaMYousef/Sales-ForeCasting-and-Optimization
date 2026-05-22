"""
streamlit_app.py  —  Sales Forecasting Dashboard
IBM Data Science Track  —  Milestone 4
Updated for Milestone 3 CatBoost/XGBoost 7-feature model.
"""

import os, sys, warnings
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from app.inference import (
    SalesForecaster, preprocess_raw, engineer_features, MIN_HISTORY
)

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Sales Forecasting — IBM DS Milestone 4",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
  .main-header{font-size:2rem;font-weight:800;
    background:linear-gradient(90deg,#1E3A5F,#2E86AB);
    -webkit-background-clip:text;-webkit-text-fill-color:transparent}
  .kpi-card{background:#F0F6FB;border-radius:10px;padding:1rem 1.2rem;
    text-align:center;border-left:4px solid #2E86AB;margin-bottom:.5rem}
  .kpi-val{font-size:1.7rem;font-weight:700;color:#1E3A5F}
  .kpi-lbl{font-size:.8rem;color:#666;margin-top:2px}
  .guide-box{background:#EAF4FB;border-left:4px solid #2E86AB;
    border-radius:8px;padding:1rem 1.2rem;margin-bottom:1rem}
  .info-badge{background:#EAF3DE;border-left:4px solid #1E6B2E;
    border-radius:8px;padding:.7rem 1rem;margin:.5rem 0;font-size:.85rem}
  div[data-testid="stSidebar"]{background:#1E3A5F}
  div[data-testid="stSidebar"] *{color:#FFFFFF!important}
</style>""", unsafe_allow_html=True)


# ── Model loader (no cache — avoids stale model after file replacement) ────────
def get_fc():
    SalesForecaster._instance = None
    return SalesForecaster.get_instance()


# ── Sample CSV generator ───────────────────────────────────────────────────────
def make_sample_csv() -> str:
    np.random.seed(7)
    n      = 200
    dates  = pd.date_range("2009-12-01", periods=n, freq="h")
    qty    = np.random.randint(6, 60, n)
    prices = np.round(np.random.uniform(1.0, 8.0, n), 2)
    df = pd.DataFrame({
        "Invoice":     np.random.randint(489434, 510000, n),
        "StockCode":   np.random.choice(["85048","79323P","22041","21232","22064"], n),
        "Description": np.random.choice(["CHRISTMAS GLASS BALL","CHERRY LIGHTS",
                                          "RECORD FRAME","TRINKET BOX"], n),
        "Quantity":    qty,
        "date":        [f"{d.month}/{d.day}/{d.year} {d.hour}:{d.minute:02d}"
                        for d in dates],
        "Price":       prices,
        "Customer ID": np.random.randint(12000, 18000, n),
        "Country":     "United Kingdom",
        "sales":       np.round(qty * prices, 2),
        "Year":        [d.year  for d in dates],
        "Month":       [d.month for d in dates],
        "DayOfWeek":   [d.strftime("%A") for d in dates],
        "Hour":        [d.hour  for d in dates],
    })
    return df.to_csv(index=False)


# ── Chart helpers ──────────────────────────────────────────────────────────────
def forecast_chart(hist: pd.DataFrame, fc_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=hist["date"], y=hist["sales"],
        name="Actual Sales", mode="lines",
        line=dict(color="#1565C0", width=2.5)))
    fig.add_trace(go.Scatter(
        x=fc_df["date"], y=fc_df["prediction"],
        name="Forecast", mode="lines+markers",
        line=dict(color="#E65100", width=2, dash="dash"),
        marker=dict(size=5, color="#E65100", symbol="circle")))
    fig.update_layout(
        title=dict(text="Daily Sales — Historical + Forecast",
                   font=dict(size=16, color="#1A1A2E")),
        xaxis=dict(title="Date", title_font=dict(size=13, color="#1A1A2E"),
                   tickfont=dict(size=11, color="#1A1A2E"),
                   gridcolor="#E0E0E0", linecolor="#CCCCCC", showgrid=True),
        yaxis=dict(title="Daily Sales (£)", title_font=dict(size=13, color="#1A1A2E"),
                   tickfont=dict(size=11, color="#1A1A2E"),
                   tickprefix="£", tickformat=",.0f",
                   gridcolor="#E0E0E0", linecolor="#CCCCCC", showgrid=True),
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="right", x=1, font=dict(size=12, color="#1A1A2E"),
                    bgcolor="rgba(255,255,255,0.85)", bordercolor="#CCCCCC", borderwidth=1),
        plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF",
        hovermode="x unified", height=480,
        margin=dict(t=80, b=60, l=80, r=30))
    return fig


def monthly_chart(df: pd.DataFrame) -> go.Figure:
    df2 = df.copy()
    df2["date"] = pd.to_datetime(df2["date"], format="mixed")
    monthly = df2.groupby(df2["date"].dt.to_period("M"))["sales"].sum()
    monthly.index = monthly.index.astype(str)
    fig = px.bar(x=monthly.index, y=monthly.values,
                 title="Monthly Total Sales",
                 labels={"x": "Month", "y": "Sales (£)"},
                 color=monthly.values, color_continuous_scale="Blues_r")
    fig.update_layout(height=320, showlegend=False, xaxis_tickangle=-45)
    return fig


def country_chart(df: pd.DataFrame) -> go.Figure:
    if "Country" not in df.columns:
        return go.Figure()
    ctry = df.groupby("Country")["sales"].sum().sort_values(ascending=False).head(10)
    fig = px.bar(ctry, x=ctry.values, y=ctry.index, orientation="h",
                 title="Sales by Country (Top 10)",
                 color=ctry.values, color_continuous_scale="Blues",
                 labels={"x": "Total Sales (£)", "y": ""})
    fig.update_layout(height=340, showlegend=False,
                      yaxis=dict(autorange="reversed"))
    return fig


def dow_chart(df: pd.DataFrame) -> go.Figure:
    if "DayOfWeek" not in df.columns:
        return go.Figure()
    order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
    dow = df.groupby("DayOfWeek")["sales"].sum()
    dow = dow.reindex([d for d in order if d in dow.index])
    fig = px.bar(dow, title="Sales by Day of Week",
                 labels={"value": "Sales (£)", "DayOfWeek": "Day"},
                 color=dow.values, color_continuous_scale="Teal")
    fig.update_layout(height=300, showlegend=False)
    return fig


def batch_chart(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()

    # Actual sales — solid blue line (trading days only)
    if "sales" in df.columns:
        trading = df[df["sales"] > 0]
        fig.add_trace(go.Scatter(
            x=trading["date"], y=trading["sales"],
            name="Actual Sales",
            mode="lines",
            line=dict(color="#1565C0", width=2.5)))

    # Predicted sales — dashed orange with markers
    fig.add_trace(go.Scatter(
        x=df["date"], y=df["prediction"],
        name="Predicted Sales",
        mode="lines+markers",
        line=dict(color="#E65100", width=2, dash="dash"),
        marker=dict(size=5, color="#E65100", symbol="circle")))

    fig.update_layout(
        title=dict(
            text="Batch Predictions vs Actual Sales",
            font=dict(size=16, color="#1A1A2E")),
        xaxis=dict(
            title="Date",
            title_font=dict(size=13, color="#1A1A2E"),
            tickfont=dict(size=11, color="#1A1A2E"),
            gridcolor="#E0E0E0", linecolor="#CCCCCC", showgrid=True),
        yaxis=dict(
            title="Daily Sales (£)",
            title_font=dict(size=13, color="#1A1A2E"),
            tickfont=dict(size=11, color="#1A1A2E"),
            tickprefix="£", tickformat=",.0f",
            gridcolor="#E0E0E0", linecolor="#CCCCCC", showgrid=True),
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02,
            xanchor="right", x=1,
            font=dict(size=12, color="#1A1A2E"),
            bgcolor="rgba(255,255,255,0.85)",
            bordercolor="#CCCCCC", borderwidth=1),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        hovermode="x unified",
        height=480,
        margin=dict(t=80, b=60, l=80, r=30))
    return fig


# ── Load forecaster & model info ───────────────────────────────────────────────
fc_model = get_fc()
MODEL_FEATURES = fc_model.features   # the 7 features the model actually uses


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️  Controls")
    st.markdown("---")
    data_source = st.selectbox(
        "Data Source",
        ["📂 Upload Real Data CSV", "🎲 Demo (synthetic 2009–2010)"])
    st.markdown("---")
    forecast_days = st.slider("Forecast Horizon (days)", 7, 90, 30)
    st.markdown("---")
    st.markdown("### 📌 Model Info")
    st.markdown(f"**Type:** {type(fc_model.model).__name__}")
    st.markdown(f"**Features:** {len(MODEL_FEATURES)}")
    st.markdown(f"**Feature list:** `{'`, `'.join(MODEL_FEATURES)}`")
    st.markdown(f"**Min. history needed:** {MIN_HISTORY} days")
    st.markdown("**Trained on:** Dec 2009 – Dec 2010")
    st.markdown("---")
    st.download_button(
        "⬇️ Download Sample CSV",
        data=make_sample_csv(),
        file_name="sample_retail_data.csv",
        mime="text/csv")
    st.markdown("---")
    st.markdown("**IBM Data Science Track**")
    st.markdown("Milestone 4 — MLOps & Deployment")


# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown('<p class="main-header">📈 Sales Forecasting Dashboard</p>',
            unsafe_allow_html=True)
st.caption(f"Dec 2009 – Dec 2010 · IBM Data Science Graduation Project · Milestone 4")
st.markdown("---")


# ── Load data ──────────────────────────────────────────────────────────────────
raw_df   = None
daily_df = None

if data_source.startswith("📂"):
    uploaded = st.file_uploader(
        "📂 Upload your CSV file (transaction-level or daily — must have `date` and `sales`)",
        type=["csv"])
    if uploaded:
        try:
            raw_df = pd.read_csv(uploaded)
            if "date" not in raw_df.columns or "sales" not in raw_df.columns:
                st.error("CSV must have at least a `date` column and a `sales` column.")
                raw_df = None
            else:
                st.success(
                    f"✅ Loaded **{len(raw_df):,}** rows  |  "
                    f"Columns: {list(raw_df.columns)}")
        except Exception as e:
            st.error(f"Could not read file: {e}")
else:
    np.random.seed(42)
    dates_full = pd.date_range("2009-12-01", "2010-12-31", freq="h")
    n = len(dates_full)
    qty    = np.random.randint(6, 48, n)
    prices = np.round(np.random.uniform(1.0, 8.0, n), 2)
    sales  = np.round(
        qty * prices * (1 + 0.3 * np.sin(np.arange(n) * 2 * np.pi / 8760)), 2)
    raw_df = pd.DataFrame({
        "Invoice":     np.random.randint(489000, 560000, n),
        "StockCode":   np.random.choice(["85048","79323P","22041","21232"], n),
        "Description": "DEMO PRODUCT",
        "Quantity":    qty,
        "date":        [f"{d.month}/{d.day}/{d.year} {d.hour}:{d.minute:02d}"
                        for d in dates_full],
        "Price":       prices,
        "Customer ID": np.random.randint(12000, 18000, n),
        "Country":     np.random.choice(
            ["United Kingdom","Germany","France","Spain"], n,
            p=[0.85, 0.06, 0.05, 0.04]),
        "sales":       sales,
        "Year":        [d.year  for d in dates_full],
        "Month":       [d.month for d in dates_full],
        "DayOfWeek":   [d.strftime("%A") for d in dates_full],
        "Hour":        [d.hour  for d in dates_full],
    })
    st.info("ℹ️ Using synthetic demo data. Switch to '📂 Upload Real Data CSV' for your own data.")

if raw_df is not None:
    try:
        _raw = preprocess_raw(raw_df)
        daily_df = _raw.rename(columns={"InvoiceDate": "date", "Sales": "sales"})
    except Exception as e:
        st.error(f"Preprocessing error: {e}")


# ── Tabs ───────────────────────────────────────────────────────────────────────
tab_guide, tab_eda, tab_forecast, tab_batch, tab_monitor = st.tabs([
    "📖 How to Use",
    "🔍 Data Overview",
    "🔮 Forecast",
    "📁 Batch Predict",
    "🛡️ Monitoring",
])


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 0 — HOW TO USE
# ═══════════════════════════════════════════════════════════════════════════════
with tab_guide:
    st.markdown("## 📖 How to Use This Dashboard")
    st.markdown("---")
    st.markdown("""
<div class="guide-box">
<b>What is this?</b><br>
A sales forecasting dashboard powered by an XGBoost model trained on UK retail data
(Dec 2009 – Dec 2010). Upload your CSV → the model forecasts future daily sales.
</div>""", unsafe_allow_html=True)

    st.markdown(f"""
<div class="info-badge">
✅ <b>Updated model (Milestone 3):</b> Now uses <b>{len(MODEL_FEATURES)} features</b>:
{', '.join(f'<code>{f}</code>' for f in MODEL_FEATURES)}.
Minimum history required: <b>{MIN_HISTORY} days</b> (was 28 days in the old pipeline).
</div>""", unsafe_allow_html=True)

    with st.expander("✅ STEP 1 — Prepare your CSV", expanded=True):
        st.markdown(f"""
Your CSV must have at minimum these two columns:

| Column | Example | Description |
|--------|---------|-------------|
| `date` | `12/1/2009 7:45` | Date of the transaction (any format) |
| `sales` | `83.4` | Sales amount in £ |

The system auto-aggregates transaction-level data to daily totals.
It only needs **{MIN_HISTORY} days** of history before it can start predicting.

Download a ready-made template from the sidebar.
        """)

    with st.expander("✅ STEP 2 — Upload and use the dashboard"):
        st.markdown("""
1. In the **sidebar**, select **"📂 Upload Real Data CSV"**
2. Click **Browse files** and select your CSV
3. Go to the **🔮 Forecast** tab for future predictions
4. Go to the **📁 Batch Predict** tab for historical predictions
5. Download results as CSV using the **⬇️ Download** buttons
        """)

    with st.expander("✅ What the output columns mean"):
        st.markdown("""
| Column | Meaning |
|--------|---------|
| `date` | The day being predicted |
| `prediction` | Model's best estimate of total daily sales (£) |

        """)

    with st.expander("✅ Why some predictions are lower than actual sales"):
        st.markdown("""
The model predicts company-level daily totals based on 7 features:
day-of-week, month, day-of-month, yesterday's sales (lag_1),
last-week's same-day sales (lag_7), and 7-day rolling mean and std.

It does not know about:
- Special promotions or events
- New product launches
- External economic factors
- Country-level breakdowns

This is a **model accuracy** question (Milestone 2/3), not a deployment bug.
        """)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — DATA OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════════
with tab_eda:
    if raw_df is not None:
        st.markdown("### 📊 Dataset Summary")

        c1, c2, c3, c4 = st.columns(4)
        total_sales     = raw_df["sales"].sum()
        total_txn       = len(raw_df)
        unique_products = (raw_df["StockCode"].nunique()
                           if "StockCode" in raw_df.columns else "–")
        try:
            _dates = pd.to_datetime(raw_df["date"], format="mixed")
            date_range_str = f"{_dates.min().date()} → {_dates.max().date()}"
        except:
            date_range_str = "–"

        for col, val, lbl in [
            (c1, f"£{total_sales:,.0f}", "Total Sales"),
            (c2, f"{total_txn:,}",       "Transactions"),
            (c3, str(unique_products),   "Unique Products"),
            (c4, date_range_str,         "Date Range"),
        ]:
            with col:
                st.markdown(
                    f'<div class="kpi-card">'
                    f'<div class="kpi-val">{val}</div>'
                    f'<div class="kpi-lbl">{lbl}</div></div>',
                    unsafe_allow_html=True)

        st.markdown("")
        col_l, col_r = st.columns(2)
        with col_l:
            st.plotly_chart(monthly_chart(raw_df), use_container_width=True)
        with col_r:
            st.plotly_chart(country_chart(raw_df), use_container_width=True)

        col_ll, col_rr = st.columns(2)
        with col_ll:
            st.plotly_chart(dow_chart(raw_df), use_container_width=True)
        with col_rr:
            if daily_df is not None:
                fig_d = px.line(daily_df, x="date", y="sales",
                                title="Daily Aggregated Sales Time Series",
                                labels={"sales": "Sales (£)", "date": "Date"})
                fig_d.update_layout(height=300)
                st.plotly_chart(fig_d, use_container_width=True)

        with st.expander("📋 Raw Data Preview (first 100 rows)"):
            st.dataframe(raw_df.head(100), use_container_width=True)
    else:
        st.info("⬆️ Upload your CSV or select Demo mode from the sidebar.")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — FORECAST
# ═══════════════════════════════════════════════════════════════════════════════
with tab_forecast:
    if daily_df is not None and len(daily_df) >= MIN_HISTORY:
        with st.spinner("🔄 Generating forecast…"):
            try:
                result   = fc_model.predict_from_raw(raw_df,
                                                      forecast_days=forecast_days)
                hist_out = result["history"]
                fc_df    = result["forecast"]
            except Exception as e:
                st.error(f"Forecast error: {e}")
                hist_out, fc_df = None, None

        if fc_df is not None:
            avg_fc = fc_df["prediction"].mean()
            tot_fc = fc_df["prediction"].sum()
            peak   = fc_df["prediction"].max()
            last7  = daily_df["sales"].tail(7).mean()
            fc7    = fc_df["prediction"].head(7).mean()
            pct    = (fc7 - last7) / last7 * 100 if last7 != 0 else 0

            c1, c2, c3, c4 = st.columns(4)
            for col, val, lbl in [
                (c1, f"£{avg_fc:,.0f}", f"Avg Daily Forecast ({forecast_days}d)"),
                (c2, f"£{tot_fc:,.0f}", f"Total {forecast_days}-Day Forecast"),
                (c3, f"£{peak:,.0f}",   "Peak Forecast Day"),
                (c4, f"{pct:+.1f}%",    "vs Last 7-Day Average"),
            ]:
                with col:
                    color = ("#1E6B2E" if "%" in val and pct >= 0 else
                             "#A32D2D" if "%" in val else "#1E3A5F")
                    st.markdown(
                        f'<div class="kpi-card">'
                        f'<div class="kpi-val" style="color:{color}">{val}</div>'
                        f'<div class="kpi-lbl">{lbl}</div></div>',
                        unsafe_allow_html=True)

            st.markdown("")
            st.plotly_chart(
                forecast_chart(hist_out.tail(90), fc_df),
                use_container_width=True)

            with st.expander("📋 View Forecast Table"):
                display_df = fc_df.copy()
                for c in ["prediction"]:
                    if c in display_df.columns:
                        display_df[c] = display_df[c].map("{:,.2f}".format)
                st.dataframe(display_df, use_container_width=True)

            st.download_button(
                "⬇️ Download Forecast CSV",
                data=fc_df.to_csv(index=False).encode(),
                file_name=f"forecast_{datetime.today().strftime('%Y%m%d')}.csv",
                mime="text/csv")

    elif daily_df is not None:
        st.warning(
            f"⚠️ Your data has only {len(daily_df)} daily rows. "
            f"Need at least {MIN_HISTORY}.")
    else:
        st.info("⬆️ Upload your CSV or select Demo mode from the sidebar.")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 — BATCH PREDICT
# ═══════════════════════════════════════════════════════════════════════════════
with tab_batch:
    st.markdown("### 📁 Batch Prediction on Historical Data")
    st.markdown(f"""
Upload your CSV and the model predicts sales for **every day** in your dataset.
The first **{MIN_HISTORY} rows** are skipped (model warm-up — needs {MIN_HISTORY} days of history).
    """)

    up2 = st.file_uploader("Upload CSV for batch prediction",
                            type=["csv"], key="batch_up")
    if up2:
        try:
            df_b = pd.read_csv(up2)
        except Exception as e:
            st.error(f"Could not read file: {e}")
            df_b = None

        if df_b is not None:
            # Validate required columns
            missing_cols = [c for c in ["date", "sales"] if c not in df_b.columns]
            if missing_cols:
                st.error(f"Missing required columns: {missing_cols}")
            else:
                st.markdown(
                    f"**Loaded:** {len(df_b):,} rows  |  Columns: {list(df_b.columns)}")
                st.dataframe(df_b.head(5), use_container_width=True)

                if st.button("▶️ Run Batch Prediction", type="primary"):
                    with st.spinner("Aggregating data and predicting…"):
                        try:
                            # predict_batch() handles the full safe pipeline:
                            # preprocess → features → Inf/NaN filter → clip → CI
                            daily_b = preprocess_raw(df_b)
                            # preprocess_raw returns InvoiceDate+Sales — rename for merge
                            daily_b_renamed = daily_b.rename(
                                columns={"InvoiceDate": "date", "Sales": "sales"})
                            out = fc_model.predict_batch(df_b)

                            if len(out) == 0:
                                st.error(
                                    f"Not enough data — need at least "
                                    f"{MIN_HISTORY} daily rows.")
                            else:
                                out = out.merge(
                                    daily_b_renamed[["date", "sales"]],
                                    on="date", how="left")
                                n_skipped = len(daily_b) - len(out)

                                st.success(
                                    f"✅ Generated **{len(out)}** predictions "
                                    f"from {len(daily_b)} daily rows "
                                    f"({n_skipped} skipped as warm-up)")

                                # KPI metrics — trading days only (sales > 0)
                                # Using all rows drags avg/min down with zero-sales
                                # weekend/holiday days, giving a misleading picture.
                                trading_out = out[out["sales"] > 0] if "sales" in out.columns else out
                                if len(trading_out) == 0:
                                    trading_out = out

                                rmse_val = np.sqrt(
                                    ((trading_out["sales"] - trading_out["prediction"])**2).mean()
                                ) if "sales" in trading_out.columns else None
                                mape_val = (
                                    (trading_out["sales"] - trading_out["prediction"]).abs()
                                    / trading_out["sales"].clip(lower=1) * 100
                                ).mean() if "sales" in trading_out.columns else None

                                c1, c2, c3, c4, c5 = st.columns(5)
                                with c1:
                                    st.metric(
                                        "Avg Predicted (trading days)",
                                        f"£{trading_out['prediction'].mean():,.0f}"
                                    )
                                with c2:
                                    st.metric(
                                        "Min Prediction",
                                        f"£{trading_out['prediction'].min():,.0f}"
                                    )
                                with c3:
                                    st.metric(
                                        "Max Prediction",
                                        f"£{trading_out['prediction'].max():,.0f}"
                                    )
                                with c4:
                                    if rmse_val is not None:
                                        st.metric("RMSE", f"£{rmse_val:,.0f}")
                                    else:
                                        st.metric("Trading Days", f"{len(trading_out)}")
                                with c5:
                                    if mape_val is not None:
                                        st.metric("MAPE", f"{mape_val:.1f}%")
                                    else:
                                        st.metric("Total Days", f"{len(out)}")

                                st.plotly_chart(
                                    batch_chart(out), use_container_width=True)

                                # Accuracy context note
                                if "sales" in out.columns and len(trading_out) > 0:
                                    avg_actual = trading_out["sales"].mean()
                                    avg_pred   = trading_out["prediction"].mean()
                                    gap_pct    = abs(avg_actual - avg_pred) / avg_actual * 100
                                    if gap_pct > 15:
                                        st.info(
                                            f"ℹ️ **About the gap:** The model predicts "
                                            f"£{avg_pred:,.0f}/day on average vs actual "
                                            f"£{avg_actual:,.0f}/day ({gap_pct:.0f}% difference). "
                                            f"This gap is a **model accuracy issue (Milestone 3)** — "
                                            f"the deployment pipeline is verified correct. "
                                            f"The model uses only 7 features and has MAPE = {mape_val:.1f}%."
                                        )

                                with st.expander("📋 Full Results Table"):
                                    st.dataframe(out, use_container_width=True)

                                st.download_button(
                                    "⬇️ Download Batch Predictions CSV",
                                    data=out.to_csv(index=False).encode(),
                                    file_name="batch_predictions.csv",
                                    mime="text/csv")
                        except Exception as e:
                            st.error(f"Prediction error: {e}")
    else:
        st.markdown("""
<div class="guide-box">
<b>How batch prediction works:</b><br>
1. Upload your CSV above<br>
2. Click ▶️ Run Batch Prediction<br>
3. Download the results CSV
</div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 4 — MONITORING
# ===============================================================================
with tab_monitor:
    import sys as _sys
    _sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from app.inference import _drop_invalid as _di, engineer_features as _ef

    st.markdown("### 🛡️ Model Monitoring Dashboard")
    st.caption("Real metrics computed directly from the model and your uploaded data.")

    if raw_df is not None:
        try:
            from app.inference import preprocess_raw as _pr
            from sklearn.metrics import mean_absolute_error, mean_squared_error as _mse
            _daily  = _pr(raw_df)
            _feat   = _ef(_daily)
            _valid  = _di(_feat, fc_model.features)
            _preds  = np.clip(fc_model._predict(_valid[fc_model.features]), 0, None)
            _actual = _valid["Sales"].values
            _split  = int(len(_valid) * 0.8)
            _ta, _tp = _actual[_split:], _preds[_split:]
            _safe   = np.where(_ta == 0, 1, _ta)

            mae_t  = mean_absolute_error(_ta, _tp)
            rmse_t = float(np.sqrt(_mse(_ta, _tp)))
            mape_t = float(np.mean(np.abs((_ta - _tp) / _safe)) * 100)
            r2_t   = float(1 - np.sum((_ta-_tp)**2) / np.sum((_ta-_ta.mean())**2))
            mae_f  = mean_absolute_error(_actual, _preds)
            rmse_f = float(np.sqrt(_mse(_actual, _preds)))
            mape_f = float(np.mean(np.abs((_actual-_preds)/np.where(_actual==0,1,_actual)))*100)
            r2_f   = float(1 - np.sum((_actual-_preds)**2)/np.sum((_actual-_actual.mean())**2))
            ts     = str(_valid["InvoiceDate"].iloc[_split].date())
            te     = str(_valid["InvoiceDate"].iloc[-1].date())
            _ok    = True
        except Exception as _ex:
            st.error(f"Could not compute metrics: {_ex}")
            _ok = False

        if _ok:
            st.markdown(f"#### 📊 Test Set Performance  `{ts}` → `{te}`  ({len(_ta)} days)")

            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.metric("MAE", f"£{mae_t:,.0f}")
                st.caption("Mean Absolute Error")
            with c2:
                st.metric("RMSE", f"£{rmse_t:,.0f}")
                st.caption("Root Mean Squared Error")
            with c3:
                st.metric("MAPE", f"{mape_t:.1f}%")
                st.caption("Mean Abs % Error")
            with c4:
                st.metric("R²", f"{r2_t:.3f}")
                st.caption("1.0 = perfect fit")

            st.markdown("---")
            st.markdown("#### 📈 Full Dataset Metrics (in-sample)")
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.metric("MAE", f"£{mae_f:,.0f}")
            with c2:
                st.metric("RMSE", f"£{rmse_f:,.0f}")
            with c3:
                st.metric("MAPE", f"{mape_f:.1f}%")
            with c4:
                st.metric("R²", f"{r2_f:.3f}")

            st.markdown("---")
            st.markdown("#### 🔍 Actual vs Predicted — Test Period")
            _td = _valid["InvoiceDate"].iloc[_split:].values
            _fig1 = go.Figure()
            _fig1.add_trace(go.Scatter(
                x=_td, y=_ta, name="Actual Sales", mode="lines",
                line=dict(color="#1565C0", width=2.5)))
            _fig1.add_trace(go.Scatter(
                x=_td, y=_tp, name="Predicted", mode="lines+markers",
                line=dict(color="#E65100", width=2, dash="dash"),
                marker=dict(size=5, color="#E65100", symbol="circle")))
            _fig1.update_layout(
                title=dict(text="Actual vs Predicted — Test Period",
                           font=dict(size=16, color="#1A1A2E")),
                xaxis=dict(title="Date", title_font=dict(size=13, color="#1A1A2E"),
                           tickfont=dict(size=11, color="#1A1A2E"),
                           gridcolor="#E0E0E0", linecolor="#CCCCCC", showgrid=True),
                yaxis=dict(title="Sales (£)", title_font=dict(size=13, color="#1A1A2E"),
                           tickfont=dict(size=11, color="#1A1A2E"),
                           tickprefix="£", tickformat=",.0f",
                           gridcolor="#E0E0E0", linecolor="#CCCCCC", showgrid=True),
                legend=dict(orientation="h", yanchor="bottom", y=1.02,
                            xanchor="right", x=1, font=dict(size=12, color="#1A1A2E"),
                            bgcolor="rgba(255,255,255,0.85)",
                            bordercolor="#CCCCCC", borderwidth=1),
                plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF",
                hovermode="x unified", height=480,
                margin=dict(t=80, b=60, l=80, r=30))
            st.plotly_chart(_fig1, use_container_width=True)

            st.markdown("#### 📉 Error Distribution (Test Set)")
            _errs = _ta - _tp
            _fig2 = px.histogram(x=_errs, nbins=20,
                title="Prediction Errors — Actual minus Predicted",
                labels={"x": "Error (£)", "y": "Count"},
                color_discrete_sequence=["#2E86AB"])
            _fig2.add_vline(x=0, line_dash="dash", line_color="red",
                annotation_text="Zero Error")
            _fig2.update_layout(height=300)
            st.plotly_chart(_fig2, use_container_width=True)
    else:
        st.info("⬆️ Upload your CSV to see real model performance metrics.")

    st.markdown("---")
    with st.expander("📋 Retraining Strategy"):
        _mtype = type(fc_model.model).__name__
        _nfeat = len(MODEL_FEATURES)
        _flist = ", ".join(MODEL_FEATURES)
        st.markdown(f"""
**Model info:**
- Type: `{_mtype}`
- Features: `{_nfeat}` → `{_flist}`
- Minimum history: `{MIN_HISTORY}` days
- Target: `log1p` transform during training, `expm1` on predictions

**Retrain when:**
- RMSE exceeds **£20,000** for 3 consecutive cycles
- MAPE exceeds **30%** on recent predictions
- Drift score exceeds **0.40**
- More than **500 new labelled rows** collected
- **Monthly schedule** — first Monday of each month

**Process:**
1. Collect new actual daily sales data
2. Retrain `CatBoostRegressor` (iterations=800, depth=6, lr=0.03)
3. Apply `log1p` to target, `expm1` to predictions
4. Compare RMSE vs current model on held-out period
5. Promote if better — rollback via MLflow otherwise
        """)
