import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# 1. Page Configuration
st.set_page_config(
    page_title="Walmart Weekly Sales Analytics",
    layout="wide",
    initial_sidebar_state="expanded",
)


# 2. Data Loading & Feature Engineering (Cached for speed)
@st.cache_data
def load_and_prep_data():
  df = pd.read_csv("Walmart_Sales.csv")

  # Parse dates & extract time features
  df["Date"] = pd.to_datetime(df["Date"], format="%d-%m-%Y")
  df["Year"] = df["Date"].dt.year
  df["Month_Num"] = df["Date"].dt.month
  df["Month"] = df["Date"].dt.strftime("%b")

  # Map specific holidays based on your findings
  def get_holiday_name(row):
    if row["Holiday_Flag"] == 0:
      return "Non-Holiday"
    m = row["Month_Num"]
    if m == 2:
      return "Super Bowl"
    elif m == 9:
      return "Labor Day"
    elif m == 11:
      return "Thanksgiving"
    elif m == 12:
      return "Christmas (Post-Rush)"
    return "Other Holiday"

  df["Holiday_Type"] = df.apply(get_holiday_name, axis=1)

  # Calculate Store-Normalized Sales Index (removes store size/location bias)
  store_means = df.groupby("Store")["Weekly_Sales"].transform("mean")
  df["Sales_Index"] = df["Weekly_Sales"] / store_means

  return df


df = load_and_prep_data()

# 3. Sidebar Filters
st.sidebar.header("Dashboard Filters")

selected_years = st.sidebar.multiselect(
    "Select Year(s)",
    options=sorted(df["Year"].unique()),
    default=sorted(df["Year"].unique()),
)

like_for_like = st.sidebar.checkbox(
    "Like-for-Like Comparison (Feb–Oct Only)",
    value=False,
    help=(
        "Filters to Feb–Oct so 2010 and 2012 (which lack Nov/Dec) can be"
        " compared fairly."
    ),
)

all_stores = sorted(df["Store"].unique())
selected_stores = st.sidebar.multiselect(
    "Filter by Store(s) (Leave empty for all 45)",
    options=all_stores,
    default=[],
)

# Apply Filters
filtered_df = df[df["Year"].isin(selected_years)]
if like_for_like:
  filtered_df = filtered_df[filtered_df["Month_Num"].between(2, 10)]
if selected_stores:
  filtered_df = filtered_df[filtered_df["Store"].isin(selected_stores)]

# 4. Title & Top KPI Metrics
st.title("Walmart Weekly Sales Analysis (2010–2012)")
st.markdown(
    "Exploratory analysis across **45 stores** investigating the true drivers"
    " of retail performance: seasonality, holidays, store scale, and"
    " macroeconomic indicators."
)

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1.metric("Total Revenue", f"${filtered_df['Weekly_Sales'].sum() / 1e9:.2f}B")
kpi2.metric("Avg Weekly Sales", f"${filtered_df['Weekly_Sales'].mean():,.0f}")
kpi3.metric(
    "Peak Weekly Sale", f"${filtered_df['Weekly_Sales'].max():,.0f}"
)
kpi4.metric("Stores Included", f"{filtered_df['Store'].nunique()} / 45")

st.divider()

# 5. Organized Analytical Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "Seasonality & Yearly Trends",
    "Store Performance (Main Driver)",
    "Holiday Impact",
    "Macroeconomy vs. Store Index",
])

# --- TAB 1: SEASONALITY & YEARLY TRENDS ---
with tab1:
  col1, col2 = st.columns([2, 1])

  with col1:
    st.subheader("Monthly Seasonality Across Years")
    monthly_sales = (
        filtered_df.groupby(["Year", "Month_Num", "Month"])["Weekly_Sales"]
        .mean()
        .reset_index()
        .sort_values(["Year", "Month_Num"])
    )
    fig_season = px.line(
        monthly_sales,
        x="Month",
        y="Weekly_Sales",
        color="Year",
        markers=True,
        labels={"Weekly_Sales": "Avg Weekly Sales ($)", "Month": "Month"},
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    st.plotly_chart(fig_season, use_container_width=True)

  with col2:
    st.subheader("Yearly Average Comparison")
    yearly_avg = (
        filtered_df.groupby("Year")["Weekly_Sales"].mean().reset_index()
    )
    yearly_avg["Year"] = yearly_avg["Year"].astype(str)
    fig_year = px.bar(
        yearly_avg,
        x="Year",
        y="Weekly_Sales",
        text_auto=".3s",
        labels={"Weekly_Sales": "Avg Weekly Sales ($)"},
        color="Year",
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    fig_year.update_layout(showlegend=False)
    st.plotly_chart(fig_year, use_container_width=True)

  st.info(
      "**Finding:** Sales surge consistently in **November** and peak in"
      " **December** (~$1.28M avg), before dropping to yearly lows in"
      " **January**. Toggle **'Like-for-Like Comparison (Feb–Oct Only)'** in"
      " the sidebar to verify that 2012 sales actually grew ~2% over 2010."
  )

# --- TAB 2: STORE PERFORMANCE ---
with tab2:
  st.subheader("Average Weekly Sales by Store (Ranked High to Low)")
  store_summary = (
      filtered_df.groupby("Store")
      .agg(
          Avg_Sales=("Weekly_Sales", "mean"),
          Std_Dev=("Weekly_Sales", "std"),
      )
      .reset_index()
      .sort_values("Avg_Sales", ascending=False)
  )
  store_summary["Store"] = "Store " + store_summary["Store"].astype(str)

  fig_stores = px.bar(
      store_summary,
      x="Store",
      y="Avg_Sales",
      error_y="Std_Dev",
      labels={"Avg_Sales": "Avg Weekly Sales ($)", "Store": ""},
      color="Avg_Sales",
      color_continuous_scale="Blues",
  )
  fig_stores.update_layout(xaxis_tickangle=-45, coloraxis_showscale=False)
  st.plotly_chart(fig_stores, use_container_width=True)

  st.success(
      "**Finding:** Store identity is the #1 driver of revenue. Top-performing"
      " **Store 20** (~$2.11M/week) generates **~8x** the revenue of"
      " **Store 33** (~$260k/week). Error bars show standard deviation"
      " (volatility) across weeks."
  )

# --- TAB 3: HOLIDAY IMPACT ---
with tab3:
  col_h1, col_h2 = st.columns([1.2, 1])

  holiday_perf = (
      filtered_df.groupby("Holiday_Type")["Weekly_Sales"]
      .agg(["mean", "count"])
      .reset_index()
      .sort_values("mean", ascending=False)
  )
  non_hol_avg = df[df["Holiday_Flag"] == 0]["Weekly_Sales"].mean()
  holiday_perf["Vs_Non_Holiday_%"] = (
      (holiday_perf["mean"] - non_hol_avg) / non_hol_avg
  ) * 100

  with col_h1:
    st.subheader("Average Weekly Sales by Holiday")
    fig_hol = px.bar(
        holiday_perf,
        x="Holiday_Type",
        y="mean",
        text_auto=".3s",
        color="Holiday_Type",
        labels={"mean": "Avg Weekly Sales ($)", "Holiday_Type": ""},
        color_discrete_sequence=px.colors.qualitative.Bold,
    )
    fig_hol.add_hline(
        y=non_hol_avg,
        line_dash="dash",
        annotation_text="Non-Holiday Baseline",
    )
    fig_hol.update_layout(showlegend=False)
    st.plotly_chart(fig_hol, use_container_width=True)

  with col_h2:
    st.subheader("Holiday Performance Breakdown")
    display_hol = holiday_perf.copy()
    display_hol["mean"] = display_hol["mean"].map("${:,.0f}".format)
    display_hol["Vs_Non_Holiday_%"] = display_hol["Vs_Non_Holiday_%"].map(
        "{:+.1f}%".format
    )
    display_hol.columns = [
        "Week Type",
        "Avg Weekly Sales",
        "Weeks Count",
        "vs. Non-Holiday",
    ]
    st.dataframe(display_hol, hide_index=True, use_container_width=True)

    st.warning(
        "**Note on Christmas:** Thanksgiving drives a **+41%** surge, whereas"
        " flagged Christmas weeks sit **-8%** below baseline because the flag"
        " falls on the final week of December (Dec 30/31)—*after* the"
        " pre-Christmas shopping rush."
    )

# --- TAB 4: MACROECONOMY VS STORE-NORMALIZED INDEX ---
with tab4:
  st.subheader("Testing Economic Drivers: Raw Sales vs. Store-Normalized Index")
  st.markdown(
      "Select an economic factor below to see why raw correlations are"
      " misleading until we normalize each store against its own average."
  )

  factor = st.selectbox(
      "Choose External Factor",
      options=["CPI", "Unemployment", "Temperature", "Fuel_Price"],
  )

  # Sample down slightly if all 6,435 rows are selected for ultra-smooth browser rendering
  plot_df = (
      filtered_df.sample(min(2000, len(filtered_df)), random_state=42)
      if len(filtered_df) > 2000
      else filtered_df
  )

  c1, c2 = st.columns(2)

  with c1:
    raw_corr = filtered_df[factor].corr(filtered_df["Weekly_Sales"])
    st.markdown(f"**1. Raw Weekly Sales (Pearson r = `{raw_corr:.3f}`)**")
    fig_raw = px.scatter(
        plot_df,
        x=factor,
        y="Weekly_Sales",
        opacity=0.4,
        trendline="ols",
        trendline_color_override="red",
        labels={"Weekly_Sales": "Raw Weekly Sales ($)"},
    )
    st.plotly_chart(fig_raw, use_container_width=True)

  with c2:
    norm_corr = filtered_df[factor].corr(filtered_df["Sales_Index"])
    st.markdown(
        f"**2. Store-Normalized Sales Index (Pearson r = `{norm_corr:.3f}`)**"
    )
    fig_norm = px.scatter(
        plot_df,
        x=factor,
        y="Sales_Index",
        opacity=0.4,
        trendline="ols",
        trendline_color_override="green",
        labels={"Sales_Index": "Store Sales Index (1.0 = Store Avg)"},
    )
    st.plotly_chart(fig_norm, use_container_width=True)

  st.info(
      "**Analytical Takeaway:** Once each store is indexed to its own baseline"
      " (`Sales_Index = 1.0`), correlations with **CPI (0.002)**,"
      " **Unemployment (-0.018)**, and **Fuel Price (-0.033)** flatten to"
      " zero—proving that regional store differences, not economic shifts,"
      " explained the apparent raw trends."
  )