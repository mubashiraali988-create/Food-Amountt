"""
Food Delivery Orders - Data Cleaning and Analysis Dashboard

Streamlit version of the Colab assignment notebook.

Run with:
    pip install streamlit pandas matplotlib seaborn
    streamlit run app.py
"""

import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

REQUIRED_COLUMNS = [
    "Order_ID",
    "City",
    "Time_Slot",
    "Delivery_Min",
    "Order_Amount",
    "Status",
]
DEFAULT_CSV = "mdJrRQ (2).csv"

st.set_page_config(page_title="Food Delivery Analysis", layout="wide")


# ---------------------------------------------------------------------------
# Data loading and cleaning
# ---------------------------------------------------------------------------
@st.cache_data
def load_data(source) -> pd.DataFrame:
    return pd.read_csv(source)


def clean_data(raw: pd.DataFrame, max_delivery: int, max_amount: int):
    """Apply the cleaning steps from the notebook and return the clean data
    together with a log of what was changed."""
    df = raw.copy()
    log = {"Rows loaded": len(df)}

    # Duplicate rows
    duplicates = int(df.duplicated().sum())
    df = df.drop_duplicates()
    log["Duplicate rows removed"] = duplicates

    # Standardise text columns (strip spaces, consistent capitalisation)
    for col in ["City", "Time_Slot", "Status"]:
        df[col] = df[col].astype(str).str.strip().str.title()

    # Missing values
    missing_delivery = int(df["Delivery_Min"].isnull().sum())
    median_delivery = df["Delivery_Min"].median()
    df["Delivery_Min"] = df["Delivery_Min"].fillna(median_delivery)
    log["Missing Delivery_Min filled with median"] = missing_delivery

    missing_amount = int(df["Order_Amount"].isnull().sum())
    df = df.dropna(subset=["Order_Amount"])
    log["Rows dropped (missing Order_Amount)"] = missing_amount

    # Outliers
    before = len(df)
    clean_df = df[
        (df["Delivery_Min"] <= max_delivery) & (df["Order_Amount"] <= max_amount)
    ].copy()
    log["Outlier rows removed"] = before - len(clean_df)
    log["Clean rows remaining"] = len(clean_df)

    return clean_df, log


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.header("Data source")
uploaded = st.sidebar.file_uploader("Upload the orders CSV file", type=["csv"])

st.sidebar.header("Cleaning settings")
max_delivery = st.sidebar.slider(
    "Maximum delivery time (minutes)", 30, 300, 120, step=5
)
max_amount = st.sidebar.slider(
    "Maximum order amount (PKR)", 2000, 40000, 10000, step=500
)

st.sidebar.header("Analysis settings")
slow_threshold = st.sidebar.slider(
    "Slow delivery threshold (minutes)", 30, 120, 50, step=5
)
target_line = st.sidebar.slider(
    "Target delivery time line on chart (minutes)", 20, 90, 45, step=5
)

# ---------------------------------------------------------------------------
# Main page
# ---------------------------------------------------------------------------
st.title("Food Delivery Orders Analysis")
st.write(
    "Upload the orders dataset to clean it and explore delivery times, "
    "order amounts and order status across cities and time slots."
)

if uploaded is not None:
    raw_df = load_data(uploaded)
elif os.path.exists(DEFAULT_CSV):
    raw_df = load_data(DEFAULT_CSV)
    st.sidebar.info(f"Using local file: {DEFAULT_CSV}")
else:
    st.info("Please upload a CSV file from the sidebar to begin.")
    st.stop()

missing_cols = [c for c in REQUIRED_COLUMNS if c not in raw_df.columns]
if missing_cols:
    st.error(
        "The uploaded file is missing these required columns: "
        + ", ".join(missing_cols)
    )
    st.stop()

clean_df, log = clean_data(raw_df, max_delivery, max_amount)

if clean_df.empty:
    st.warning("No rows remain after cleaning. Try relaxing the cleaning settings.")
    st.stop()

tab_raw, tab_clean, tab_analysis, tab_charts = st.tabs(
    ["Raw Data", "Cleaning Report", "Analysis", "Charts"]
)

# ---- Raw data -------------------------------------------------------------
with tab_raw:
    st.subheader("Raw data preview")
    c1, c2 = st.columns(2)
    with c1:
        st.write("First 5 rows")
        st.dataframe(raw_df.head(), use_container_width=True)
    with c2:
        st.write("Last 5 rows")
        st.dataframe(raw_df.tail(), use_container_width=True)

    st.subheader("Missing values per column")
    st.dataframe(
        raw_df.isnull().sum().rename("Missing values").to_frame(),
        use_container_width=True,
    )

    st.subheader("Summary statistics")
    st.dataframe(raw_df.describe(), use_container_width=True)

# ---- Cleaning report ------------------------------------------------------
with tab_clean:
    st.subheader("What was changed")
    st.table(pd.Series(log, name="Count").to_frame())

    metric_cols = st.columns(3)
    metric_cols[0].metric("Rows before", len(raw_df))
    metric_cols[1].metric("Rows after", len(clean_df))
    metric_cols[2].metric("Rows removed", len(raw_df) - len(clean_df))

    st.subheader("Clean data")
    st.dataframe(clean_df, use_container_width=True)
    st.download_button(
        "Download clean data as CSV",
        data=clean_df.to_csv(index=False).encode("utf-8"),
        file_name="clean_orders.csv",
        mime="text/csv",
    )

# ---- Analysis -------------------------------------------------------------
with tab_analysis:
    st.subheader("Key figures")
    slow_delivered = clean_df[
        (clean_df["Delivery_Min"] > slow_threshold)
        & (clean_df["Status"] == "Delivered")
    ]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total orders", len(clean_df))
    k2.metric("Average delivery (min)", f"{clean_df['Delivery_Min'].mean():.1f}")
    k3.metric("Average order (PKR)", f"{clean_df['Order_Amount'].mean():,.0f}")
    k4.metric(
        f"Slow delivered orders (> {slow_threshold} min)", len(slow_delivered)
    )

    st.subheader("Average by City and Time Slot")
    summary = (
        clean_df.groupby(["City", "Time_Slot"])[["Delivery_Min", "Order_Amount"]]
        .mean()
        .round(1)
    )
    st.dataframe(summary, use_container_width=True)

    st.subheader(f"Slow delivered orders (> {slow_threshold} minutes)")
    st.dataframe(slow_delivered, use_container_width=True)

    st.subheader("Order status breakdown")
    status_counts = clean_df["Status"].value_counts().rename("Orders").to_frame()
    st.dataframe(status_counts, use_container_width=True)

# ---- Charts ---------------------------------------------------------------
with tab_charts:
    st.subheader("Orders per time slot by status")
    fig1, ax1 = plt.subplots(figsize=(8, 4))
    sns.countplot(
        data=clean_df, x="Time_Slot", hue="Status", palette="Set2", ax=ax1
    )
    ax1.set_title("Orders per Time Slot (Categorized by Status)")
    ax1.set_xlabel("Time Slot")
    ax1.set_ylabel("Number of Orders")
    ax1.legend(title="Status")
    st.pyplot(fig1)

    st.subheader("Average delivery time by city")
    fig2, ax2 = plt.subplots(figsize=(8, 4))
    sns.barplot(
        data=clean_df,
        x="City",
        y="Delivery_Min",
        hue="Time_Slot",
        errorbar=None,
        ax=ax2,
    )
    ax2.axhline(
        y=target_line,
        linestyle="--",
        color="red",
        label=f"Target ({target_line} min)",
    )
    ax2.set_title(
        "Average Delivery Time by City (Categorized by Time Slot)",
        fontfamily="serif",
    )
    ax2.set_xlabel("City")
    ax2.set_ylabel("Average Delivery Time (Minutes)", fontfamily="monospace")
    ax2.legend(title="Time Slot")
    st.pyplot(fig2)

    st.subheader("Order amount vs delivery time")
    fig3, ax3 = plt.subplots(figsize=(8, 4))
    sns.scatterplot(
        data=clean_df,
        x="Order_Amount",
        y="Delivery_Min",
        hue="City",
        palette="Set1_r",
        s=70,
        alpha=0.8,
        ax=ax3,
    )
    ax3.set_title("Order Amount vs Delivery Time (Categorized by City)")
    ax3.grid(True, alpha=0.3)
    ax3.legend(title="City")
    ax3.set_xlabel("Order Amount (PKR)", fontsize=11, color="darkgreen")
    ax3.set_ylabel("Delivery Time (Minutes)")
    st.pyplot(fig3)
