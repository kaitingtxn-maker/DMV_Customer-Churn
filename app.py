import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="Telco Customer Churn & Segmentation Dashboard",
    page_icon="📊",
    layout="wide",
)

# ---------------------------------------------------------
# Data Loading & Preprocessing (Cached)
# ---------------------------------------------------------
@st.cache_data
def load_and_process_data(uploaded_file=None):
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0)

    # Engineer TotalServices count (0 to 8 active services)
    service_cols = [
        "PhoneService",
        "MultipleLines",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
    ]
    df["TotalServices"] = (df[service_cols] == "Yes").sum(axis=1)

    df_proc = df.copy()

    # Binary encoding
    for col in [
        "Partner",
        "Dependents",
        "PhoneService",
        "PaperlessBilling",
        "Churn",
    ]:
        df_proc[col] = df_proc[col].map({"Yes": 1, "No": 0})

    # Consolidate 'No internet/phone service' into 0 to prevent multicollinearity
    addon_cols = [
        "MultipleLines",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
    ]
    for col in addon_cols:
        df_proc[col] = df_proc[col].map(
            {"Yes": 1, "No": 0, "No internet service": 0, "No phone service": 0}
        )

    # Ordinal encoding for contract commitment length
    df_proc["Contract_Months"] = df_proc["Contract"].map(
        {"Month-to-month": 1, "One year": 12, "Two year": 24}
    )

    # One-hot encode InternetService and PaymentMethod
    df_proc = pd.get_dummies(
        df_proc,
        columns=["InternetService", "PaymentMethod"],
        drop_first=False,
        dtype=int,
    )

    features = [
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
        "TotalServices",
        "Contract_Months",
        "SeniorCitizen",
        "Partner",
        "Dependents",
        "PaperlessBilling",
        "InternetService_DSL",
        "InternetService_Fiber optic",
        "InternetService_No",
    ]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_proc[features])

    return df, df_proc, X_scaled, features


@st.cache_data
def run_clustering(X_scaled, df, df_proc, k_selected=4):
    inertias, sil_scores = [], []
    k_range = list(range(2, 9))

    for k in k_range:
        km = KMeans(n_clusters=k, init="k-means++", random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        inertias.append(km.inertia_)
        sil_scores.append(silhouette_score(X_scaled, labels))

    km_final = KMeans(n_clusters=k_selected, init="k-means++", random_state=42, n_init=10)
    clusters = km_final.fit_predict(X_scaled)

    df_out = df.copy()
    df_proc_out = df_proc.copy()
    df_out["Cluster"] = clusters
    df_proc_out["Cluster"] = clusters

    if k_selected == 4:
        persona_map = {
            3: "High-Value Champions",
            2: "At-Risk Fiber Spenders",
            0: "Mid-Tier DSL Users",
            1: "Low-Spend Voice Loyalists",
        }
        df_out["Segment"] = df_out["Cluster"].map(persona_map)
    else:
        df_out["Segment"] = df_out["Cluster"].apply(lambda c: f"Cluster {c}")

    df_proc_out["Segment"] = df_out["Segment"]

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)
    df_out["PCA1"], df_out["PCA2"] = coords[:, 0], coords[:, 1]
    explained_var = pca.explained_variance_ratio_.sum() * 100

    summary = (
        df_proc_out.groupby(["Cluster", "Segment"])
        .agg(
            Count=("customerID", "count"),
            Avg_Tenure=("tenure", "mean"),
            Avg_Monthly=("MonthlyCharges", "mean"),
            Avg_Total=("TotalCharges", "mean"),
            Avg_Services=("TotalServices", "mean"),
            Avg_Contract_Mo=("Contract_Months", "mean"),
            Churn_Rate_Pct=("Churn", lambda x: x.mean() * 100),
        )
        .round(2)
        .reset_index()
    )

    return k_range, inertias, sil_scores, df_out, df_proc_out, summary, explained_var


# ---------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------
st.sidebar.title("Controls & Filters")
uploaded_file = st.sidebar.file_uploader(
    "Upload Telco CSV (optional)", type=["csv"]
)

try:
    df_raw, df_proc, X_scaled, features = load_and_process_data(uploaded_file)
except FileNotFoundError:
    st.error(
        "Could not find `WA_Fn-UseC_-Telco-Customer-Churn.csv` in the working directory. "
        "Please place the file next to `app.py` or upload it using the sidebar."
    )
    st.stop()

k_clusters = st.sidebar.slider(
    "Number of K-Means Clusters (k)", min_value=2, max_value=8, value=4
)

st.sidebar.markdown("---")
st.sidebar.subheader("EDA Filters")
contract_filter = st.sidebar.multiselect(
    "Contract Type",
    options=df_raw["Contract"].unique().tolist(),
    default=df_raw["Contract"].unique().tolist(),
)
internet_filter = st.sidebar.multiselect(
    "Internet Service",
    options=df_raw["InternetService"].unique().tolist(),
    default=df_raw["InternetService"].unique().tolist(),
)
payment_filter = st.sidebar.multiselect(
    "Payment Method",
    options=df_raw["PaymentMethod"].unique().tolist(),
    default=df_raw["PaymentMethod"].unique().tolist(),
)

# Apply sidebar filters to raw EDA dataframe
df_filtered = df_raw[
    (df_raw["Contract"].isin(contract_filter))
    & (df_raw["InternetService"].isin(internet_filter))
    & (df_raw["PaymentMethod"].isin(payment_filter))
]

# Run clustering on full scaled dataset
k_range, inertias, sil_scores, df_clustered, df_proc_clustered, summary_df, explained_var = (
    run_clustering(X_scaled, df_raw, df_proc, k_selected=k_clusters)
)

# ---------------------------------------------------------
# Main Header & KPIs
# ---------------------------------------------------------
st.title("📊 Telco Customer Churn & Segmentation Dashboard")
st.markdown(
    "Interactive Exploratory Data Analysis (EDA) and K-Means Customer Segmentation for Telco retention insights."
)

if df_filtered.empty:
    st.warning("No records match the selected filters. Adjust your filter selection in the sidebar.")
    st.stop()

total_customers = len(df_filtered)
churn_rate = (df_filtered["Churn"] == "Yes").mean() * 100
avg_monthly = df_filtered["MonthlyCharges"].mean()
avg_tenure = df_filtered["tenure"].mean()
avg_total = df_filtered["TotalCharges"].mean()

kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
kpi1.metric("Customers", f"{total_customers:,}")
kpi2.metric("Churn Rate", f"{churn_rate:.2f}%")
kpi3.metric("Avg Tenure", f"{avg_tenure:.1f} mo")
kpi4.metric("Avg Monthly Charges", f"${avg_monthly:.2f}")
kpi5.metric("Avg Total Charges", f"${avg_total:,.2f}")

st.markdown("---")

# ---------------------------------------------------------
# Tabs
# ---------------------------------------------------------
tab_eda, tab_seg, tab_data = st.tabs(
    ["🔍 Exploratory Data Analysis", "🎯 Customer Segmentation (K-Means)", "📋 Data & Summary Tables"]
)

# ========================== TAB 1: EDA ==========================
with tab_eda:
    st.subheader("Churn Breakdown by Key Segments")

    seg_col = st.selectbox(
        "Select Segment Feature for Churn Rate Breakdown",
        options=[
            "Contract",
            "InternetService",
            "PaymentMethod",
            "SeniorCitizen",
            "TechSupport",
            "OnlineSecurity",
        ],
    )

    col_left, col_right = st.columns([1, 2])
    with col_left:
        ct = pd.crosstab(df_filtered[seg_col], df_filtered["Churn"], normalize="index")
        if "Yes" in ct.columns:
            churn_seg_df = (
                ct["Yes"].mul(100).round(1).reset_index().rename(columns={"Yes": "Churn Rate (%)"})
            )
            st.dataframe(churn_seg_df, use_container_width=True, hide_index=True)
        else:
            st.info("No churned customers in current filter selection.")

    with col_right:
        fig_seg, ax_seg = plt.subplots(figsize=(8, 3.5))
        sns.countplot(
            data=df_filtered,
            x=seg_col,
            hue="Churn",
            palette=["#4c72b0", "#dd8452"],
            ax=ax_seg,
        )
        ax_seg.set_title(f"Churn Count by {seg_col}")
        plt.xticks(rotation=15)
        plt.tight_layout()
        st.pyplot(fig_seg)
        plt.close(fig_seg)

    st.subheader("Full EDA Overview")
    fig_eda, axes = plt.subplots(2, 3, figsize=(18, 10))

    sns.countplot(
        data=df_filtered,
        x="Contract",
        hue="Churn",
        palette=["#4c72b0", "#dd8452"],
        ax=axes[0, 0],
    )
    axes[0, 0].set_title("Churn Count by Contract Type")

    sns.countplot(
        data=df_filtered,
        x="InternetService",
        hue="Churn",
        palette=["#4c72b0", "#dd8452"],
        ax=axes[0, 1],
    )
    axes[0, 1].set_title("Churn Count by Internet Service")

    sns.countplot(
        data=df_filtered,
        y="PaymentMethod",
        hue="Churn",
        palette=["#4c72b0", "#dd8452"],
        ax=axes[0, 2],
    )
    axes[0, 2].set_title("Churn Count by Payment Method")
    axes[0, 2].set_ylabel("")

    sns.histplot(
        data=df_filtered,
        x="tenure",
        hue="Churn",
        kde=True,
        bins=30,
        palette=["#4c72b0", "#dd8452"],
        ax=axes[1, 0],
    )
    axes[1, 0].set_title("Tenure Distribution by Churn Status")

    sns.boxplot(
        data=df_filtered,
        x="Churn",
        y="MonthlyCharges",
        hue="Churn",
        palette=["#4c72b0", "#dd8452"],
        legend=False,
        ax=axes[1, 1],
    )
    axes[1, 1].set_title("Monthly Charges by Churn Status")

    df_corr = df_filtered[["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]].copy()
    df_corr["Churn"] = df_filtered["Churn"].map({"Yes": 1, "No": 0})
    sns.heatmap(
        df_corr.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=axes[1, 2]
    )
    axes[1, 2].set_title("Correlation Matrix (Numerical Features)")

    plt.tight_layout()
    st.pyplot(fig_eda)
    plt.close(fig_eda)

# ========================== TAB 2: CLUSTERING ==========================
with tab_seg:
    st.subheader(f"K-Means Customer Segmentation (k = {k_clusters})")
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    fig_km, axes_km = plt.subplots(2, 2, figsize=(15, 10))

    # 1. Elbow & Silhouette
    ax1 = axes_km[0, 0]
    ax1.set_xlabel("Number of Clusters (k)")
    ax1.set_ylabel("Inertia", color="tab:blue")
    ax1.plot(k_range, inertias, marker="o", color="tab:blue")
    ax1.axvline(k_clusters, color="gray", linestyle=":", alpha=0.8)
    ax1_twin = ax1.twinx()
    ax1_twin.set_ylabel("Silhouette Score", color="tab:orange")
    ax1_twin.plot(k_range, sil_scores, marker="s", linestyle="--", color="tab:orange")
    ax1.set_title("Elbow Method & Silhouette Score")

    # 2. PCA Scatter
    sns.scatterplot(
        data=df_clustered,
        x="PCA1",
        y="PCA2",
        hue="Segment",
        palette="Set2",
        alpha=0.6,
        s=25,
        ax=axes_km[0, 1],
    )
    axes_km[0, 1].set_title(
        f"Customer Segments (PCA: {explained_var:.1f}% Variance)"
    )

    # 3. Tenure vs Monthly Charges
    sns.scatterplot(
        data=df_clustered,
        x="tenure",
        y="MonthlyCharges",
        hue="Segment",
        palette="Set2",
        alpha=0.6,
        s=25,
        ax=axes_km[1, 0],
    )
    axes_km[1, 0].set_title("Tenure vs. Monthly Charges by Segment")

    # 4. Churn Rate by Cluster
    plot_df = summary_df.sort_values("Avg_Total", ascending=False)
    sns.barplot(
        data=plot_df,
        x="Segment",
        y="Churn_Rate_Pct",
        hue="Segment",
        palette="Set2",
        legend=False,
        ax=axes_km[1, 1],
    )
    axes_km[1, 1].set_title("Churn Rate (%) by Segment (Ordered by Total Value)")
    axes_km[1, 1].set_ylim(0, max(62, plot_df["Churn_Rate_Pct"].max() + 8))
    axes_km[1, 1].tick_params(axis="x", rotation=12)
    for idx, row in enumerate(plot_df.itertuples()):
        axes_km[1, 1].text(
            idx,
            row.Churn_Rate_Pct + 1.5,
            f"{row.Churn_Rate_Pct:.1f}%",
            ha="center",
            fontweight="bold",
        )

    plt.tight_layout()
    st.pyplot(fig_km)
    plt.close(fig_km)

# ========================== TAB 3: DATA & STATS ==========================
with tab_data:
    st.subheader("Numerical Summary Statistics & Medians")
    col_s1, col_s2 = st.columns([2, 1])

    with col_s1:
        st.markdown("**Descriptive Statistics**")
        st.dataframe(
            df_filtered[["tenure", "MonthlyCharges", "TotalCharges"]].describe().round(2),
            use_container_width=True,
        )
    with col_s2:
        st.markdown("**Medians**")
        med_df = (
            df_filtered[["tenure", "MonthlyCharges", "TotalCharges"]]
            .median()
            .round(2)
            .reset_index()
            .rename(columns={"index": "Feature", 0: "Median"})
        )
        st.dataframe(med_df, use_container_width=True, hide_index=True)

    st.subheader("Segmented Customer Dataset Preview")
    st.dataframe(df_clustered.head(100), use_container_width=True)

    csv_export = df_clustered.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Segmented Dataset (CSV)",
        data=csv_export,
        file_name="telco_segmented_customers.csv",
        mime="text/csv",
    )
