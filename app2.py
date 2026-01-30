import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import plotly.express as px


# --------------------------------------------------
# Page setup
# --------------------------------------------------
st.set_page_config(
    page_title="Startup Eligibility & Scheme Predictor",
    layout="wide"
)

st.title("🚀 Startup Eligibility & Government Scheme Predictor")

# --------------------------------------------------
# Load models & features
# --------------------------------------------------
@st.cache_resource
def load_models():
    with open("eligibility_model.pkl", "rb") as f:
        eligibility_model = pickle.load(f)

    with open("scheme_model.pkl", "rb") as f:
        scheme_model = pickle.load(f)

    with open("feature_columns.pkl", "rb") as f:
        feature_cols = pickle.load(f)

    return eligibility_model, scheme_model, feature_cols


elig_model, scheme_model, feature_cols = load_models()

# --------------------------------------------------
# Load data
# --------------------------------------------------
@st.cache_data
def load_raw_data():
    return pd.read_csv("raw_data.csv")


@st.cache_data
def load_cleaned_data():
    return pd.read_csv("cleaned_data.csv")


raw_df = load_raw_data()
clean_df = load_cleaned_data()

# --------------------------------------------------
# Sidebar Inputs
# --------------------------------------------------
st.sidebar.header("📋 Founder & Business Details")

founder_age = st.sidebar.number_input(
    "Founder Age", 18, 70, int(raw_df["founder_age"].median())
)

employee_count = st.sidebar.number_input(
    "Employee Count", 1, 500, int(raw_df["employee_count"].median())
)

credit_score = st.sidebar.number_input(
    "Credit Score", 300, 900, int(raw_df["credit_score"].median())
)

business_age = st.sidebar.number_input(
    "Business Age (years)", 0.0, 50.0, 3.0
)

education = st.sidebar.selectbox(
    "Education", sorted(raw_df["education"].dropna().unique())
)

sector = st.sidebar.selectbox(
    "Sector", sorted(raw_df["sector"].dropna().unique())
)

location_type = st.sidebar.selectbox(
    "Location Type", sorted(raw_df["location_type"].dropna().unique())
)

registered = st.sidebar.selectbox(
    "Registered", sorted(raw_df["registered"].dropna().unique())
)

has_gst = st.sidebar.selectbox(
    "Has GST", sorted(raw_df["has_gst"].dropna().unique())
)

women_owned = st.sidebar.selectbox(
    "Women Owned", sorted(raw_df["women_owned"].dropna().unique())
)

business_type = st.sidebar.selectbox(
    "Business Type", ["Pvt Ltd", "LLP", "Proprietorship"]
)

# --------------------------------------------------
# Create input dataframe
# --------------------------------------------------
input_df = pd.DataFrame({
    "founder_age": [founder_age],
    "employee_count": [employee_count],
    "credit_score": [credit_score],
    "business_age": [business_age],
    "education": [education],
    "sector": [sector],
    "location_type": [location_type],
    "registered": [registered],
    "has_gst": [has_gst],
    "women_owned": [women_owned],
    "business_type": [business_type]
})

st.subheader("🧾 Applicant Summary")
st.dataframe(input_df, use_container_width=True)

# --------------------------------------------------
# Encoding (same as training)
# --------------------------------------------------
encoded_input = pd.get_dummies(
    input_df,
    columns=[
        "education",
        "sector",
        "location_type",
        "registered",
        "has_gst",
        "women_owned",
        "business_type"
    ],
    drop_first=True
)

# Align columns with training data
for col in feature_cols:
    if col not in encoded_input.columns:
        encoded_input[col] = 0

encoded_input = encoded_input[feature_cols]

# --------------------------------------------------
# Prediction
# --------------------------------------------------
if st.button("🔮 Predict Eligibility"):
    eligibility = elig_model.predict(encoded_input)[0]

    if eligibility == 1:
        st.success("✅ Eligible for Government Schemes")

        scheme = scheme_model.predict(encoded_input)[0]
        st.info(f"🏆 Recommended Scheme: **{scheme}**")

    else:
        st.error("❌ Not Eligible for Government Schemes")

# --------------------------------------------------
# Visual Insights
# --------------------------------------------------
# --------------------------------------------------
# Visual Insights
# --------------------------------------------------
# ==================================================
# INSIGHTS DASHBOARD (RESPONSIVE + PLOTLY)
# ==================================================
st.header("📊 Business Insights Dashboard")

tab1, tab2, tab3 = st.tabs([
    "📍 Demographics",
    "🏢 Sector & Location",
    "💰 Schemes & Eligibility"
])

# ---------------- TAB 1 ----------------
with tab1:
    col1, col2 = st.columns(2)

    with col1:
        edu_counts = raw_df["education"].value_counts()
        fig = px.bar(
            edu_counts,
            x=edu_counts.index,
            y=edu_counts.values,
            title="Education Qualification of Business Owners"
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        service_df = raw_df[raw_df["sector"] == "Service"]
        gender_map = service_df["women_owned"].map({
            "Yes": "Women",
            "No": "Men"
        })
        gender_counts = gender_map.value_counts()

        fig = px.pie(
            names=gender_counts.index,
            values=gender_counts.values,
            title="Service Sector Ownership by Gender"
        )
        st.plotly_chart(fig, use_container_width=True)

# ---------------- TAB 2 ----------------
with tab2:
    col1, col2 = st.columns(2)

    with col1:
        urban_df = raw_df[raw_df["location_type"] == "Urban"]
        sector_share = urban_df["sector"].value_counts()

        fig = px.pie(
            names=sector_share.index,
            values=sector_share.values,
            title="Sector Share in Urban Area"
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        tech_count = len(urban_df[urban_df["sector"] == "Tech"])
        service_count = len(urban_df[urban_df["sector"] == "Service"])

        compare_df = pd.DataFrame({
            "Sector": ["Tech", "Service"],
            "Count": [tech_count, service_count]
        })

        fig = px.bar(
            compare_df,
            x="Sector",
            y="Count",
            title="Tech vs Service Businesses in Urban Area"
        )
        st.plotly_chart(fig, use_container_width=True)

# ---------------- TAB 3 ----------------
with tab3:
    col1, col2 = st.columns(2)

    with col1:
        elig_counts = raw_df["is_eligible"].map({
            1: "Eligible",
            0: "Not Eligible"
        }).value_counts()

        fig = px.bar(
            elig_counts,
            x=elig_counts.index,
            y=elig_counts.values,
            title="Eligibility for Government Schemes"
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        scheme_counts = raw_df["scheme"].value_counts()

        fig = px.pie(
            names=scheme_counts.index,
            values=scheme_counts.values,
            title="Share of Government Schemes"
        )
        st.plotly_chart(fig, use_container_width=True)



# --------------------------------------------------
# Data viewers
# --------------------------------------------------
with st.expander("📂 View Raw Dataset"):
    st.dataframe(raw_df, use_container_width=True)

with st.expander("🧹 View Cleaned Dataset"):
    st.dataframe(clean_df, use_container_width=True)
