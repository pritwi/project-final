import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt

# --------------------------------------------------
# Page setup
# --------------------------------------------------
st.set_page_config(page_title="Startup Eligibility & Scheme Predictor", layout="wide")

st.title("Startup Eligibility & Government Scheme Predictor")
st.caption("Two-stage machine learning system for eligibility screening and scheme recommendation")
st.divider()

# --------------------------------------------------
# Model Explanation
# --------------------------------------------------
st.header("🌟 How This Model Works")

st.markdown("""
**Stage 1 – Eligibility Classification**
- A Random Forest classifier predicts whether a business is eligible for any government scheme.

**Stage 2 – Scheme Recommendation**
- Only eligible businesses are passed to a second Random Forest classifier.
- The model predicts the most suitable government scheme (e.g., Mudra, SIDBI).
""")

st.caption("This two-stage design mirrors real-world policy screening and avoids invalid scheme assignment.")
st.divider()

# --------------------------------------------------
# Feature & Scheme Explanation
# --------------------------------------------------
st.header("📘 Input, Output & Scheme Overview")

st.caption(
    "Below is an explanation of each input feature, model outputs, "
    "and a brief introduction to the government schemes used in this project."
)

# -----------------------------
# INPUT FEATURES
# -----------------------------
st.subheader("🔹 Input Features Explained")

st.markdown("""
- **Founder Age**  
  Age of the business founder. It helps assess experience and risk profile.

- **Employee Count**  
  Total number of employees working in the business, indicating business scale.

- **Credit Score**  
  Financial credibility score used to evaluate repayment capability.

- **Business Age (Years)**  
  Number of years the business has been operational, reflecting stability.

- **Education**  
  Highest educational qualification of the founder, linked to business literacy.

- **Sector**  
  Industry category of the business (e.g., Tech, Service, Manufacturing).

- **Location Type**  
  Indicates whether the business operates in an Urban or Rural area.

- **Registered**  
  Shows whether the business is officially registered with authorities.

- **Has GST**  
  Indicates GST registration status, reflecting tax compliance.

- **Women Owned**  
  Specifies if the business is owned or led by a woman entrepreneur.

- **Business Type**  
  Legal structure of the business such as Proprietorship, LLP, or Private Limited.
""")

st.divider()

# -----------------------------
# OUTPUT FEATURES
# -----------------------------
st.subheader("🔹 Model Outputs Explained")

st.markdown("""
- **Eligibility Status (Stage 1 Output)**  
  Predicts whether a business qualifies for any government support scheme.

- **Recommended Scheme (Stage 2 Output)**  
  If eligible, the model suggests the most suitable government scheme for the business.
""")

st.divider()

# -----------------------------
# SCHEME INTRODUCTION
# -----------------------------
st.subheader("🔹 Government Schemes – Brief Introduction")

st.markdown("""
- **MUDRA Loan**  
  Designed to support micro and small enterprises by providing collateral-free loans.

- **SIDBI Assistance**  
  Offers financial support and refinancing options to MSMEs for growth and expansion.

- **CGTMSE**  
  Provides credit guarantee cover to lenders for loans given to small businesses without collateral.

- **Startup India Schemes**  
  Aims to promote innovation and entrepreneurship through funding, tax benefits, and mentoring.
""")



st.divider()


# --------------------------------------------------
# Load models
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

founder_age = st.sidebar.number_input("Founder Age", 18, 70, int(raw_df["founder_age"].median()))
employee_count = st.sidebar.number_input("Employee Count", 1, 500, int(raw_df["employee_count"].median()))
credit_score = st.sidebar.number_input("Credit Score", 300, 900, int(raw_df["credit_score"].median()))
business_age = st.sidebar.number_input("Business Age (years)", 0.0, 50.0, 3.0)

education = st.sidebar.selectbox("Education", sorted(raw_df["education"].dropna().unique()))
sector = st.sidebar.selectbox("Sector", sorted(raw_df["sector"].dropna().unique()))
location_type = st.sidebar.selectbox("Location Type", sorted(raw_df["location_type"].dropna().unique()))
registered = st.sidebar.selectbox("Registered", sorted(raw_df["registered"].dropna().unique()))
has_gst = st.sidebar.selectbox("Has GST", sorted(raw_df["has_gst"].dropna().unique()))
women_owned = st.sidebar.selectbox("Women Owned", sorted(raw_df["women_owned"].dropna().unique()))
business_type = st.sidebar.selectbox("Business Type", ["Pvt Ltd", "LLP", "Proprietorship"])



# --------------------------------------------------
# Applicant Summary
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

st.subheader("🎯 Eligibility Checker")
st.dataframe(input_df, use_container_width=True)

st.info(
    "Use the **left sidebar** to set founder and business details. "
    "Once satisfied, click **Predict Eligibility** below."
)

# --------------------------------------------------
# Encoding
# --------------------------------------------------
encoded_input = pd.get_dummies(
    input_df,
    columns=["education","sector","location_type","registered","has_gst","women_owned","business_type"],
    drop_first=True
)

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

st.divider()

# --------------------------------------------------
# INSIGHTS SECTION
# --------------------------------------------------
st.header("📊 Data Exploration & Insights")
st.caption("Data exploration and insights with charts, plots, etc from the data")

# Utility
def pct(a, b): 
    return round((a / b) * 100, 2) if b != 0 else 0

# --------------------------------------------------
# INSIGHT TABS
# --------------------------------------------------
tab3, tab2, tab1 = st.tabs([
    "💰 Schemes & Eligibility",
    "🏢 Sector & Location",
    "👤 Demographics"
])



# ==================================================
# TAB 1: SCHEMES & ELIGIBILITY
# ==================================================
with tab3:
    st.subheader("Scheme & Eligibility Analysis")

    col1, col2 = st.columns(2)

    # Eligibility distribution
    with col1:
        fig, ax = plt.subplots(figsize=(4,3))
        raw_df["is_eligible"].map({1: "Eligible", 0: "Not Eligible"}).value_counts().plot(kind="bar", ax=ax)
        ax.set_title("Eligibility Status of Businesses")
        ax.set_xlabel("Eligibility")
        ax.set_ylabel("Number of Businesses")
        st.pyplot(fig)

    # Scheme count
    with col2:
        fig, ax = plt.subplots(figsize=(4,3))
        raw_df["scheme"].value_counts().plot(kind="bar", ax=ax)
        ax.set_title("Count of Businesses per Government Scheme")
        ax.set_xlabel("Scheme")
        ax.set_ylabel("Number of Businesses")
        st.pyplot(fig)

    st.divider()

    # Scheme share
    fig, ax = plt.subplots(figsize=(4,4))
    raw_df["scheme"].value_counts().plot(kind="pie", autopct="%1.1f%%", ax=ax)
    ax.set_title("Share of Each Government Scheme")
    ax.set_ylabel("")
    st.pyplot(fig)

st.divider()


# ==================================================
# TAB 2: DEMOGRAPHICS
# ==================================================
with tab1:
    st.subheader("Founder Demographics & Profile")

    col1, col2 = st.columns(2)

    # Education distribution
    with col1:
        fig, ax = plt.subplots(figsize=(4,3))
        raw_df["education"].value_counts().plot(kind="bar", ax=ax)
        ax.set_title("Education Qualification of Business Owners")
        ax.set_xlabel("Education Level")
        ax.set_ylabel("Number of Founders")
        st.pyplot(fig)

    # Service sector ownership by gender
    st.markdown("**Tech Sector Ownership by Gender**")

    service_df = raw_df[raw_df["sector"] == "Tech"]
    if not service_df.empty:
        gender_map = service_df["women_owned"].map({"Yes": "Women", "No": "Men"})
        fig, ax = plt.subplots(figsize=(4,4))
        gender_map.value_counts().plot(kind="pie", autopct="%1.1f%%", ax=ax)
        ax.set_title("Women vs Men Ownership in Tech Sector")
        ax.set_ylabel("")
        st.pyplot(fig)
    else:
        st.warning("No Tech sector data available.")

    # Female founders in rural areas
    female = raw_df[raw_df["women_owned"] == "Yes"]
    female_rural = female[female["location_type"] == "Rural"]
    st.metric(
        "Chance of Female Founder Operating in Rural Area (%)",
        f"{pct(len(female_rural), len(female))}%"
    )

    # Credit score distribution
    with col2:
        fig, ax = plt.subplots(figsize=(4,3))
        raw_df["credit_score"].hist(bins=30, ax=ax)
        ax.set_title("Credit Score Distribution of Founders")
        ax.set_xlabel("Credit Score")
        ax.set_ylabel("Count")
        st.pyplot(fig)

    st.divider()



# ==================================================
# TAB 3: SECTOR & LOCATION
# ==================================================
with tab2:
    st.subheader("Business Distribution by Sector & Location")

    col1, col2 = st.columns(2)

    # Location type share
    with col1:
        fig, ax = plt.subplots(figsize=(4,4))
        raw_df["location_type"].value_counts().plot(kind="pie", autopct="%1.1f%%", ax=ax)
        ax.set_title("Share of Businesses by Location Type")
        ax.set_ylabel("")
        st.pyplot(fig)

    # Sector share in urban area
    with col2:
        urban_df = raw_df[raw_df["location_type"] == "Urban"]
        fig, ax = plt.subplots(figsize=(4,4))
        urban_df["sector"].value_counts().plot(kind="pie", autopct="%1.1f%%", ax=ax)
        ax.set_title("Sector Distribution in Urban Areas")
        ax.set_ylabel("")
        st.pyplot(fig)

    st.divider()

    col3, col4 = st.columns(2)

    # Business type vs employees
    with col3:
        fig, ax = plt.subplots(figsize=(4,3))
        raw_df.groupby("business_type")["employee_count"].mean().plot(kind="bar", ax=ax)
        ax.set_title("Average Employee Count by Business Type")
        ax.set_xlabel("Business Type")
        ax.set_ylabel("Average Employees")
        st.pyplot(fig)

    # Tech vs Manufacturing (Urban)
    with col4:
        tech = len(urban_df[urban_df["sector"] == "Tech"])
        manu = len(urban_df[urban_df["sector"] == "Manufacturing"])
        fig, ax = plt.subplots(figsize=(4,3))
        ax.bar(["Tech", "Manufacturing"], [tech, manu])
        ax.set_title("Tech vs Manufacturing Businesses in Urban Areas")
        ax.set_xlabel("Sector")
        ax.set_ylabel("Number of Businesses")
        st.pyplot(fig)



# --------------------------------------------------
# Data viewers
# --------------------------------------------------
with st.expander("📂 View Raw Dataset"):
    st.dataframe(raw_df, use_container_width=True)

with st.expander("🧹 View Cleaned Dataset"):
    st.dataframe(clean_df, use_container_width=True)
