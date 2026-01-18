import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="Job Acceptance Prediction System",
    layout="wide"
)

st.title("🎯 Job Acceptance Prediction System")
st.write("EDA & ML Analytics Dashboard")

# -----------------------------
# Load Data
# -----------------------------
@st.cache_data
def load_data():
    return pd.read_csv("cleaned_job_updated_data.csv")

df = load_data()

# -----------------------------
# Sidebar Navigation
# -----------------------------
section = st.sidebar.radio(
    "Select Analysis Section",
    [
        "Academic Performance",
        "Skills & Interview",
        "Certifications Impact",
        "Placement Analysis",
        "Operational Insights",
        "ML Feature Importance"
    ]
)

# =========================================================
# 1️⃣ Academic Performance
# =========================================================
if section == "Academic Performance":
    st.subheader("📘 Academic Scores vs Placement Outcome")

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.boxplot(x='status', y='degree_percentage', data=df, ax=ax)
    ax.set_xlabel("Placement Status (0 = Not Placed, 1 = Placed)")
    ax.set_ylabel("Degree Percentage")
    ax.set_title("Degree Percentage vs Placement Status")
    st.pyplot(fig)

# =========================================================
# 2️⃣ Skills Match vs Interview Performance
# =========================================================
elif section == "Skills & Interview":
    st.subheader("🧠 Skills Match vs Interview Performance")

    temp_df = df.assign(
        interview_score=
        0.5 * df['technical_score'] +
        0.3 * df['aptitude_score'] +
        0.2 * df['communication_score']
    )

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.scatterplot(
        x='skills_match_percentage',
        y='interview_score',
        hue='status',
        data=temp_df,
        ax=ax
    )
    ax.set_title("Skills Match vs Interview Score")
    ax.set_xlabel("Skills Match Percentage")
    ax.set_ylabel("Interview Score")
    st.pyplot(fig)

# =========================================================
# 3️⃣ Certifications Impact
# =========================================================
elif section == "Certifications Impact":
    st.subheader("📜 Certifications vs Job Acceptance")

    cert_acceptance = (
        df.groupby('certifications_count')['status']
        .value_counts(normalize=True)
        .unstack() * 100
    )

    fig, ax = plt.subplots(figsize=(7, 4))
    cert_acceptance.plot(kind='bar', stacked=True, ax=ax)
    ax.set_ylabel("Percentage (%)")
    ax.set_xlabel("Number of Certifications")
    ax.set_title("Certifications Impact on Job Acceptance")
    ax.legend(title="Status", labels=["Not Placed", "Placed"])
    st.pyplot(fig)

# =========================================================
# 4️⃣ Placement Analysis
# =========================================================
elif section == "Placement Analysis":
    st.subheader("🏢 Experience vs Placement Success")

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.boxplot(x='status', y='years_of_experience', data=df, ax=ax)
    ax.set_xlabel("Placement Status")
    ax.set_ylabel("Years of Experience")
    ax.set_title("Experience vs Placement Success")
    st.pyplot(fig)

# =========================================================
# 5️⃣ Operational Insights – Dropout Risk
# =========================================================
elif section == "Operational Insights":
    st.subheader("⚠️ Dropout Risk Identification")

    temp_df = df.assign(
        dropout_risk=(
            (df['academic_performance_band'] == 'Low') &
            (df['skills_match_level'] == 'Low') &
            (df['employability_score_level'] == 'Low')
        )
    )

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.countplot(x='dropout_risk', hue='status', data=temp_df, ax=ax)
    ax.set_title("Dropout Risk vs Placement Outcome")
    ax.set_xlabel("Dropout Risk (True = High Risk)")
    ax.set_ylabel("Candidate Count")
    st.pyplot(fig)

# =========================================================
# 6️⃣ ML Feature Importance
# =========================================================
elif section == "ML Feature Importance":
    st.subheader("🤖 Feature Importance (Logistic Regression)")
    st.info("Model trained on full dataset for feature importance interpretation (EDA purpose).")

    numeric_features = df.select_dtypes(include=np.number).columns.tolist()
    if 'status' in numeric_features:
        numeric_features.remove('status')

    X = df[numeric_features]
    y = df['status']

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = LogisticRegression(max_iter=500)
    model.fit(X_scaled, y)

    coefficients = pd.Series(model.coef_[0], index=numeric_features)
    coefficients = coefficients.sort_values(key=abs, ascending=False)

    fig, ax = plt.subplots(figsize=(8, 6))
    coefficients.plot(kind='barh', ax=ax)
    ax.set_title("Feature Importance Based on Logistic Regression")
    ax.set_xlabel("Coefficient Value")
    st.pyplot(fig)

    st.subheader("📊 Coefficient Table")
    st.dataframe(
        coefficients.reset_index().rename(
            columns={'index': 'Feature', 0: 'Coefficient'}
        )
    )

# =========================================================
# Footer
# =========================================================
st.markdown("---")
st.caption("Job Acceptance Prediction System | EDA & ML Analytics")
