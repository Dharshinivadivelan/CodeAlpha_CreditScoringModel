import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go

# ============================
# Load Model and Feature Names
# ============================
model = joblib.load("models/credit_scoring_model.pkl")
feature_names = joblib.load("models/feature_names.pkl")

# ============================
# Page Configuration
# ============================
st.set_page_config(
    page_title="AI Credit Scoring System",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ============================
# Custom CSS
# ============================
st.markdown("""
<style>
    /* Overall page */
    .main {
        background-color: #f5f7fa;
    }

    /* Hide default Streamlit chrome we don't need */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    /* Header banner */
    .app-header {
        background: linear-gradient(135deg, #1e3a5f 0%, #2c5282 50%, #2b6cb0 100%);
        padding: 2.2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 1.8rem;
        box-shadow: 0 8px 24px rgba(30, 58, 95, 0.25);
    }
    .app-header h1 {
        color: #ffffff;
        font-size: 2.1rem;
        font-weight: 700;
        margin-bottom: 0.3rem;
    }
    .app-header p {
        color: #cbd9ee;
        font-size: 1.02rem;
        margin: 0;
    }

    /* Section cards */
    .section-card {
        background: #ffffff;
        border-radius: 14px;
        padding: 1.6rem 1.8rem 0.6rem 1.8rem;
        margin-bottom: 1.3rem;
        box-shadow: 0 2px 10px rgba(0,0,0,0.06);
        border: 1px solid #eef1f5;
    }
    .section-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #1e3a5f !important;
        margin-bottom: 0.9rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }

    /* Make section card area force dark text regardless of theme */
    .section-card, .section-card * {
        color: #2d3748;
    }
    .section-card .section-title {
        color: #1e3a5f !important;
    }

    /* Predict button */
    div.stButton > button {
        background: linear-gradient(135deg, #2b6cb0 0%, #1e3a5f 100%);
        color: white;
        font-weight: 700;
        font-size: 1.05rem;
        padding: 0.75rem 0;
        border-radius: 10px;
        border: none;
        box-shadow: 0 4px 14px rgba(43, 108, 176, 0.35);
        transition: all 0.2s ease;
    }
    div.stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 6px 18px rgba(43, 108, 176, 0.45);
        color: white;
    }

    /* Result cards */
    .result-card {
        border-radius: 16px;
        padding: 1.8rem 2rem;
        margin-top: 0.5rem;
        box-shadow: 0 6px 20px rgba(0,0,0,0.08);
    }
    .result-approve {
        background: linear-gradient(135deg, #e6f7ee 0%, #d1f2e1 100%);
        border-left: 6px solid #18a558;
    }
    .result-review {
        background: linear-gradient(135deg, #fff8e6 0%, #ffefc7 100%);
        border-left: 6px solid #e8a317;
    }
    .result-reject {
        background: linear-gradient(135deg, #fdeaea 0%, #fbd6d6 100%);
        border-left: 6px solid #d64545;
    }
    .result-title {
        font-size: 1.5rem;
        font-weight: 800;
        margin-bottom: 0.2rem;
        color: #1a1a1a !important;
        opacity: 1 !important;
    }
    .result-sub {
        font-size: 1rem;
        margin-bottom: 0.6rem;
        color: #333333 !important;
        opacity: 1 !important;
        font-weight: 600;
    }
    .result-card p {
        color: #1a1a1a !important;
    }

    /* Custom metric boxes (replaces st.metric for guaranteed contrast) */
    .metric-row {
        display: flex;
        gap: 1rem;
        flex-wrap: wrap;
    }
    .metric-box {
        background: #ffffff;
        border: 1px solid #e6e9ee;
        border-radius: 10px;
        padding: 0.9rem 1.1rem;
        flex: 1;
        min-width: 120px;
        box-shadow: 0 2px 6px rgba(0,0,0,0.04);
    }
    .metric-label {
        font-size: 0.82rem;
        color: #6b7280 !important;
        font-weight: 600;
        margin-bottom: 0.25rem;
    }
    .metric-value {
        font-size: 1.6rem;
        color: #1a1a1a !important;
        font-weight: 700;
    }

    /* Footer */
    .app-footer {
        text-align: center;
        color: #8a93a3;
        font-size: 0.85rem;
        margin-top: 2.5rem;
        padding-top: 1rem;
        border-top: 1px solid #e6e9ee;
    }

    /* Input labels */
    label, .stSelectbox label, .stNumberInput label {
        font-weight: 600 !important;
        color: #2d3748 !important;
        opacity: 1 !important;
    }
</style>
""", unsafe_allow_html=True)

# ============================
# Header
# ============================
st.markdown("""
<div class="app-header">
    <h1>💳 AI Credit Scoring System</h1>
    <p>Predict loan default risk instantly using a Random Forest machine learning model.
    Fill in the applicant details below and click <b>Predict Credit Risk</b>.</p>
</div>
""", unsafe_allow_html=True)

# ============================
# Input Layout
# ============================
left, right = st.columns(2, gap="medium")

with left:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">👤 Applicant Profile</div>', unsafe_allow_html=True)

    person_age = st.number_input("Age", 18, 100, 30)
    person_income = st.number_input("Annual Income (₹)", 0, 10_000_000, 50000, step=1000)
    person_home_ownership = st.selectbox(
        "Home Ownership",
        ["RENT", "OWN", "MORTGAGE", "OTHER"]
    )
    person_emp_length = st.number_input(
        "Employment Length (Years)",
        min_value=0.0,
        value=5.0
    )
    loan_intent = st.selectbox(
        "Loan Purpose",
        [
            "EDUCATION",
            "MEDICAL",
            "VENTURE",
            "PERSONAL",
            "HOMEIMPROVEMENT",
            "DEBTCONSOLIDATION"
        ]
    )
    st.markdown('</div>', unsafe_allow_html=True)

with right:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">💰 Loan & Credit Details</div>', unsafe_allow_html=True)

    loan_grade = st.selectbox(
        "Loan Grade",
        ["A", "B", "C", "D", "E", "F", "G"]
    )

    loan_amnt = st.number_input(
        "Loan Amount (₹)",
        min_value=0,
        value=10000,
        step=500
    )

    loan_int_rate = st.number_input(
        "Interest Rate (%)",
        min_value=0.0,
        value=10.0
    )

    loan_percent_income = st.number_input(
        "Loan Percent of Income",
        min_value=0.0,
        value=0.20,
        format="%.2f"
    )

    cb_person_default_on_file = st.selectbox(
        "Previous Default on File",
        ["N", "Y"]
    )

    cb_person_cred_hist_length = st.number_input(
        "Credit History Length (Years)",
        min_value=0,
        value=5
    )
    st.markdown('</div>', unsafe_allow_html=True)

# ============================
# Encoding Maps
# ============================
home_map = {
    "MORTGAGE": 0,
    "OTHER": 1,
    "OWN": 2,
    "RENT": 3
}

intent_map = {
    "DEBTCONSOLIDATION": 0,
    "EDUCATION": 1,
    "HOMEIMPROVEMENT": 2,
    "MEDICAL": 3,
    "PERSONAL": 4,
    "VENTURE": 5
}

grade_map = {
    "A": 0,
    "B": 1,
    "C": 2,
    "D": 3,
    "E": 4,
    "F": 5,
    "G": 6
}

default_map = {
    "N": 0,
    "Y": 1
}

# ============================
# Gauge Chart Helper
# ============================
def make_gauge(probability, color):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=probability * 100,
        number={"suffix": "%", "font": {"size": 42, "color": "#1e3a5f"}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#8a93a3"},
            "bar": {"color": color, "thickness": 0.28},
            "bgcolor": "white",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 20], "color": "#e6f7ee"},
                {"range": [20, 50], "color": "#fff8e6"},
                {"range": [50, 100], "color": "#fdeaea"},
            ],
            "threshold": {
                "line": {"color": color, "width": 4},
                "thickness": 0.85,
                "value": probability * 100
            }
        }
    ))
    fig.update_layout(
        height=260,
        margin=dict(l=20, r=20, t=20, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "Arial"}
    )
    return fig

# ============================
# Prediction
# ============================
st.markdown("<br>", unsafe_allow_html=True)
predict_clicked = st.button("🔍 Predict Credit Risk", use_container_width=True)

if predict_clicked:

    values = {
        "person_age": person_age,
        "person_income": person_income,
        "person_home_ownership": home_map[person_home_ownership],
        "person_emp_length": person_emp_length,
        "loan_intent": intent_map[loan_intent],
        "loan_grade": grade_map[loan_grade],
        "loan_amnt": loan_amnt,
        "loan_int_rate": loan_int_rate,
        "loan_percent_income": loan_percent_income,
        "cb_person_default_on_file": default_map[cb_person_default_on_file],
        "cb_person_cred_hist_length": cb_person_cred_hist_length,
    }

    # Ensure the same feature order as training
    input_df = pd.DataFrame([[values[col] for col in feature_names]],
                            columns=feature_names)

    probability = model.predict_proba(input_df)[0][1]

    st.markdown("<br>", unsafe_allow_html=True)

    if probability < 0.20:
        css_class, color = "result-approve", "#18a558"
        title, sub = "✅ APPROVE", "Risk Level: LOW"
        message = "The applicant appears financially stable with a low estimated chance of default."
    elif probability < 0.50:
        css_class, color = "result-review", "#e8a317"
        title, sub = "⚠️ MANUAL REVIEW", "Risk Level: MEDIUM"
        message = "The applicant has a moderate default risk and should be reviewed further."
    else:
        css_class, color = "result-reject", "#d64545"
        title, sub = "❌ REJECT", "Risk Level: HIGH"
        message = "The applicant has a high estimated chance of default."

    result_col, gauge_col = st.columns([1, 1], gap="large")

    with result_col:
        st.markdown(f"""
        <div class="result-card {css_class}">
            <div class="result-title">{title}</div>
            <div class="result-sub">{sub}</div>
            <p style="margin:0; color:#2d3748;">{message}</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(f"""
        <div class="metric-row">
            <div class="metric-box">
                <div class="metric-label">Default Probability</div>
                <div class="metric-value">{probability * 100:.1f}%</div>
            </div>
            <div class="metric-box">
                <div class="metric-label">Loan Amount</div>
                <div class="metric-value">₹{loan_amnt:,.0f}</div>
            </div>
            <div class="metric-box">
                <div class="metric-label">Loan Grade</div>
                <div class="metric-value">{loan_grade}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with gauge_col:
        st.plotly_chart(make_gauge(probability, color), use_container_width=True)

# ============================
# Footer
# ============================
st.markdown("""
<div class="app-footer">
    💳 AI Credit Scoring System • Powered by Random Forest & Streamlit
</div>
""", unsafe_allow_html=True)