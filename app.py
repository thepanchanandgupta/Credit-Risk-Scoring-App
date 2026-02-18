import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ---------- Load saved artifacts ----------
model = joblib.load("credit_risk_model.pkl")
scaler = joblib.load("scaler.pkl")
model_cols = joblib.load("model_columns.pkl")

st.set_page_config(page_title="Credit Risk Scoring App")

st.title("FinTech Credit Risk Scoring")
st.write("Predict probability of loan default using ML model")

# ---------- Sidebar Links ----------

st.sidebar.header("🔗 Connect")

st.sidebar.markdown(
    """
**Author:** Panchanand Gupta  

- 💼 [LinkedIn](https://www.linkedin.com/in/thepanchanandgupta)
- 💻 [GitHub Repo](https://github.com/thepanchanandgupta/Credit-Risk-Scoring-App)
"""
)


# ---------- Inputs ----------

loan_amnt = st.number_input("Loan Amount", 1000, 5_000_000, 15000)

term_str = st.selectbox("Term (months)", ["36", "60"])
term = int(term_str)

int_rate = st.number_input(
    "Interest Rate (%)",
    min_value=0.0,
    max_value=50.0,
    value=14.0,
    step=0.1
)

# ---------- Auto EMI Calculation ----------

months = term
monthly_rate = int_rate / 100 / 12

if monthly_rate > 0:
    installment = (
        loan_amnt * monthly_rate * (1 + monthly_rate) ** months
        / ((1 + monthly_rate) ** months - 1)
    )
else:
    installment = loan_amnt / months

st.number_input(
    "Calculated Monthly Installment",
    value=float(round(installment, 2)),
    disabled=True
)

st.caption("Installment auto-calculated using EMI formula")

emp_length = st.slider("Employment Length (years)", 0, 20, 5)
annual_inc = st.number_input("Annual Income", 10000, 10000000, 80000)

dti = st.number_input("Debt-to-Income Ratio", 0.0, 200.0, 18.0)

delinq_2yrs = st.slider("Delinquencies (2yrs)", 0, 10, 0)
inq_last_6mths = st.slider("Credit Inquiries (6m)", 0, 10, 1)

open_acc = st.slider("Open Accounts", 1, 50, 8)
pub_rec = st.slider("Public Records", 0, 5, 0)

revol_bal = st.number_input("Revolving Balance", 0, 500000, 12000)
revol_util = st.number_input("Revolving Utilization (%)", 0.0, 150.0, 45.0)

total_acc = st.slider("Total Accounts", 1, 100, 20)

grade = st.selectbox("Grade", list("ABCDEFG"))
home_ownership = st.selectbox(
    "Home Ownership",
    ["RENT","OWN","MORTGAGE","OTHER"]
)

purpose = st.selectbox(
    "Loan Purpose",
    ["debt_consolidation","credit_card","home_improvement",
     "major_purchase","small_business","car",
     "medical","moving","other"]
)

verification_status = st.selectbox(
    "Verification Status",
    ["Verified","Not Verified","Self Verified"]
)

# ---------- Feature Engineering (must match training) ----------

inst_to_income = installment / (annual_inc + 1)
loan_to_income = loan_amnt / (annual_inc + 1)
revol_to_income = revol_bal / (annual_inc + 1)

# ---------- Build Input Row ----------

input_dict = {
    "loan_amnt": loan_amnt,
    "term": term,
    "int_rate": int_rate,
    "installment": installment,
    "emp_length": emp_length,
    "annual_inc": annual_inc,
    "dti": dti,
    "delinq_2yrs": delinq_2yrs,
    "inq_last_6mths": inq_last_6mths,
    "open_acc": open_acc,
    "pub_rec": pub_rec,
    "revol_bal": revol_bal,
    "revol_util": revol_util,
    "total_acc": total_acc,
    "inst_to_income": inst_to_income,
    "loan_to_income": loan_to_income,
    "revol_to_income": revol_to_income,
    "grade": grade,
    "home_ownership": home_ownership,
    "purpose": purpose,
    "verification_status": verification_status
}

input_df = pd.DataFrame([input_dict])

# ---------- Encode + Align Columns ----------

input_df = pd.get_dummies(input_df)
input_df = input_df.reindex(columns=model_cols, fill_value=0)
input_df = input_df.astype(float)

# ---------- DEBUG ----------------------
st.write("Model input row after encoding:")
st.dataframe(input_df)


# ---------- Scale ----------
input_scaled = scaler.transform(input_df)

# ---------- Predict ----------

if st.button("Predict Risk"):
    prob = model.predict_proba(input_scaled)[0][1]

    st.subheader(f"Default Probability: {prob:.2%}")

    if prob < 0.4:
        st.success("Low Risk")
    elif prob < 0.7:
        st.warning("Moderate Risk")
    else:
        st.error("High Risk")
