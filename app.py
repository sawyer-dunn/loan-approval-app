import streamlit as st
import pandas as pd
import pickle

# Load the saved model
with open("loan_approval_model.pkl", "rb") as file:
    model = pickle.load(file)

st.title("Loan Approval Predictor")
st.write("Enter the applicant's information to predict whether the loan will be approved.")

# User inputs
fico = st.slider("FICO score", 300, 850, 650)
income = st.number_input("Monthly gross income ($)", min_value=500, value=5000, step=100)
housing = st.number_input("Monthly housing payment ($)", min_value=0, value=1700, step=50)
requested = st.number_input("Requested loan amount ($)", min_value=5000, value=45000, step=1000)
employment = st.selectbox("Employment status", ["full_time", "part_time", "unemployed"])
bankrupt = st.selectbox("Ever bankrupt or foreclosed?", ["No", "Yes"])
lender = st.selectbox("Lender", ["A", "B", "C"])

if st.button("Predict"):
    # Put the inputs in the same format the model was trained on
    # (Lender A, full_time are the baseline categories)
    data = pd.DataFrame([{
        "Requested_Loan_Amount": requested,
        "FICO_score": fico,
        "Monthly_Gross_Income": income,
        "Monthly_Housing_Payment": housing,
        "Ever_Bankrupt_or_Foreclose": 1 if bankrupt == "Yes" else 0,
        "Housing_to_Income_Ratio": housing / income,
        "Employment_Status_part_time": 1 if employment == "part_time" else 0,
        "Employment_Status_unemployed": 1 if employment == "unemployed" else 0,
        "Lender_B": 1 if lender == "B" else 0,
        "Lender_C": 1 if lender == "C" else 0,
    }])
    data = data[model.feature_names_in_]

    prediction = model.predict(data)[0]
    probability = model.predict_proba(data)[0][1]

    if prediction == 1:
        st.success(f"Approved (probability {probability:.1%})")
    else:
        st.error(f"Denied (probability {probability:.1%})")
