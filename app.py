import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(page_title="Customer Churn Predictor", layout="centered")

st.title("🔄 Customer Churn Predictor")
st.write("Enter the customer's details below to predict if they are likely to churn (leave).")

# Load model
MODEL_PATH = 'model.joblib'

@st.cache_resource
def load_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    return None

model = load_model()

if model is None:
    st.error(f"Model not found at `{MODEL_PATH}`. Please run `train_model.py` first.")
else:
    # Sidebar or main columns for input
    col1, col2 = st.columns(2)
    
    with col1:
        age = st.slider("Age", 18, 100, 35)
        tenure = st.slider("Tenure (Months)", 0, 72, 12)
        monthly_charges = st.number_input("Monthly Charges ($)", min_value=10.0, max_value=200.0, value=50.0)
        
    with col2:
        contract = st.selectbox("Contract Type", ['Month-to-month', 'One year', 'Two year'])
        tech_support = st.selectbox("Tech Support", ['Yes', 'No', 'No internet service'])
        
    if st.button("Predict Churn", type="primary"):
        # Create input dataframe
        input_data = pd.DataFrame({
            'Age': [age],
            'Tenure': [tenure],
            'MonthlyCharges': [monthly_charges],
            'Contract': [contract],
            'TechSupport': [tech_support]
        })
        
        # Predict
        prediction = model.predict(input_data)[0]
        prediction_proba = model.predict_proba(input_data)[0]
        
        st.divider()
        
        if prediction == 1:
            st.error(f"⚠️ High Risk of Churn! (Probability: {prediction_proba[1]:.1%})")
            st.write("Consider offering a promotion or contacting the customer.")
        else:
            st.success(f"✅ Low Risk of Churn. (Probability: {prediction_proba[0]:.1%} to stay)")
            st.write("Customer is likely to remain subscribed.")
