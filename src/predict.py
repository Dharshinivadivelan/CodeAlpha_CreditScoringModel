import joblib
import pandas as pd

# Load the trained model
model = joblib.load("models/credit_scoring_model.pkl")

# Example input (replace these values with real customer data)
sample = {
    "INCOME": 50000,
    "SAVINGS": 20000,
    "DEBT": 10000,
    "R_SAVINGS_INCOME": 0.4,
    "CREDIT_SCORE": 700,
    # Add ALL the remaining feature columns from your dataset here
}

# Convert to DataFrame
input_df = pd.DataFrame([sample])

# Predict
prediction = model.predict(input_df)[0]
probability = model.predict_proba(input_df)[0][1]

if prediction == 1:
    print("Prediction: Customer is likely to DEFAULT")
else:
    print("Prediction: Customer is NOT likely to DEFAULT")

print(f"Default Probability: {probability:.2%}")
