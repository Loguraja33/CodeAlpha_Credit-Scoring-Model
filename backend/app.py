from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd
import numpy as np

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})  # 🔴 Allow all origins

# Load trained model
model = joblib.load("model.pkl")
model_features = model.feature_names_in_  # Features used during training

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    # Create DataFrame from input
    input_df = pd.DataFrame([{
        "installment_as_income_perc": data.get("installment_as_income_perc", 0),
        "other_debtors": data.get("other_debtors", "none"),
        "credit_history": data.get("credit_history", "critical"),
        "credit_amount": data.get("credit_amount", 0)
    }])

    # Encode categorical features like during training
    input_df = pd.get_dummies(input_df)
    
    # Align columns with model
    for col in model_features:
        if col not in input_df.columns:
            input_df[col] = 0
    input_df = input_df[model_features]

    # Predict
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    return jsonify({
        "creditworthy": int(prediction),  # 0=good, 1=bad
        "probability": round(float(probability), 2)
    })

if __name__ == "__main__":
    app.run(debug=True)
