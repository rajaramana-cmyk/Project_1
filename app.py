from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import numpy as np

app = Flask(__name__)
CORS(app)
# Load trained diabetes model
model = pickle.load(open("diabetes_model.pkl", "rb"))

# Home route (check server running)
@app.route("/")
def home():
    return "Diabetes Prediction API Running"

# Prediction route
@app.route("/predict", methods=["POST"])
def predict():
    data = request.json["features"]   # user input list
    
    # prediction + probability
    prediction = model.predict([data])
    prob = model.predict_proba([data])[0][1]   # probability of diabetes
    
    # risk levels
    if prob < 0.35:
        result = "Low Risk of Diabetes 🟢"
    elif prob < 0.65:
        result = "Mild Risk of Diabetes 🟡 (Maintain diet & exercise)"
    else:
        result = "High Risk of Diabetes 🔴 (Consult doctor soon)"

    return jsonify({
        "prediction": result,
        "probability": float(prob)
    })

# Run server
if __name__ == "__main__":
    app.run(debug=True)
