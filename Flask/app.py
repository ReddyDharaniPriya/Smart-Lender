from flask import Flask, render_template, request
import joblib
import numpy as np
import os

app = Flask(__name__)

# Load Model
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = joblib.load(os.path.join(BASE_DIR, "model.pkl"))
scaler = joblib.load(os.path.join(BASE_DIR, "scaler.pkl"))


@app.route("/")
def home():
    return render_template("home.html")


@app.route("/predict")
def predict():
    return render_template("input.html")

@app.route("/result", methods=["POST"])
def result():

    data = [

        int(request.form["gender"]),
        int(request.form["married"]),
        int(request.form["dependents"]),
        int(request.form["education"]),
        int(request.form["self_employed"]),
        float(request.form["applicant_income"]),
        float(request.form["coapplicant_income"]),
        float(request.form["loan_amount"]),
        float(request.form["loan_term"]),
        float(request.form["credit_history"]),
        int(request.form["property_area"])

    ]

    data = scaler.transform([data])

    prediction = model.predict(data)

    if prediction[0] == 1:
        result = "Loan Approved"
    else:
        result = "Loan Rejected"

    return render_template("output.html", prediction=result)


if __name__ == "__main__":
    app.run(debug=True)