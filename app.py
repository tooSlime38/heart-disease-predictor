import os
from pathlib import Path

from flask import Flask, render_template, request

from train_heart_disease_model import predict


app = Flask(__name__)
PROJECT_DIRECTORY = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIRECTORY / "heart_disease_model.joblib"


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    form = {
        "age": "55",
        "sex": "Male",
        "blood_pressure": "140",
        "cholesterol": "220",
        "bmi": "28.5",
        "smoker": "Yes",
        "diabetes": "No",
        "physical_activity": "2",
        "family_history": "Yes",
        "stress_level": "6",
    }

    if request.method == "POST":
        form = {key: request.form.get(key, "") for key in form}
        values = {
            "age": int(form["age"]),
            "sex": form["sex"],
            "blood_pressure": int(form["blood_pressure"]),
            "cholesterol": int(form["cholesterol"]),
            "bmi": float(form["bmi"]),
            "smoker": form["smoker"],
            "diabetes": form["diabetes"],
            "physical_activity": int(form["physical_activity"]),
            "family_history": form["family_history"],
            "stress_level": int(form["stress_level"]),
        }
        result = predict(MODEL_PATH, values)

    return render_template("index.html", form=form, result=result)


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", "5000")),
        debug=False,
    )
