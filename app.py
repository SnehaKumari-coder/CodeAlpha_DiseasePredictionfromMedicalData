from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# ================= LOAD MODELS =================

heart_model = pickle.load(open("models/heart_model.pkl", "rb"))
diabetes_model = pickle.load(open("models/diabetes_model.pkl", "rb"))
cancer_model = pickle.load(open("models/breast-cancer_model.pkl", "rb"))


# ================= HOME =================

@app.route("/")
def home():
    return render_template("index.html")


# ================= HEART =================

@app.route("/heart", methods=["GET", "POST"])
def heart():

    result = ""

    if request.method == "POST":

        data = {
            "Age": float(request.form["Age"]),
            "RestingBP": float(request.form["RestingBP"]),
            "Cholesterol": float(request.form["Cholesterol"]),
            "FastingBS": float(request.form["FastingBS"]),
            "MaxHR": float(request.form["MaxHR"]),
            "Oldpeak": float(request.form["Oldpeak"]),
            "Sex": request.form["Sex"],
            "ChestPainType": request.form["ChestPain"],
            "RestingECG": request.form["RestingECG"],
            "ExerciseAngina": request.form["ExerciseAr"],
            "ST_Slope": request.form["ST_Slope"]
        }

        df = pd.DataFrame([data])

        df = pd.get_dummies(
            df,
            columns=[
                "Sex",
                "ChestPainType",
                "RestingECG",
                "ExerciseAngina",
                "ST_Slope"
            ]
        )

        expected_columns = heart_model.feature_names_in_

        for col in expected_columns:
            if col not in df.columns:
                df[col] = 0

        df = df[expected_columns]

        prediction = heart_model.predict(df)[0]

        if prediction == 1:
            result = "Heart Disease Detected ❤️"
        else:
            result = "No Heart Disease ✅"

    return render_template("heart.html", result=result)


# ================= DIABETES =================

@app.route("/diabetes", methods=["GET", "POST"])
def diabetes():

    result = ""

    if request.method == "POST":

        values = [float(x) for x in request.form.values()]

        prediction = diabetes_model.predict([values])[0]

        if prediction == 1:
            result = "Diabetes Detected 🩸"
        else:
            result = "No Diabetes ✅"

    return render_template("diabetes.html", result=result)


# ================= CANCER (8 FEATURES) =================

@app.route("/cancer", methods=["GET", "POST"])
def cancer():

    result = ""

    if request.method == "POST":

        data = {
            "radius_mean": float(request.form["radius_mean"]),
            "texture_mean": float(request.form["texture_mean"]),
            "perimeter_mean": float(request.form["perimeter_mean"]),
            "area_mean": float(request.form["area_mean"]),
            "smoothness_mean": float(request.form["smoothness_mean"]),
            "compactness_mean": float(request.form["compactness_mean"]),
            "concavity_mean": float(request.form["concavity_mean"]),
            "symmetry_mean": float(request.form["symmetry_mean"])
        }

        df = pd.DataFrame([data])

        prediction = cancer_model.predict(df)[0]

        if prediction == 1:
            result = "Cancer Detected 🎗️"
        else:
            result = "No Cancer Detected ✅"

    return render_template("breast-cancer.html", result=result)


# ================= RUN =================

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)