import pandas as pd
import pickle
from sklearn.ensemble import RandomForestClassifier


# ================= HEART MODEL =================

heart = pd.read_csv("datasets/heart.csv")

heart = pd.get_dummies(
    heart,
    columns=[
        "Sex",
        "ChestPainType",
        "RestingECG",
        "ExerciseAngina",
        "ST_Slope"
    ]
)

X_heart = heart.drop("HeartDisease", axis=1)
y_heart = heart["HeartDisease"]

heart_model = RandomForestClassifier()
heart_model.fit(X_heart, y_heart)

pickle.dump(heart_model, open("models/heart_model.pkl", "wb"))

print("Heart Model Trained ❤️")


# ================= DIABETES MODEL =================

diabetes = pd.read_csv("datasets/diabetes.csv")

X_diabetes = diabetes.drop("Outcome", axis=1)
y_diabetes = diabetes["Outcome"]

diabetes_model = RandomForestClassifier()
diabetes_model.fit(X_diabetes, y_diabetes)

pickle.dump(diabetes_model, open("models/diabetes_model.pkl", "wb"))

print("Diabetes Model Trained 🩸")


# ================= BREAST CANCER MODEL (8 FEATURES) =================

cancer = pd.read_csv("datasets/breast-cancer.csv")

cancer = cancer.drop("id", axis=1)

cancer["diagnosis"] = cancer["diagnosis"].map({
    "M": 1,
    "B": 0
})

selected_features = [
    "radius_mean",
    "texture_mean",
    "perimeter_mean",
    "area_mean",
    "smoothness_mean",
    "compactness_mean",
    "concavity_mean",
    "symmetry_mean"
]

X_cancer = cancer[selected_features]
y_cancer = cancer["diagnosis"]

cancer_model = RandomForestClassifier()
cancer_model.fit(X_cancer, y_cancer)

pickle.dump(
    cancer_model,
    open("models/breast-cancer_model.pkl", "wb")
)

print("Cancer Model Trained 🎗️")


print("All Models Ready ✅")