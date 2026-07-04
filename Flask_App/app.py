from flask import Flask, render_template, request
import pickle
import numpy as np
import logging

app = Flask(__name__)
logging.basicConfig(level=logging.INFO)

# Load model and scaler (trained on 11 features)
model = pickle.load(open("../model/model.pkl", "rb"))
scaler = pickle.load(open("../model/scaler.pkl", "rb"))

# Ethnicity mapping (must match training)
ETHNICITY_MAP = {'A': 0, 'B': 1, 'C': 2, 'D': 3, 'E': 4}

# Human‑readable labels for summary
EDU_LABELS = {0: "None", 1: "High School", 2: "Some College", 3: "Bachelor's", 4: "Higher Education"}
SUPPORT_LABELS = {0: "None", 1: "Moderate", 2: "High", 3: "Very High"}
TUTORING_LABELS = {0: "No", 1: "Yes"}

@app.route("/")
def home():
    return render_template("index.html", error=None)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # ----- 1. GET ALL INPUTS -----
        current_percentage = float(request.form["current_percentage"])
        study_hours = float(request.form["study_hours"])
        classes_missed = int(request.form["classes_missed"])
        age = int(request.form["age"])
        parental_edu = int(request.form["parental_edu"])
        parental_support = int(request.form["parental_support"])
        ethnicity = request.form["ethnicity"]          # 'A'..'E'
        private_tutoring = int(request.form["private_tutoring"])
        extracurricular_list = request.form.getlist("extracurricular")  # list of strings

        # ----- 2. VALIDATION -----
        if not (0 <= current_percentage <= 100):
            return render_template("index.html", error="Current Percentage must be between 0 and 100.")
        if study_hours < 0 or study_hours > 168:
            return render_template("index.html", error="Study hours must be between 0 and 168.")
        if classes_missed < 0:
            return render_template("index.html", error="Classes missed cannot be negative.")
        if not (10 <= age <= 25):
            return render_template("index.html", error="Age must be between 10 and 25.")
        if ethnicity not in ETHNICITY_MAP:
            return render_template("index.html", error="Invalid ethnicity group.")

        # ----- 3. ENCODE EXTRACURRICULAR -----
        sports = 1 if "Sports" in extracurricular_list else 0
        music = 1 if "Music" in extracurricular_list else 0
        volunteering = 1 if "Volunteering" in extracurricular_list else 0

        # ----- 4. ENCODE ETHNICITY -----
        ethnicity_encoded = ETHNICITY_MAP[ethnicity]

        # ----- 5. BUILD FEATURE VECTOR (11 features, same order as training) -----
        # Order: Current_Percentage, Study_Hours_Per_Week, Classes_Missed, Age,
        #         Parental_Education, Parental_Support, Ethnicity_Encoded,
        #         Private_Tutoring, Extracurricular_Sports, Extracurricular_Music,
        #         Extracurricular_Volunteering
        features = np.array([[
            current_percentage,
            study_hours,
            classes_missed,
            age,
            parental_edu,
            parental_support,
            ethnicity_encoded,
            private_tutoring,
            sports,
            music,
            volunteering
        ]])

        # ----- 6. SCALE & PREDICT -----
        features_scaled = scaler.transform(features)
        prediction = model.predict(features_scaled)
        score = round(float(prediction[0]), 2)
        score = max(0, min(20, score))   # clamp to [0,20]

        # ----- 7. PERFORMANCE LABEL -----
        if score >= 16:
            performance = "Excellent 🎉"
        elif score >= 12:
            performance = "Good 😊"
        elif score >= 8:
            performance = "Average 🙂"
        else:
            performance = "Needs Improvement 😔"

        # ----- 8. BUILD EXTRACURRICULAR SUMMARY STRING -----
        extra_parts = []
        if sports: extra_parts.append("Sports")
        if music: extra_parts.append("Music")
        if volunteering: extra_parts.append("Volunteering")
        extra_summary = ", ".join(extra_parts) if extra_parts else "None"

        # ----- 9. RENDER RESULT WITH ALL SUMMARY VARIABLES -----
        return render_template(
            "result.html",
            prediction=score,
            performance=performance,
            model_used="Random Forest (retrained on 11 features)",  # update if needed
            current_percentage=current_percentage,
            study_hours=study_hours,
            classes_missed=classes_missed,
            age=age,
            parental_edu_label=EDU_LABELS.get(parental_edu, "Unknown"),
            parental_support_label=SUPPORT_LABELS.get(parental_support, "Unknown"),
            ethnicity=ethnicity,
            private_tutoring_label=TUTORING_LABELS.get(private_tutoring, "No"),
            extracurricular_summary=extra_summary
        )

    except Exception as e:
        logging.error(f"Prediction error: {e}")
        return render_template("index.html", error="Something went wrong. Please check your inputs.")

if __name__ == "__main__":
   app.run(debug=True, host="127.0.0.1", port=5000)