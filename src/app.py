"""Step 5 - Streamlit app.  Run:  streamlit run src/app.py"""
import sqlite3

import joblib
import pandas as pd
import streamlit as st

from common import DB_PATH

st.set_page_config(page_title="Predictive Health Radar")
st.title("Predictive Health Radar")
st.caption("Educational early-warning demo for metabolic/cardiovascular risk. Not medical advice.")


@st.cache_resource
def load():
    # Load these large resources once instead of reloading on every app update.
    bundle = joblib.load("data/model.joblib")
    return bundle


bundle = load()

# Collect measurements from the user.
c1, c2 = st.columns(2)
age = c1.number_input("Age", 18, 100, 50)
sex = c2.selectbox("Sex", ["F", "M"])
bmi = c1.number_input("BMI", 12.0, 60.0, 27.0)
sbp = c2.number_input("Systolic BP (mmHg)", 80, 220, 125)
dbp = c1.number_input("Diastolic BP (mmHg)", 40, 140, 80)
glu = c2.number_input("Fasting glucose (mg/dL)", 50, 400, 95)
chol = c1.number_input("Total cholesterol (mg/dL)", 80, 400, 190)
smoker = c2.selectbox("Ever smoked 100+ cigarettes?", ["No", "Yes"])

if st.button("Assess risk"):
    if dbp>=sbp:
        st.error("Diastolic BP should be lower than systolic BP. Please check your inputs.")
        st.stop()
    # Make the input row match the model's training columns.
    row = {"age": age, "sex": sex, "bmi": bmi, "systolic_bp": sbp, "diastolic_bp": dbp,
           "glucose_mgdl": glu, "cholesterol_mgdl": chol, "smoker": int(smoker == "Yes")}
    X = pd.DataFrame([{**row, "sex_m": float(sex == "M")}])[bundle["features"]]
    # Predict a probability, then display a simple risk category.
    p = float(bundle["model"].predict_proba(X)[0, 1])
    tier, advice = (("Low", "Keep up healthy habits and routine checkups.") if p < 0.2 else
                    ("Moderate", "Consider scheduling a checkup to discuss these numbers.") if p < 0.5 else
                    ("High", "Consider talking to a clinician soon. Seek urgent care for chest pain or severe symptoms."))
    st.subheader(f"{tier} risk (model score: {p:.0%})")
    st.write(advice)

    # Find profiles by numeric distance across measurements present in both rows.
    # Normalize by plausible clinical ranges so larger raw units do not dominate.
    numeric_ranges = {
        "age": (18, 100), "bmi": (12, 60), "systolic_bp": (80, 220),
        "diastolic_bp": (40, 140), "glucose_mgdl": (50, 400),
        "cholesterol_mgdl": (80, 400),
    }
    with sqlite3.connect(DB_PATH) as con:
        patients = pd.read_sql(
            "SELECT record_id, source_dataset, risk_label, age, bmi, systolic_bp, "
            "diastolic_bp, glucose_mgdl, cholesterol_mgdl "
            "FROM patient_record WHERE risk_label IS NOT NULL", con
        )

    distances = []
    for patient in patients.to_dict("records"):
        deltas = []
        for name, (low, high) in numeric_ranges.items():
            if pd.notna(patient[name]):
                deltas.append((float(row[name]) - float(patient[name])) / (high - low))
        if deltas:
            mean_squared_distance = sum(delta * delta for delta in deltas) / len(deltas)
            distances.append((mean_squared_distance, len(deltas), patient))

    distances.sort(key=lambda item: (item[0], -item[1]))
    st.markdown("**Numerically nearest profiles in the integrated data**")
    for distance, compared_count, patient in distances[:5]:
        values = [f"{name} {float(patient[name]):.1f}" for name in numeric_ranges
                  if pd.notna(patient[name])]
        st.write(
            f"- {', '.join(values)} _(source: {patient['source_dataset']}; "
            f"at-risk label: {int(patient['risk_label'])}; "
            f"{compared_count} measurements compared; normalized distance: {distance ** 0.5:.3f})_"
        )

    # Show recent US WHO indicators as population context.
    try:
        with sqlite3.connect(DB_PATH) as con:
            who = pd.read_sql("SELECT indicator_code, year, value FROM country_indicator "
                              "WHERE country='USA' AND (dim1 IS NULL OR dim1='SEX_BTSX') "
                              "ORDER BY year DESC", con).drop_duplicates("indicator_code")
        st.markdown("**US population context (WHO GHO)**")
        LABELS = { 
                "NCD_BMI_30A": "Obesity prevalence",
                "NCD_GLUC_04": "Raised blood glucose",
                "NCD_HYP_PREVALENCE_A": "Hypertension prevalence"
                }
        who["indicator"] = who["indicator_code"].map(LABELS)
        who["value"] = who["value"].round(2)
        st.dataframe(who[["indicator", "year", "value"]], hide_index=True)
    except Exception:
        pass
