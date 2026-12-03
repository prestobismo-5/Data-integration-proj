"""Step 5 - Streamlit app.  Run:  streamlit run src/app.py"""
import json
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
    try:
        with open("data/metrics.json", encoding="utf-8") as metrics_file:
            metrics = json.load(metrics_file)
    except (OSError, json.JSONDecodeError):
        metrics = None
    return bundle, metrics


bundle, metrics = load()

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
    # This score predicts the mixed training label, not a future clinical outcome.
    p = float(bundle["model"].predict_proba(X)[0, 1])
    st.subheader(f"Estimated chance of a positive training label: {p:.0%}")
    st.info(
        "This educational estimate is based on datasets with different label "
        "definitions. It is not a calibrated personal medical risk or a prediction "
        "of future disease. Do not use it to make health decisions."
    )

    if metrics:
        overall = metrics.get("overall", {})
        with st.expander("How the model performed on held-out data"):
            if overall:
                st.write(
                    f"Pooled validation: {overall.get('n', '?')} records; "
                    f"AUC {overall.get('auc', float('nan')):.3f}; "
                    f"Brier score {overall.get('brier', float('nan')):.3f}."
                )
            source_metrics = [
                item for item in metrics.get("groups", [])
                if item.get("attribute") == "source_dataset"
            ]
            if source_metrics:
                st.caption(
                    "Performance differs by source, and each source defines its "
                    "label differently. These results do not validate an individual prediction."
                )
                source_table = pd.DataFrame(source_metrics).rename(columns={
                    "group": "Dataset", "n": "Records", "auc": "AUC",
                    "actual_rate": "Observed positive-label rate",
                    "mean_predicted": "Mean model score",
                })
                st.dataframe(source_table.drop(columns="attribute"), hide_index=True)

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

    MIN_SHARED_MEASUREMENTS = 4
    distances = []
    for patient in patients.to_dict("records"):
        deltas = []
        matched = []
        for name, (low, high) in numeric_ranges.items():
            if pd.notna(patient[name]):
                deltas.append((float(row[name]) - float(patient[name])) / (high - low))
                matched.append(name)
        # Avoid ranking records whose apparent closeness is based on only age or
        # a small subset of the entered measurements.
        if len(deltas) >= MIN_SHARED_MEASUREMENTS:
            mean_squared_distance = sum(delta * delta for delta in deltas) / len(deltas)
            distances.append((mean_squared_distance, len(deltas), matched, patient))

    distances.sort(key=lambda item: (item[0], -item[1]))
    st.markdown("**Closest numeric profiles in the integrated data**")
    st.caption(
        f"Each result compares at least {MIN_SHARED_MEASUREMENTS} shared measurements. "
        "These are records from different studies with different outcome definitions, "
        "not clinical analogs or recommendations."
    )
    if not distances:
        st.info("No records had enough shared measurements for a meaningful comparison.")
    else:
        result_rows = []
        for distance, compared_count, matched, patient in distances[:5]:
            result_rows.append({
                "Dataset": patient["source_dataset"],
                "Measurements compared": ", ".join(matched),
                "Shared count": compared_count,
                "Normalized distance (lower is closer)": round(distance ** 0.5, 3),
                "Study label": "Positive" if int(patient["risk_label"]) else "Negative",
            })
        st.dataframe(pd.DataFrame(result_rows), hide_index=True, use_container_width=True)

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
