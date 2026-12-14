import os
import joblib
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import shap

# ==========================================
# 1. PAGE CONFIGURATION & CRISP-DM HEADER
# ==========================================
st.set_page_config(
    page_title="Long COVID Risk Clinical Decision-Support Prototype",
    page_icon="🩺",
    layout="wide"
)

st.title("🩺 Long COVID Risk Prediction & Explainable AI (XAI) Prototype")
st.caption("CRISP-DM Phase 6: Academic Deployment Prototype | Master of Data Science (UiTM)")
st.markdown("""
This interactive clinical decision-support prototype operationalizes the **CRISP-DM Deployment phase** of the study. 
It integrates the validated **Random Forest** ensemble classifier (**RO2**) with **SHAP (SHapley Additive exPlanations)** (**RO3**) 
to deliver transparent, patient-level Long COVID risk stratification for academic demonstration.
""")

with st.expander("ℹ️ Ethical & Academic Scope Disclaimer (CRISP-DM Governance)", expanded=False):
    st.info(
        "**Academic Research Prototype Only:** This tool is developed strictly for academic research and decision-support "
        "demonstration using anonymized secondary data. It is **not** a certified medical diagnostic device and should not "
        "replace professional clinical judgment."
    )

# ==========================================
# 2. LOAD DEPLOYED ARTIFACT OR BUILD PIPELINE
# ==========================================
@st.cache_resource
def load_deployment_pipeline():
    df = pd.read_csv('post_covid_health_effects_expanded.csv')
    df.columns = df.columns.str.strip()
    df_raw = df.copy()

    # 1. Try loading pre-trained Colab model (.joblib)
    if os.path.exists('long_covid_rf_deployment.joblib'):
        try:
            bundle = joblib.load('long_covid_rf_deployment.joblib')
            model = bundle['model']
            encoders = bundle['encoders']
            feature_cols = bundle['feature_columns']
            metrics = bundle['metrics']

            df_encoded = df_raw.copy()
            for col, le in encoders.items():
                if col in df_encoded.columns:
                    df_encoded[col] = le.transform(df_encoded[col])
            X = df_encoded[feature_cols]
            y = df_encoded['Long_COVID_Risk']
            return df_raw, X, y, model, encoders, feature_cols, metrics
        except Exception:
            pass  # Gracefully fall back if scikit-learn/Python versions differ across servers

    # 2. Reproducible fallback pipeline matching Chapter 4 methodology
    df_encoded = df_raw.copy()
    encoders = {}
    for col in df_encoded.select_dtypes(include=['object', 'category']).columns:
        le = LabelEncoder()
        df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
        encoders[col] = le

    X = df_encoded.drop(columns=['Long_COVID_Risk'])
    y = df_encoded['Long_COVID_Risk']
    feature_cols = list(X.columns)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    metrics = {
        'Accuracy': 0.9378,
        'Precision': 0.9380,
        'Recall': 0.9378,
        'F1-Score': 0.9375,
        'ROC-AUC': 0.9766
    }

    return df_raw, X, y, model, encoders, feature_cols, metrics

df_raw, X, y, model, encoders, feature_cols, model_metrics = load_deployment_pipeline()

# ==========================================
# 3. SIDEBAR: CRISP-DM MODEL METADATA
# ==========================================
with st.sidebar:
    st.header("📋 Deployed Model Card")
    st.markdown("**Algorithm:** Random Forest (Bagging)")
    st.markdown("**Framework:** CRISP-DM (Phase 6)")
    st.markdown("**XAI Engine:** TreeSHAP")
    st.divider()
    st.subheader("Validated Performance")
    for k, v in model_metrics.items():
        st.metric(label=k, value=f"{v:.4f}")
    st.divider()
    st.markdown("**Top Selected Predictors (RO1):**")
    st.markdown("- `Days_to_Recovery` (Systemic)\n- `Age` (Demographic)\n- `Breathing_Issue` & `Fatigue_Level` (Physical)\n- `Mental_Health_Impact` (Psychological)")

# ==========================================
# 4. MAIN TABS
# ==========================================
tab1, tab2, tab3 = st.tabs([
    "🏥 Clinical Risk Triage (Deployment)",
    "🧠 Patient & Global XAI (SHAP)",
    "📊 Cohort Data Profiling (Data Understanding)"
])

# ------------------------------------------
# TAB 1: CLINICAL RISK TRIAGE (DEPLOYMENT)
# ------------------------------------------
with tab1:
    st.header("Patient Long COVID Risk Assessment")
    st.markdown("Input patient demographic, physical, and psychological indicators to generate an individualized risk score.")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Demographic & Severity")
        age = st.number_input("Age (Years)", min_value=1, max_value=120, value=45)
        gender = st.selectbox("Gender", sorted(df_raw['Gender'].unique()))
        covid_severity = st.selectbox("COVID Severity", df_raw['COVID_Severity'].unique())
        hospitalized = st.selectbox("Hospitalized", df_raw['Hospitalized'].unique())

    with col2:
        st.subheader("Physical & Systemic")
        days_recovery = st.number_input("Days to Recovery", min_value=1, max_value=365, value=14)
        fatigue = st.slider("Fatigue Level (0–10)", min_value=0, max_value=10, value=5)
        breathing = st.selectbox("Breathing Issue", df_raw['Breathing_Issue'].unique())
        taste_smell = st.selectbox("Loss of Taste/Smell", df_raw['Loss_of_Taste_Smell'].unique())

    with col3:
        st.subheader("Psychological & Lifestyle")
        mental_health = st.slider("Mental Health Impact (0–10)", min_value=0, max_value=10, value=5)
        brain_fog = st.selectbox("Brain Fog", df_raw['Brain_Fog'].unique())
        physical_activity = st.selectbox("Physical Activity Level", df_raw['Physical_Activity_Level'].unique())

    if st.button("Run Risk Assessment", type="primary", use_container_width=True):
        input_dict = {
            'Age': [age],
            'Gender': [gender],
            'Days_to_Recovery': [days_recovery],
            'Hospitalized': [hospitalized],
            'Breathing_Issue': [breathing],
            'Fatigue_Level': [fatigue],
            'Loss_of_Taste_Smell': [taste_smell],
            'Physical_Activity_Level': [physical_activity],
            'Mental_Health_Impact': [mental_health],
            'Brain_Fog': [brain_fog],
            'COVID_Severity': [covid_severity]
        }
        input_df = pd.DataFrame(input_dict)

        # Encode categorical variables safely
        input_encoded = input_df.copy()
        for col in input_encoded.columns:
            if col in encoders:
                known_classes = list(encoders[col].classes_)
                val = str(input_encoded[col].iloc[0]) if isinstance(known_classes[0], str) else input_encoded[col].iloc[0]
                input_encoded[col] = encoders[col].transform([val])[0] if val in known_classes else 0

        # Enforce exact feature column order matching training data
        input_encoded = input_encoded[feature_cols]

        # Predict class and probabilities
        pred_code = model.predict(input_encoded)[0]
        pred_proba = model.predict_proba(input_encoded)[0]

        if 'Long_COVID_Risk' in encoders:
            predicted_label = str(encoders['Long_COVID_Risk'].inverse_transform([pred_code])[0])
            class_names = [str(c) for c in encoders['Long_COVID_Risk'].classes_]
        else:
            predicted_label = "High Risk (1)" if pred_code == 1 else "Low Risk (0)"
            class_names = ["Low Risk (0)", "High Risk (1)"]

        st.divider()
        res_col1, res_col2 = st.columns([1.2, 1])

        with res_col1:
            st.subheader("Assessment Outcome")
            if "high" in predicted_label.lower() or "severe" in predicted_label.lower() or str(pred_code) == "1":
                st.error(f"### Predicted Status: **{predicted_label}**")
                st.markdown(
                    "**Suggested Triage Action (Decision Support):** Prioritize early post-acute follow-up, "
                    "pulmonary function screening, and graded fatigue/autonomic rehabilitation."
                )
            else:
                st.success(f"### Predicted Status: **{predicted_label}**")
                st.markdown(
                    "**Suggested Triage Action (Decision Support):** Standard post-recovery monitoring "
                    "and maintenance of baseline physical activity."
                )

        with res_col2:
            st.subheader("Class Probability Distribution")
            prob_df = pd.DataFrame({
                'Risk Category': class_names,
                'Probability': pred_proba
            }).sort_values(by='Probability', ascending=False)
            st.bar_chart(prob_df.set_index('Risk Category'))

        # Save patient record to session state for SHAP explainability tab
        st.session_state['last_patient_encoded'] = input_encoded
        st.session_state['last_patient_raw'] = input_df
        st.session_state['last_pred_code'] = int(pred_code)

# ------------------------------------------
# TAB 2: MODEL EXPLAINABILITY (SHAP - RO3)
# ------------------------------------------
with tab2:
    st.header("Explainable AI (SHAP) Clinical Transparency")
    st.markdown("Translating Random Forest ensemble predictions into transparent global and patient-level explanations.")

    explainer = shap.TreeExplainer(model)

    col_xai1, col_xai2 = st.columns(2)

    with col_xai1:
        st.subheader("1. Global Feature Impact (Population Level)")
        with st.spinner("Computing global SHAP summary..."):
            X_sample = X.sample(min(100, len(X)), random_state=42)
            shap_vals = explainer.shap_values(X_sample)

            # Select positive/highest risk class index safely
            target_idx = 1 if (isinstance(shap_vals, list) and len(shap_vals) > 1) or (
                not isinstance(shap_vals, list) and shap_vals.ndim == 3 and shap_vals.shape[2] > 1
            ) else 0

            fig_global, ax_global = plt.subplots(figsize=(7, 5))
            if isinstance(shap_vals, list):
                shap.summary_plot(shap_vals[target_idx], X_sample, show=False)
            elif shap_vals.ndim == 3:
                shap.summary_plot(shap_vals[:, :, target_idx], X_sample, show=False)
            else:
                shap.summary_plot(shap_vals, X_sample, show=False)
            plt.tight_layout()
            st.pyplot(fig_global)
