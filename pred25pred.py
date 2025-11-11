import pickle
import pandas as pd
import numpy as np

# ==============================================================
# LOAD MODEL PACKAGE
# ==============================================================

with open('sleep_quality_model_final.pkl', 'rb') as f:
    pkg = pickle.load(f)

model = pkg['model']
scaler = pkg['scaler']
encoder = pkg['label_encoders']['ordinal_encoder']
cat_cols = pkg['label_encoders']['categorical_cols']
feature_columns = pkg['feature_columns']

# ==============================================================
# PREDICTION FUNCTION (Handles Unseen Categories Safely)
# ==============================================================

def predict_sleep_quality(new_data_df):
    df = new_data_df.copy()

    # Fill missing Sleep Disorder with 'None'
    if 'Sleep Disorder' in df.columns:
        df['Sleep Disorder'] = df['Sleep Disorder'].fillna('None')

    # Fill numerical missing values using median fallback
    for col in ['motion_level', 'mean_light', 'Systolic_BP', 'Diastolic_BP']:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())

    # Encode categorical columns (unseen values → -1 automatically)
    df[[f"{col}_encoded" for col in cat_cols]] = encoder.transform(df[cat_cols])

    # ==========================================================
    # RECREATE ENGINEERED FEATURES EXACTLY LIKE TRAINING CODE
    # ==========================================================

    df['Sleep_Optimal'] = ((df['Sleep Duration'] >= 7) & (df['Sleep Duration'] <= 8)).astype(int)
    df['Sleep_Squared'] = df['Sleep Duration'] ** 2
    df['Sleep_Deviation'] = np.abs(df['Sleep Duration'] - 7.5)

    df['Stress_Squared'] = df['Stress Level'] ** 2
    df['Stress_Inverted'] = 10 - df['Stress Level']

    df['Sleep_x_Stress'] = df['Sleep Duration'] * df['Stress Level']
    df['Sleep_Stress_Balance'] = df['Sleep Duration'] * df['Stress_Inverted']

    disorder_severity = {'None': 0, 'Insomnia': -2.5, 'Sleep Apnea': -2.0}
    df['Disorder_Severity'] = df['Sleep Disorder'].map(disorder_severity).fillna(0)
    df['Has_Disorder'] = (df['Sleep Disorder'] != 'None').astype(int)

    df['Heart_Rate_Optimal'] = ((df['Heart Rate'] >= 60) & (df['Heart Rate'] <= 80)).astype(int)
    df['BP_Normal'] = ((df['Systolic_BP'] < 120) & (df['Diastolic_BP'] < 80)).astype(int)

    bmi_weights = {'Normal': 1.0, 'Overweight': 0.7, 'Obese': 0.4}
    df['BMI_Weight'] = df['BMI Category'].map(bmi_weights).fillna(0.7)

    df['Activity_Score'] = np.log1p(df['Daily Steps'])

    df['Environment_Quality'] = (
        (1 - df['motion_level']) * 0.5 +
        (1 - df['mean_light'] / 100) * 0.5
    )

    df['Overall_Health_Score'] = (
        df['Heart_Rate_Optimal'] * 0.3 +
        df['BP_Normal'] * 0.3 +
        df['BMI_Weight'] * 0.2 +
        df['Environment_Quality'] * 0.2
    )

    df['Sleep_Quality_Predictor'] = (
        df['Sleep_Optimal'] * 3 +
        df['Stress_Inverted'] * 0.5 +
        df['Disorder_Severity'] +
        df['Overall_Health_Score'] * 2
    )

    # ==========================================================
    # EXTRACT MODEL FEATURES & SCALE
    # ==========================================================

    # Fill any missing features with 0 (failsafe)
    for col in feature_columns:
        if col not in df:
            df[col] = 0

    X_new_scaled = scaler.transform(df[feature_columns])

    return model.predict(X_new_scaled)

# ==============================================================
# EXAMPLE TEST INPUT (TRY PREDICTING)
# ==============================================================

if __name__ == "__main__":
    sample = pd.DataFrame([{
        'Gender': 'Female',
        'Age': 35,
        'Occupation': 'Doctor',
        'Sleep Duration': 6.5,
        'Stress Level': 5,
        'BMI Category': 'Overweight',   # TEST with unseen like "Fit"
        'Heart Rate': 72,
        'Daily Steps': 4500,
        'Sleep Disorder': 'Insomnia',   # TEST with unseen like "Narcolepsy"
        'motion_level': 0.3,
        'mean_light': 40,
        'Systolic_BP': 125,
        'Diastolic_BP': 85
    }])

    pred = predict_sleep_quality(sample)
    print("\nPredicted Sleep Quality Score:", pred[0])
