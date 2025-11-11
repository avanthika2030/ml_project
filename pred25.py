import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings
from sklearn.preprocessing import OrdinalEncoder

warnings.filterwarnings('ignore')

print("="*80)
print("SLEEP QUALITY PREDICTION MODEL - FINAL TRAINING (Gradient Boosting Only)")
print("="*80)

# ============================================================================
# LOAD DATA
# ============================================================================

df = pd.read_csv('sleep_quality_cleaned_v3_with_missing.csv')
print(f"\nDataset loaded: {df.shape}")

# ============================================================================
# PREPROCESSING
# ============================================================================

print("\nPreprocessing data...")
df_processed = df.copy()

# Handle missing values
df_processed['Sleep Disorder'] = df_processed['Sleep Disorder'].fillna('None')
for col in ['motion_level', 'mean_light', 'Systolic_BP', 'Diastolic_BP']:
    if df_processed[col].isnull().any():
        df_processed[col].fillna(df_processed[col].median(), inplace=True)

# Encode categorical variables

categorical_cols = ['Gender', 'Occupation', 'BMI Category', 'Sleep Disorder']
encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
df_processed[[f"{col}_encoded" for col in categorical_cols]] = encoder.fit_transform(df_processed[categorical_cols])

# Store encoder for prediction use
label_encoders = {"ordinal_encoder": encoder, "categorical_cols": categorical_cols}


# ============================================================================
# FEATURE ENGINEERING
# ============================================================================

print("Creating engineered features...")

df_processed['Sleep_Optimal'] = ((df_processed['Sleep Duration'] >= 7) & 
                                   (df_processed['Sleep Duration'] <= 8)).astype(int)
df_processed['Sleep_Squared'] = df_processed['Sleep Duration'] ** 2
df_processed['Sleep_Deviation'] = np.abs(df_processed['Sleep Duration'] - 7.5)

df_processed['Stress_Squared'] = df_processed['Stress Level'] ** 2
df_processed['Stress_Inverted'] = 10 - df_processed['Stress Level']

df_processed['Sleep_x_Stress'] = df_processed['Sleep Duration'] * df_processed['Stress Level']
df_processed['Sleep_Stress_Balance'] = df_processed['Sleep Duration'] * df_processed['Stress_Inverted']

disorder_severity = {'None': 0, 'Insomnia': -2.5, 'Sleep Apnea': -2.0}
df_processed['Disorder_Severity'] = df_processed['Sleep Disorder'].map(disorder_severity)
df_processed['Has_Disorder'] = (df_processed['Sleep Disorder'] != 'None').astype(int)

df_processed['Heart_Rate_Optimal'] = ((df_processed['Heart Rate'] >= 60) & 
                                        (df_processed['Heart Rate'] <= 80)).astype(int)
df_processed['BP_Normal'] = ((df_processed['Systolic_BP'] < 120) & 
                              (df_processed['Diastolic_BP'] < 80)).astype(int)

bmi_weights = {'Normal': 1.0, 'Overweight': 0.7, 'Obese': 0.4}
df_processed['BMI_Weight'] = df_processed['BMI Category'].map(bmi_weights)

df_processed['Activity_Score'] = np.log1p(df_processed['Daily Steps'])

df_processed['Environment_Quality'] = (
    (1 - df_processed['motion_level']) * 0.5 +
    (1 - df_processed['mean_light'] / 100) * 0.5
)

df_processed['Overall_Health_Score'] = (
    df_processed['Heart_Rate_Optimal'] * 0.3 +
    df_processed['BP_Normal'] * 0.3 +
    df_processed['BMI_Weight'] * 0.2 +
    df_processed['Environment_Quality'] * 0.2
)

df_processed['Sleep_Quality_Predictor'] = (
    df_processed['Sleep_Optimal'] * 3 +
    df_processed['Stress_Inverted'] * 0.5 +
    df_processed['Disorder_Severity'] +
    df_processed['Overall_Health_Score'] * 2
)

# ============================================================================
# FEATURE SELECTION
# ============================================================================

feature_columns = [
    'Gender_encoded', 'Age', 'Occupation_encoded', 'Sleep Duration',
    'Stress Level', 'BMI Category_encoded', 'Heart Rate', 'Daily Steps',
    'Sleep Disorder_encoded', 'motion_level', 'mean_light',
    'Systolic_BP', 'Diastolic_BP',
    'Sleep_Optimal', 'Sleep_Squared', 'Sleep_Deviation',
    'Stress_Squared', 'Stress_Inverted',
    'Sleep_x_Stress', 'Sleep_Stress_Balance',
    'Disorder_Severity', 'Has_Disorder',
    'Heart_Rate_Optimal', 'BP_Normal', 'BMI_Weight',
    'Activity_Score', 'Environment_Quality',
    'Overall_Health_Score', 'Sleep_Quality_Predictor'
]

X = df_processed[feature_columns]
y = df_processed['Quality of Sleep']

# ============================================================================
# TRAIN-TEST SPLIT
# ============================================================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ============================================================================
# SCALING
# ============================================================================

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ============================================================================
# MODEL TRAINING - Gradient Boosting Only
# ============================================================================

print("\nTraining Gradient Boosting Model...")

model = GradientBoostingRegressor(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=6,
    min_samples_split=4,
    min_samples_leaf=2,
    subsample=0.8,
    random_state=42
)

model.fit(X_train_scaled, y_train)

# ============================================================================
# EVALUATION
# ============================================================================

y_pred = model.predict(X_test_scaled)

train_r2 = r2_score(y_train, model.predict(X_train_scaled))
test_r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)

print("\nModel Performance (Gradient Boosting Only)")
print("-"*80)
print(f"Train R² Score: {train_r2:.4f}")
print(f"Test R² Score:  {test_r2:.4f}")
print(f"Test RMSE:      {rmse:.4f}")
print(f"Test MAE:       {mae:.4f}")

# ============================================================================
# SAVE MODEL
# ============================================================================

import pickle

model_package = {
    'model': model,
    'scaler': scaler,
    'label_encoders': label_encoders,  # now contains ordinal encoder
    'feature_columns': feature_columns,
    'model_name': "Gradient Boosting Regressor"
}


with open('sleep_quality_model_final.pkl', 'wb') as f:
    pickle.dump(model_package, f)

print("\nMODEL SAVED: sleep_quality_model_final.pkl")
print("="*80)
