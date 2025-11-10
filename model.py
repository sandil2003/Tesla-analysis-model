import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import pickle
import os
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

df = pd.read_csv('tesla_deliveries_dataset_2015_2025.csv')
print("Dataset loaded successfully!")
print(df.head())
print("\n" + "="*80)

# Define features and target
X = df[['Year', 'Month', 'Region', 'Model', 'Source_Type',
        'Estimated_Deliveries', 'Battery_Capacity_kWh', 'Range_km', 'Charging_Stations']]
y = df['CO2_Saved_tons']

print("\nOriginal Dataset Info:")
print(X.info())
print("\n" + "="*80)

# ============================================================================
# FEATURE ENCODING FOR CATEGORICAL DATA
# ============================================================================

print("\nAPPLYING FEATURE ENCODING FOR CATEGORICAL VARIABLES")
print("="*80)

# Identify categorical columns
categorical_columns = ['Region', 'Model', 'Source_Type']
print(f"\nCategorical columns to encode: {categorical_columns}")

# Display unique values for each categorical column
for col in categorical_columns:
    print(f"\n{col} - Unique values ({X[col].nunique()}):")
    print(X[col].value_counts())

print("\n" + "="*80)



# ONE-HOT ENCODING

print("\n" + "="*80)
print("\n📊 METHOD 2: ONE-HOT ENCODING")
print("-"*80)

X_onehot_encoded = pd.get_dummies(X, columns=categorical_columns, drop_first=True, dtype=int)

print(f"\n✓ One-Hot Encoding Complete!")
print(f"Original columns: {X.shape[1]}")
print(f"After One-Hot Encoding: {X_onehot_encoded.shape[1]}")
print(f"New columns created: {X_onehot_encoded.shape[1] - X.shape[1]}")

print("\nNew column names after One-Hot Encoding:")
new_columns = [col for col in X_onehot_encoded.columns if col not in ['Year', 'Month', 'Estimated_Deliveries', 'Battery_Capacity_kWh', 'Range_km', 'Charging_Stations']]
for col in new_columns:
    print(f"  - {col}")

print("\nFirst few rows after One-Hot Encoding:")
print(X_onehot_encoded.head())

# ============================================================================
# METHOD 1: LABEL ENCODING (for tree-based models like Random Forest)
# ============================================================================
print("\n" + "="*80)
print("\n📊 METHOD 1: LABEL ENCODING (For Random Forest)")
print("-"*80)

X_label_encoded = X.copy()
label_encoders = {}

for col in categorical_columns:
    le = LabelEncoder()
    X_label_encoded[col] = le.fit_transform(X[col])
    label_encoders[col] = le
    
    print(f"\n{col} - Label Encoding Mapping:")
    for idx, class_name in enumerate(le.classes_):
        print(f"  {class_name} -> {idx}")

print(f"\n✓ Label Encoding Complete!")
print(f"Shape: {X_label_encoded.shape}")
print("\nFirst few rows after Label Encoding:")
print(X_label_encoded.head())

# ============================================================================
# RANDOM FOREST REGRESSOR MODEL
# ============================================================================
print("\n" + "="*80)
print("\n🤖 BUILDING RANDOM FOREST REGRESSOR MODEL")
print("="*80)

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X_label_encoded, y, test_size=0.2, random_state=42
)

print(f"\n📊 Dataset Split:")
print(f"   Training set: {X_train.shape[0]} samples ({X_train.shape[0]/len(X)*100:.1f}%)")
print(f"   Testing set:  {X_test.shape[0]} samples ({X_test.shape[0]/len(X)*100:.1f}%)")
print(f"   Features: {X_train.shape[1]}")

# Initialize Random Forest Regressor
print(f"\n Initializing Random Forest Regressor...")
rf_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1,
    verbose=1
)

print(f"\nModel Parameters:")
print(f"   - n_estimators: {rf_model.n_estimators}")
print(f"   - max_depth: {rf_model.max_depth}")
print(f"   - min_samples_split: {rf_model.min_samples_split}")
print(f"   - min_samples_leaf: {rf_model.min_samples_leaf}")
print(f"   - random_state: {rf_model.random_state}")

# Train the model
print(f"\n🔥 Training Random Forest Model...")
print("-"*80)
rf_model.fit(X_train, y_train)
print("✓ Training Complete!")

# Make predictions
print(f"\n📈 Making Predictions...")
y_train_pred = rf_model.predict(X_train)
y_test_pred = rf_model.predict(X_test)

# ============================================================================
# MODEL EVALUATION
# ============================================================================
print("\n" + "="*80)
print("📊 MODEL PERFORMANCE EVALUATION")
print("="*80)

# Training Set Metrics
train_r2 = r2_score(y_train, y_train_pred)
train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
train_mae = mean_absolute_error(y_train, y_train_pred)

print("\n🔵 TRAINING SET PERFORMANCE:")
print(f"   R² Score:  {train_r2:.4f}")
print(f"   RMSE:      {train_rmse:.4f} tons CO2")
print(f"   MAE:       {train_mae:.4f} tons CO2")

# Testing Set Metrics
test_r2 = r2_score(y_test, y_test_pred)
test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
test_mae = mean_absolute_error(y_test, y_test_pred)

print("\n🟢 TESTING SET PERFORMANCE:")
print(f"   R² Score:  {test_r2:.4f}")
print(f"   RMSE:      {test_rmse:.4f} tons CO2")
print(f"   MAE:       {test_mae:.4f} tons CO2")

# Calculate percentage error
mean_co2 = y_test.mean()
mape = np.mean(np.abs((y_test - y_test_pred) / y_test)) * 100

print(f"\n📉 ERROR ANALYSIS:")
print(f"   Mean CO2 (Test):       {mean_co2:.2f} tons")
print(f"   MAPE (Test):           {mape:.2f}%")
print(f"   Relative RMSE (Test):  {(test_rmse/mean_co2)*100:.2f}%")

# Overfitting check
if train_r2 - test_r2 > 0.1:
    print(f"\n⚠️  WARNING: Possible overfitting detected!")
    print(f"   Training R² - Testing R² = {train_r2 - test_r2:.4f}")
else:
    print(f"\n✓ Model generalization looks good!")
    print(f"   Training R² - Testing R² = {train_r2 - test_r2:.4f}")

# ============================================================================
# FEATURE IMPORTANCE ANALYSIS
# ============================================================================
print("\n" + "="*80)
print("🔍 FEATURE IMPORTANCE ANALYSIS")
print("="*80)

# Get feature importances
feature_importance = pd.DataFrame({
    'Feature': X_label_encoded.columns,
    'Importance': rf_model.feature_importances_
}).sort_values('Importance', ascending=False)

print("\n📊 Top 10 Most Important Features:")
print(feature_importance.head(10).to_string(index=False))

# ============================================================================
# CROSS-VALIDATION
# ============================================================================
print("\n" + "="*80)
print("🔄 CROSS-VALIDATION (5-Fold)")
print("="*80)

cv_scores = cross_val_score(
    rf_model, X_label_encoded, y, 
    cv=5, 
    scoring='r2',
    n_jobs=-1
)

print(f"\nCross-Validation R² Scores: {cv_scores}")
print(f"Mean CV R² Score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

# ============================================================================
# SAMPLE PREDICTIONS
# ============================================================================
print("\n" + "="*80)
print("🎯 SAMPLE PREDICTIONS (First 10 Test Samples)")
print("="*80)

comparison_df = pd.DataFrame({
    'Actual': y_test.values[:10],
    'Predicted': y_test_pred[:10],
    'Error': y_test.values[:10] - y_test_pred[:10],
    'Error %': ((y_test.values[:10] - y_test_pred[:10]) / y_test.values[:10] * 100)
})

print(comparison_df.to_string(index=False))

# ============================================================================
# MODEL SUMMARY
# ============================================================================
print("\n" + "="*80)
print("✅ MODEL TRAINING SUMMARY")
print("="*80)

print(f"""
Model: Random Forest Regressor
Target Variable: CO2_Saved_tons

📊 Performance Metrics:
   - Test R² Score: {test_r2:.4f} 
   - Test RMSE: {test_rmse:.2f} tons CO2
   - Test MAE: {test_mae:.2f} tons CO2
   - MAPE: {mape:.2f}%

🔥 Model Status: {'✓ Ready for deployment!' if test_r2 > 0.8 else '⚠️ Consider hyperparameter tuning'}

💡 Top 3 Important Features:
   1. {feature_importance.iloc[0]['Feature']}: {feature_importance.iloc[0]['Importance']:.4f}
   2. {feature_importance.iloc[1]['Feature']}: {feature_importance.iloc[1]['Importance']:.4f}
   3. {feature_importance.iloc[2]['Feature']}: {feature_importance.iloc[2]['Importance']:.4f}
""")

print("="*80)
print("🎉 ANALYSIS COMPLETE!")
print("="*80)

# ============================================================================
# SAVE MODEL AND ENCODERS USING PICKLE
# ============================================================================
print("\n" + "="*80)
print("💾 SAVING MODEL AND ENCODERS")
print("="*80)

# Create a models directory if it doesn't exist
models_dir = 'models'
if not os.path.exists(models_dir):
    os.makedirs(models_dir)
    print(f"\n✓ Created '{models_dir}' directory")

# Prepare model artifacts to save
model_artifacts = {
    'model': rf_model,
    'label_encoders': label_encoders,
    'feature_columns': list(X_label_encoded.columns),
    'model_params': rf_model.get_params(),
    'performance_metrics': {
        'test_r2': test_r2,
        'test_rmse': test_rmse,
        'test_mae': test_mae,
        'test_mape': mape,
        'train_r2': train_r2,
        'cv_mean_r2': cv_scores.mean(),
        'cv_std_r2': cv_scores.std()
    },
    'feature_importance': feature_importance.to_dict(),
    'training_date': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
}

# Save the complete model package
model_filename = os.path.join(models_dir, 'tesla_co2_rf_model.pkl')
with open(model_filename, 'wb') as f:
    pickle.dump(model_artifacts, f)

print(f"\n✓ Model saved successfully!")
print(f"   Location: {os.path.abspath(model_filename)}")
print(f"   File size: {os.path.getsize(model_filename) / 1024:.2f} KB")

# Also save just the model separately (lighter file)
model_only_filename = os.path.join(models_dir, 'tesla_co2_model_only.pkl')
with open(model_only_filename, 'wb') as f:
    pickle.dump(rf_model, f)

print(f"\n✓ Model-only file saved!")
print(f"   Location: {os.path.abspath(model_only_filename)}")
print(f"   File size: {os.path.getsize(model_only_filename) / 1024:.2f} KB")

# Save label encoders separately
encoders_filename = os.path.join(models_dir, 'label_encoders.pkl')
with open(encoders_filename, 'wb') as f:
    pickle.dump(label_encoders, f)

print(f"\n✓ Label encoders saved!")
print(f"   Location: {os.path.abspath(encoders_filename)}")

print("\n" + "="*80)
print("📦 SAVED ARTIFACTS:")
print("="*80)

# ============================================================================
# DEMONSTRATE MODEL LOADING
# ============================================================================
print("="*80)
print("🔄 TESTING MODEL LOADING")
print("="*80)

# Load the saved model
with open(model_filename, 'rb') as f:
    loaded_artifacts = pickle.load(f)

loaded_model = loaded_artifacts['model']
loaded_encoders = loaded_artifacts['label_encoders']

print(f"\n✓ Model loaded successfully!")
print(f"   Model type: {type(loaded_model).__name__}")
print(f"   Number of estimators: {loaded_model.n_estimators}")
print(f"   Training date: {loaded_artifacts['training_date']}")
print(f"   Test R² Score: {loaded_artifacts['performance_metrics']['test_r2']:.4f}")

# Make a test prediction with loaded model
test_sample = X_test.iloc[0:1]
original_prediction = rf_model.predict(test_sample)[0]
loaded_prediction = loaded_model.predict(test_sample)[0]

print(f"\n🧪 VERIFICATION TEST:")
print(f"   Original model prediction: {original_prediction:.2f} tons CO2")
print(f"   Loaded model prediction:   {loaded_prediction:.2f} tons CO2")
print(f"   Match: {'✓ YES' if abs(original_prediction - loaded_prediction) < 0.01 else '✗ NO'}")

print("\n" + "="*80)
print("✅ MODEL SUCCESSFULLY SAVED AND VERIFIED!")
print("="*80)
