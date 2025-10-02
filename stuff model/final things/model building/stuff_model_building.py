import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import numpy as np
import json

# Load dataset
df = pd.read_csv('data prep/training data/training_data_with_pitch_diffs.csv')

print("⚙️ Preparing features and target for stuff model...")

feature_cols = [
    'RelSpeed', 
    'SpinRate',
    'SpinAxis',
    'Extension',
    'a_horz', 
    'a_vert', 
    'RelHeight',
    'RelSide',
    'SpeedDiff',
    'HBreakDiff', 
    'VBreakDiff'
]

# Drop missing values
df = df.dropna(subset=feature_cols + ['xRV', 'BatterSide'])

print(f"📊 Dataset shape after dropping missing values: {df.shape}")
print(f"🎯 Target variable: xRV (outcome-weighted approach)")
print(f"🔧 Features: {feature_cols}")

# ==== Build Unified Models (All Data) ====

# Unified model with differential features
print(f"\n{'='*60}")
print(f"🔹 Building unified stuff model with differentials (all handedness)")
print(f"   Target: xRV (outcome-weighted)")
print(f"   Features: {len(feature_cols)} features (including differentials)")
print(f"{'='*60}")

X_unified_diffs = df[feature_cols]
y_unified_diffs = df['xRV']

X_train_unified_diffs, X_test_unified_diffs, y_train_unified_diffs, y_test_unified_diffs = train_test_split(
    X_unified_diffs, y_unified_diffs, test_size=0.2, random_state=42
)

pipeline_unified_diffs = Pipeline([
    ('scaler', RobustScaler()),
    ('lgbm', lgb.LGBMRegressor(
        n_estimators=1000,
        learning_rate=0.01,
        num_leaves=31,
        max_depth=-1,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=0.2,
        force_row_wise=True,
        random_state=42,
        verbose=1
    ))
])

print("⚙️ Training the unified model with differentials...")
pipeline_unified_diffs.fit(X_train_unified_diffs, y_train_unified_diffs)

# Test prediction on unified model with differentials
y_pred_train_unified_diffs = pipeline_unified_diffs.predict(X_train_unified_diffs)
y_pred_test_unified_diffs = pipeline_unified_diffs.predict(X_test_unified_diffs)

mse_unified_diffs = mean_squared_error(y_test_unified_diffs, y_pred_test_unified_diffs)
r2_unified_diffs = r2_score(y_test_unified_diffs, y_pred_test_unified_diffs)

print(f"Unified Model (Diffs) - Test MSE: {mse_unified_diffs:.4f}")
print(f"Unified Model (Diffs) - Test R²: {r2_unified_diffs:.4f}")
print(f"Unified Model (Diffs) - Training data shape: {X_train_unified_diffs.shape}")
print(f"Unified Model (Diffs) - Test data shape: {X_test_unified_diffs.shape}")
print(f"Unified Model (Diffs) - Sample predictions: {y_pred_test_unified_diffs[:5]}")

# Save unified model with differentials
model_filename_unified_diffs = 'stuff model/final things/stuff models/stuff_model_unified_diffs_weighted.pkl'
joblib.dump(pipeline_unified_diffs, model_filename_unified_diffs)
print(f"✅ Unified model with differentials saved as {model_filename_unified_diffs}")

# Unified model without differential features
print(f"\n{'='*60}")
print(f"🔹 Building unified stuff model without differentials (all handedness)")
print(f"   Target: xRV (outcome-weighted)")
print(f"   Features: 8 features (original feature set)")
print(f"{'='*60}")

# Original features (8 features)
original_feature_cols = [
    'RelSpeed', 
    'SpinRate',
    'SpinAxis',
    'Extension',
    'a_horz', 
    'a_vert', 
    'RelHeight',
    'RelSide',
]

X_unified_original = df[original_feature_cols]
y_unified_original = df['xRV']

X_train_unified_original, X_test_unified_original, y_train_unified_original, y_test_unified_original = train_test_split(
    X_unified_original, y_unified_original, test_size=0.2, random_state=42
)

pipeline_unified_original = Pipeline([
    ('scaler', RobustScaler()),
    ('lgbm', lgb.LGBMRegressor(
        n_estimators=1000,
        learning_rate=0.01,
        num_leaves=31,
        max_depth=-1,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=0.2,
        force_row_wise=True,
        random_state=42,
        verbose=1
    ))
])

print("⚙️ Training the unified model without differentials...")
pipeline_unified_original.fit(X_train_unified_original, y_train_unified_original)

# Test prediction on unified model without differentials
y_pred_train_unified_original = pipeline_unified_original.predict(X_train_unified_original)
y_pred_test_unified_original = pipeline_unified_original.predict(X_test_unified_original)

mse_unified_original = mean_squared_error(y_test_unified_original, y_pred_test_unified_original)
r2_unified_original = r2_score(y_test_unified_original, y_pred_test_unified_original)

print(f"Unified Model (Original) - Test MSE: {mse_unified_original:.4f}")
print(f"Unified Model (Original) - Test R²: {r2_unified_original:.4f}")
print(f"Unified Model (Original) - Training data shape: {X_train_unified_original.shape}")
print(f"Unified Model (Original) - Test data shape: {X_test_unified_original.shape}")
print(f"Unified Model (Original) - Sample predictions: {y_pred_test_unified_original[:5]}")

# Save unified model without differentials
model_filename_unified_original = 'stuff model/final things/stuff models/stuff_model_unified_outcome_weighted.pkl'
joblib.dump(pipeline_unified_original, model_filename_unified_original)
print(f"✅ Unified model without differentials saved as {model_filename_unified_original}")

# Compare performance
print(f"\n{'='*60}")
print(f"📊 MODEL COMPARISON")
print(f"{'='*60}")
print(f"Unified Model (Diffs) - R²: {r2_unified_diffs:.4f}, MSE: {mse_unified_diffs:.4f}")
print(f"Unified Model (Original) - R²: {r2_unified_original:.4f}, MSE: {mse_unified_original:.4f}")
if r2_unified_diffs > r2_unified_original:
    improvement = ((r2_unified_diffs - r2_unified_original) / r2_unified_original) * 100
    print(f"✅ Differential features improved R² by {improvement:.2f}%")
else:
    degradation = ((r2_unified_original - r2_unified_diffs) / r2_unified_original) * 100
    print(f"⚠️ Differential features decreased R² by {degradation:.2f}%")

# ==== Build Handedness-Specific Models ====
for side in ['Right', 'Left']:
    print(f"\n{'='*60}")
    print(f"🔹 Building stuff model vs {side}-Handed Batters")
    print(f"   Target: xRV (outcome-weighted)")
    print(f"{'='*60}")

    side_df = df[df['BatterSide'] == side]

    X = side_df[feature_cols]
    y = side_df['xRV']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    pipeline = Pipeline([
        ('scaler', RobustScaler()),
        ('lgbm', lgb.LGBMRegressor(
            n_estimators=1000,
            learning_rate=0.01,
            num_leaves=31,
            max_depth=-1,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=0.2,
            force_row_wise=True,
            random_state=42,
            verbose=1
        ))
    ])

    print("⚙️ Training the model...")
    pipeline.fit(X_train, y_train)

    # Test prediction on training data to verify it works
    y_pred_train = pipeline.predict(X_train)
    y_pred_test = pipeline.predict(X_test)
    
    mse = mean_squared_error(y_test, y_pred_test)
    r2 = r2_score(y_test, y_pred_test)

    print(f"Test MSE: {mse:.4f}")
    print(f"Test R²: {r2:.4f}")
    
    # Verify feature names and order
    print(f"Training features: {list(X_train.columns)}")
    print(f"Training data shape: {X_train.shape}")
    print(f"Test data shape: {X_test.shape}")
    print(f"Sample predictions: {y_pred_test[:5]}")

    # Create descriptive filename
    model_filename = f'stuff model/final things/stuff models/stuff_model_vs_{side.lower()}hh_diffs_weighted.pkl'
    joblib.dump(pipeline, model_filename)
    print(f"✅ Model saved as {model_filename}")

# Save mean and std of xRV for stuff+ scaling
xrv_mean = float(df['xRV'].mean())
xrv_std = float(df['xRV'].std())
stats = {'mean': xrv_mean, 'std': xrv_std}
with open('stuff model/final things/stuff models/stuff_model_xrv_stats.json', 'w') as f:
    json.dump(stats, f)

print(f"\n🎉 All models built successfully!")
print(f"📊 Models created:")
print(f"  - Unified model (with diffs): {model_filename_unified_diffs}")
print(f"  - Unified model (without diffs): {model_filename_unified_original}")
print(f"  - RHH model: stuff_model_vs_righthh_diffs_weighted.pkl")
print(f"  - LHH model: stuff_model_vs_lefthh_diffs_weighted.pkl")
