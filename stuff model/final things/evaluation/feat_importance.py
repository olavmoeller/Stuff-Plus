# stuff_feature_importance.py

import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from tkinter import filedialog, Tk
import os

# Set seaborn theme
sns.set_theme(style='whitegrid')

# ==== Model Selection ====
root = Tk()
root.withdraw()

print("🔧 Select model files for feature importance analysis...")
model_files = filedialog.askopenfilenames(
    title="Select model files (.pkl)",
    filetypes=[("Pickle files", "*.pkl"), ("All files", "*.*")]
)

if not model_files:
    print("❌ No models selected. Exiting.")
    exit(1)

# Load all selected models
print(f"🔧 Loading {len(model_files)} models...")
models = {}
for model_file in model_files:
    try:
        model_name = os.path.basename(model_file).replace('.pkl', '')
        models[model_name] = joblib.load(model_file)
        print(f"✅ Loaded: {model_name}")
    except Exception as e:
        print(f"❌ Error loading {model_file}: {e}")

if not models:
    print("❌ No models loaded successfully. Exiting.")
    exit(1)

root.destroy()

def get_model_features(model):
    """Extract feature names from a model"""
    try:
        # Try to get feature names from the pipeline
        if hasattr(model, 'named_steps') and 'lgbm' in model.named_steps:
            lgbm_model = model.named_steps['lgbm']
            if hasattr(lgbm_model, 'feature_name_'):
                return lgbm_model.feature_name_
            elif hasattr(lgbm_model, 'feature_importances_'):
                # If no feature names, create generic ones
                num_features = len(lgbm_model.feature_importances_)
                return [f'Feature_{i}' for i in range(num_features)]
        # Try direct LightGBM model
        elif hasattr(model, 'feature_name_'):
            return model.feature_name_
        elif hasattr(model, 'feature_importances_'):
            num_features = len(model.feature_importances_)
            return [f'Feature_{i}' for i in range(num_features)]
    except:
        pass
    
    # Fallback: try to infer from common feature sets
    try:
        # Test with differential features first
        test_features = [
            'RelSpeed', 'SpinRate', 'SpinAxis', 'Extension', 'a_horz', 'a_vert', 
            'RelHeight', 'RelSide', 'SpeedDiff', 'HBreakDiff', 'VBreakDiff'
        ]
        # This will fail if model doesn't have these features, but we can catch the error
        model.predict(pd.DataFrame(columns=test_features).iloc[:1])
        return test_features
    except:
        try:
            # Test with original features
            test_features = [
                'RelSpeed', 'SpinRate', 'SpinAxis', 'Extension', 'a_horz', 'a_vert', 
                'RelHeight', 'RelSide'
            ]
            model.predict(pd.DataFrame(columns=test_features).iloc[:1])
            return test_features
        except:
            # Last resort: generic feature names
            if hasattr(model, 'named_steps') and 'lgbm' in model.named_steps:
                num_features = len(model.named_steps['lgbm'].feature_importances_)
            else:
                num_features = len(model.feature_importances_)
            return [f'Feature_{i}' for i in range(num_features)]

def plot_feature_importance(model, feature_names, title, color='skyblue'):
    # Extract the LightGBM model from the pipeline
    if hasattr(model, 'named_steps') and 'lgbm' in model.named_steps:
        lgbm_model = model.named_steps['lgbm']
    else:
        lgbm_model = model

    # Extract feature importances
    feature_importances = lgbm_model.feature_importances_

    # Create DataFrame for plotting
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': feature_importances
    })

    # Sort by importance
    importance_df = importance_df.sort_values(by='Importance', ascending=True)

    # Plot
    plt.figure(figsize=(12, 8))
    plt.barh(importance_df['Feature'], importance_df['Importance'], color=color)
    plt.xlabel('Importance')
    plt.ylabel('Feature')
    plt.title(title)
    plt.tight_layout()
    plt.show()

def plot_combined_feature_importance(models_dict, all_features):
    """Plot all models' feature importance in a single comparison chart"""
    
    # Create DataFrame with all models
    all_importances = []
    for model_name, model in models_dict.items():
        if hasattr(model, 'named_steps') and 'lgbm' in model.named_steps:
            lgbm_model = model.named_steps['lgbm']
        else:
            lgbm_model = model
            
        importances = lgbm_model.feature_importances_
        features = get_model_features(model)
        
        for i, feature in enumerate(features):
            all_importances.append({
                'Model': model_name,
                'Feature': feature,
                'Importance': importances[i]
            })
    
    importance_df = pd.DataFrame(all_importances)
    
    # Create grouped bar plot
    plt.figure(figsize=(16, 10))
    
    # Pivot data for plotting
    pivot_df = importance_df.pivot(index='Feature', columns='Model', values='Importance')
    
    # Plot
    colors = plt.cm.Set3(np.linspace(0, 1, len(models_dict)))
    ax = pivot_df.plot(kind='barh', figsize=(16, 10), color=colors)
    plt.xlabel('Feature Importance')
    plt.ylabel('Feature')
    plt.title('Feature Importance Comparison - All Models')
    plt.legend(title='Model', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.show()

# Get features for each model
print("\n🔍 Detecting features for each model...")
model_features = {}
for model_name, model in models.items():
    features = get_model_features(model)
    model_features[model_name] = features
    print(f"  {model_name}: {len(features)} features")

# Plot individual feature importance charts
print("\n📈 Generating individual feature importance plots...")
colors = plt.cm.Set3(np.linspace(0, 1, len(models)))  # Generate colors

for i, (model_name, model) in enumerate(models.items()):
    features = model_features[model_name]
    plot_feature_importance(model, features, f'Feature Importances - {model_name}', colors[i])

# Plot combined comparison
print("\n📊 Generating combined feature importance comparison...")
plot_combined_feature_importance(models, model_features)

print("✅ All plots generated!")
