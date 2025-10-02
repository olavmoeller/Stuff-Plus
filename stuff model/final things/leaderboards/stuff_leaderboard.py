import pandas as pd
import numpy as np
import joblib
from tkinter import filedialog, Tk, messagebox, simpledialog
import os
import json

# ==== Folder Title ====
folder_title = 'Olav sheet'

# Create the nested subfolder path: leaderboards/output/folder_title
current_dir = os.path.dirname(os.path.abspath(__file__))
output_dir = os.path.join(current_dir, 'output')
subfolder_path = os.path.join(output_dir, folder_title)

# Create the nested subfolder if it doesn't exist
if not os.path.exists(subfolder_path):
    os.makedirs(subfolder_path)
    print(f"✅ Created folder: output/{folder_title}")

print(f"📁 Files will be saved in: {subfolder_path}")

# ==== Model Selection ====
root = Tk()
root.withdraw()
print("\n🔧 Select model files...")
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

# ==== Sort Model Selection ====
print("\n🔧 Select model to sort by...")
sort_model = filedialog.askopenfilename(
    title="Select model to sort by",
    filetypes=[("Pickle files", "*.pkl"), ("All files", "*.*")]
)

if not sort_model:
    print("❌ No sort model selected. Exiting.")
    exit(1)

sort_model_name = os.path.basename(sort_model).replace('.pkl', '')
if sort_model_name not in models:
    print(f"❌ Sort model {sort_model_name} not found in loaded models. Exiting.")
    exit(1)

print(f"✅ Will sort by: {sort_model_name}")

# ==== Data File Selection ====
print("\n🔧 Select data file...")
file_path = filedialog.askopenfilename(title="Select CSV file")

if not file_path:
    print("❌ No data file selected. Exiting.")
    exit(1)

root.destroy()

# ==== Load CSV ====
df = pd.read_csv(file_path)

# ==== Step 1: Calculate a_horz and a_vert ====
def transform_accelerations(vx, vy, vz, ax, ay, az):
    v_mag = np.sqrt(vx**2 + vy**2 + vz**2)
    tang_x = vx / v_mag
    tang_y = vy / v_mag
    tang_z = vz / v_mag

    temp_x = 0
    temp_y = 0
    temp_z = 1

    horz_x = temp_y * tang_z - temp_z * tang_y
    horz_y = temp_z * tang_x - temp_x * tang_z
    horz_z = temp_x * tang_y - temp_y * tang_x

    horz_mag = np.sqrt(horz_x**2 + horz_y**2 + horz_z**2)
    horz_x /= horz_mag
    horz_y /= horz_mag
    horz_z /= horz_mag

    vert_x = tang_y * horz_z - tang_z * horz_y
    vert_y = tang_z * horz_x - tang_x * horz_z
    vert_z = tang_x * horz_y - tang_y * horz_x

    a_tang = ax * tang_x + ay * tang_y + az * tang_z
    a_horz = ax * horz_x + ay * horz_y + az * horz_z
    a_vert = ax * vert_x + ay * vert_y + az * vert_z

    return a_horz, a_vert

print("⚙️ Calculating transformed accelerations...")
a_horz, a_vert = transform_accelerations(
    df['vx0'].values,
    df['vy0'].values,
    df['vz0'].values,
    df['ax0'].values,
    df['ay0'].values,
    df['az0'].values
)

df['a_horz'] = a_horz
df['a_vert'] = a_vert

# ==== Step 2: Calculate pitch differentials ====
print("⚙️ Calculating pitch differentials...")


# Step 2: Pitcher primary fastball identification using AutoPitchType
fastball_types = ['Four-Seam', 'Sinker', 'Cutter']
fastballs = df[df['AutoPitchType'].isin(fastball_types)]

# Identify each pitcher's most common fastball type
fastball_counts = (
    fastballs.groupby(['PitcherId', 'AutoPitchType'])
    .size()
    .reset_index(name='Count')
    .sort_values(['PitcherId', 'Count'], ascending=[True, False])
    .drop_duplicates(subset='PitcherId', keep='first')
)

# Calculate average speed and accelerations for each pitcher's primary fastball
fb_averages = (
    fastballs.merge(fastball_counts[['PitcherId', 'AutoPitchType']], on=['PitcherId', 'AutoPitchType'])
    .groupby('PitcherId')
    .agg({
        'RelSpeed': 'mean',
        'a_horz': 'mean',
        'a_vert': 'mean'
    })
    .rename(columns={
        'RelSpeed': 'AvgFastballSpeed',
        'a_horz': 'AvgFastballHAcc',
        'a_vert': 'AvgFastballVAcc'
    })
    .reset_index()
)

# Merge averages into the main dataframe
df = df.merge(fb_averages, on='PitcherId', how='left')

# Step 3: Fallback to single fastest pitch if no fastball
idxmax_rel_speed = df.groupby('PitcherId')['RelSpeed'].idxmax().dropna()

# Get the fastest pitch speed and accelerations
fastest_pitch = df.loc[idxmax_rel_speed][['PitcherId', 'RelSpeed', 'a_horz', 'a_vert']].rename(
    columns={
        'RelSpeed': 'FastestPitchSpeed',
        'a_horz': 'FastestHAcc',
        'a_vert': 'FastestVAcc'
    }
)

# Merge into the main dataframe
df = df.merge(fastest_pitch, on='PitcherId', how='left')

# Fill missing fastball averages with fastest pitch properties
df['AvgFastballSpeed'] = df['AvgFastballSpeed'].fillna(df['FastestPitchSpeed'])
df['AvgFastballHAcc'] = df['AvgFastballHAcc'].fillna(df['FastestHAcc'])
df['AvgFastballVAcc'] = df['AvgFastballVAcc'].fillna(df['FastestVAcc'])

# Step 4: Calculate pitch differentials
df['SpeedDiff'] = df['RelSpeed'] - df['AvgFastballSpeed']
df['HBreakDiff'] = df['a_horz'] - df['AvgFastballHAcc']
df['VBreakDiff'] = df['a_vert'] - df['AvgFastballVAcc']

print("✅ Feature preparation complete - ready for prediction")

# ==== Step 3: Define feature sets ====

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

# Differential features (11 features)
differential_feature_cols = [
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

# ==== Step 4: Predict using all models ====
print("⚙️ Predicting with all models...")

predictions = {}

for model_name, model in models.items():
    print(f"  - Predicting with {model_name}...")
    
    # Try differential features first, fall back to original if needed
    try:
        pred = model.predict(df[differential_feature_cols])
        predictions[model_name] = pred
        print(f"    Used differential features (11 features)")
    except:
        try:
            pred = model.predict(df[original_feature_cols])
            predictions[model_name] = pred
            print(f"    Used original features (8 features)")
        except Exception as e:
            print(f"    ❌ Error predicting with {model_name}: {e}")
            continue

# ==== League Data File Selection for Plus Scaling ====
print("\n🔧 Select league data file for plus metric scaling...")
league_file_path = filedialog.askopenfilename(title="Select League CSV file for Plus Scaling")
if not league_file_path:
    print("❌ No league data file selected. Exiting.")
    exit(1)

# ==== Load League CSV and Predict for Scaling ====
league_df = pd.read_csv(league_file_path)

# ==== Preprocess League Data (same as main data) ====
print("⚙️ Preprocessing league data...")

# Calculate a_horz and a_vert for league data
league_a_horz, league_a_vert = transform_accelerations(
    league_df['vx0'].values,
    league_df['vy0'].values,
    league_df['vz0'].values,
    league_df['ax0'].values,
    league_df['ay0'].values,
    league_df['az0'].values
)

league_df['a_horz'] = league_a_horz
league_df['a_vert'] = league_a_vert

# Calculate pitch differentials for league data (same logic as main data)
fastball_types = ['Four-Seam', 'Sinker', 'Cutter']
league_fastballs = league_df[league_df['AutoPitchType'].isin(fastball_types)]

# Identify each pitcher's most common fastball type
league_fastball_counts = (
    league_fastballs.groupby(['PitcherId', 'AutoPitchType'])
    .size()
    .reset_index(name='Count')
    .sort_values(['PitcherId', 'Count'], ascending=[True, False])
    .drop_duplicates(subset='PitcherId', keep='first')
)

# Calculate average speed and accelerations for each pitcher's primary fastball
league_fb_averages = (
    league_fastballs.merge(league_fastball_counts[['PitcherId', 'AutoPitchType']], on=['PitcherId', 'AutoPitchType'])
    .groupby('PitcherId')
    .agg({
        'RelSpeed': 'mean',
        'a_horz': 'mean',
        'a_vert': 'mean'
    })
    .rename(columns={
        'RelSpeed': 'AvgFastballSpeed',
        'a_horz': 'AvgFastballHAcc',
        'a_vert': 'AvgFastballVAcc'
    })
    .reset_index()
)

# Merge averages into the league dataframe
league_df = league_df.merge(league_fb_averages, on='PitcherId', how='left')

# Fallback to single fastest pitch if no fastball
league_idxmax_rel_speed = league_df.groupby('PitcherId')['RelSpeed'].idxmax().dropna()
league_fastest_pitch = league_df.loc[league_idxmax_rel_speed][['PitcherId', 'RelSpeed', 'a_horz', 'a_vert']].rename(
    columns={
        'RelSpeed': 'FastestPitchSpeed',
        'a_horz': 'FastestHAcc',
        'a_vert': 'FastestVAcc'
    }
)

# Merge into the league dataframe
league_df = league_df.merge(league_fastest_pitch, on='PitcherId', how='left')

# Fill missing fastball averages with fastest pitch properties
league_df['AvgFastballSpeed'] = league_df['AvgFastballSpeed'].fillna(league_df['FastestPitchSpeed'])
league_df['AvgFastballHAcc'] = league_df['AvgFastballHAcc'].fillna(league_df['FastestHAcc'])
league_df['AvgFastballVAcc'] = league_df['AvgFastballVAcc'].fillna(league_df['FastestVAcc'])

# Calculate pitch differentials
league_df['SpeedDiff'] = league_df['RelSpeed'] - league_df['AvgFastballSpeed']
league_df['HBreakDiff'] = league_df['a_horz'] - league_df['AvgFastballHAcc']
league_df['VBreakDiff'] = league_df['a_vert'] - league_df['AvgFastballVAcc']

print("✅ League data preprocessing complete")

# Use the differential features that the stuff model expects
feature_cols = [
    'RelSpeed', 'SpinRate', 'SpinAxis', 'Extension', 'a_horz', 'a_vert',
    'RelHeight', 'RelSide', 'SpeedDiff', 'HBreakDiff', 'VBreakDiff'
]

# Predict on league data using the sort model
sort_model_instance = models[sort_model_name]
league_preds = sort_model_instance.predict(league_df[feature_cols])

league_mean = league_preds.mean()
league_std = league_preds.std()
print(f"League-wide predicted xRV mean: {league_mean:.4f}, std: {league_std:.4f}")

# ==== Step 5: Normalize all predictions using league-wide mean and std ====
print("⚙️ Normalizing predictions using league-wide mean and std...")
normalized_predictions = {}
for model_name, pred in predictions.items():
    normalized_pred = 100 - (pred - league_mean) / league_std * 10
    normalized_predictions[model_name] = normalized_pred
    df[f'beavStuff_{model_name}'] = normalized_pred

# ==== Step 6: Save detailed output ====
# Get the original filename without extension
original_filename = os.path.splitext(os.path.basename(file_path))[0]
output_file = os.path.join(subfolder_path, f"{original_filename}_with_stuff_models.csv")
df.to_csv(output_file, index=False)
print(f"✅ Detailed file saved as {output_file}")

# ==== Step 7: Create leaderboards ====
print("⚙️ Creating leaderboards...")

# Get all stuff columns
stuff_columns = [f'beavStuff_{name}' for name in predictions.keys()]

# ==== Pitch-Level Leaderboard ====
# Group by Pitcher and TaggedPitchType
pitch_leaderboard = df.groupby(['Pitcher', 'TaggedPitchType'])[stuff_columns].mean().reset_index()

# Add pitch count
pitch_counts = df.groupby(['Pitcher', 'TaggedPitchType']).size().reset_index(name='PitchCount')
pitch_leaderboard = pitch_leaderboard.merge(pitch_counts, on=['Pitcher', 'TaggedPitchType'])

# Sort by the selected model
sort_column = f'beavStuff_{sort_model_name}'
pitch_leaderboard = pitch_leaderboard.sort_values(sort_column, ascending=False)

# ==== Pitcher-Level Leaderboard ====
# Group by Pitcher only
pitcher_leaderboard = df.groupby('Pitcher')[stuff_columns].mean().reset_index()

# Add total pitch count
pitcher_counts = df.groupby('Pitcher').size().reset_index(name='TotalPitchCount')
pitcher_leaderboard = pitcher_leaderboard.merge(pitcher_counts, on='Pitcher')

# Sort by the selected model
pitcher_leaderboard = pitcher_leaderboard.sort_values(sort_column, ascending=False)

# ==== Step 8: Save leaderboards ====
# Save pitch-level leaderboard
pitch_leaderboard_file = os.path.join(subfolder_path, f"{original_filename}_stuff_leaderboard_pitch_level.csv")
pitch_leaderboard.to_csv(pitch_leaderboard_file, index=False)
print(f"\n✅ Pitch-level leaderboard saved as {pitch_leaderboard_file}")

# Save pitcher-level leaderboard
pitcher_leaderboard_file = os.path.join(subfolder_path, f"{original_filename}_stuff_leaderboard_pitcher_level.csv")
pitcher_leaderboard.to_csv(pitcher_leaderboard_file, index=False)
print(f"✅ Pitcher-level leaderboard saved as {pitcher_leaderboard_file}")

print(f"\n📊 Summary:")
print(f"Total pitcher/pitch type combinations: {len(pitch_leaderboard)}")
print(f"Total pitchers: {len(pitcher_leaderboard)}")
print(f"Top pitch performer: {pitch_leaderboard.iloc[0]['Pitcher']} {pitch_leaderboard.iloc[0]['TaggedPitchType']} - {sort_model_name}: {pitch_leaderboard.iloc[0][sort_column]:.1f}")
print(f"Top pitcher performer: {pitcher_leaderboard.iloc[0]['Pitcher']} - {sort_model_name}: {pitcher_leaderboard.iloc[0][sort_column]:.1f}")

print(f"\n📁 All files saved in: {subfolder_path}")
print(f"   - {os.path.basename(output_file)}")
print(f"   - {os.path.basename(pitch_leaderboard_file)}")
print(f"   - {os.path.basename(pitcher_leaderboard_file)}")
