import pandas as pd
import numpy as np
import joblib
from tqdm import tqdm

# Load dataset and resources
df = pd.read_csv('master_23_24.csv')

# Load lookup tables
discrete_lookup = pd.read_csv('xrv_discrete_lookup_table_corrected.csv')
actual_lookup = pd.read_csv('xrv_actual_results_lookup_table_corrected.csv')

# Smooth PitchCall categories
pitch_call_mapping = {
    'FoulBallNotFieldable': 'FoulBall',
    'FoulBallFieldable': 'FoulBall',
    'FouldBallNotFieldable': 'FoulBall',
    'BallInDirt': 'BallCalled',
    'BallIntentional': 'BallCalled',
    'BallinDirt': 'BallCalled',
    'BalIntentional': 'BallCalled',
    'WildPitch': 'BallCalled',
    'ballCalled': 'BallCalled',
    'SrikeCalled': 'StrikeCalled',
    'SrikeCalled ': 'StrikeCalled',
    'StriekC': 'StrikeCalled',
    'inPlay': 'InPlay',
    'inPLay': 'InPlay',
    'InPLay': 'InPlay',
    'BattersInterference': 'InPlay',
    'CatchersInterference': 'InPlay',
    'FlyBall': 'InPlay',
    'StriekSwinging': 'StrikeSwinging',
    'StrkeSwinging ': 'StrikeSwinging',
    'StrkeSwinging': 'StrikeSwinging',
    'SwingingStrike': 'StrikeSwinging',
    'SwinginStrike': 'StrikeSwinging'
}

df['PitchCallSmoothed'] = df['PitchCall'].replace(pitch_call_mapping)
df = df[df['PitchCallSmoothed'] != 'Undefined']

# Create Count string
df['Count'] = 'C_' + df['Balls'].astype(str) + '-' + df['Strikes'].astype(str)

# Calculate xwOBAcon for balls in play
model = joblib.load('xwoba_model_calibrated.pkl')
features = ['ExitSpeed', 'Angle']

bip_mask = df['PitchCallSmoothed'] == 'InPlay'
probabilities = model.predict_proba(df.loc[bip_mask, features])
woba_weights = {'Out': 0.000, 'Single': 0.890, 'Double': 1.270, 'Triple': 1.620, 'HomeRun': 2.100}
num_to_label = {0: 'Out', 1: 'Single', 2: 'Double', 3: 'Triple', 4: 'HomeRun'}
woba_weights_list = [woba_weights[num_to_label[c]] for c in model.classes_]
xwoba_bip = np.sum(probabilities * woba_weights_list, axis=1)

df['xwOBAcon'] = np.nan
df.loc[bip_mask, 'xwOBAcon'] = xwoba_bip

# Calculate RunsRemainingIncludingThisPitch
df['HalfInningID'] = df['GameID'].astype(str) + '_' + df['Inning'].astype(str) + '_' + df['Top/Bottom']
total_runs = df.groupby('HalfInningID')['RunsScored'].sum().reset_index().rename(columns={'RunsScored': 'TotalRunsInHalfInning'})
df = df.merge(total_runs, on='HalfInningID', how='left')
df['CumulativeRuns'] = df.groupby('HalfInningID')['RunsScored'].cumsum()
df['RunsRemainingAfter'] = df['TotalRunsInHalfInning'] - df['CumulativeRuns']
df['RunsRemainingIncludingThisPitch'] = df['RunsRemainingAfter'] + df['RunsScored']

# ---------------------------
# Single xRV assignment (Outcome-Weighted approach)
# ---------------------------

# Initialize xRV column
df['xRV'] = np.nan

# 1. Assign xRV for non-bip events using discrete lookup
non_bip_df = df[df['PitchCallSmoothed'] != 'InPlay']
discrete_lookup_key = discrete_lookup.set_index(['Count', 'PitchCallSmoothed'])['RunValue']

# Create multi-index keys for fast matching
non_bip_keys = list(zip(non_bip_df['Count'], non_bip_df['PitchCallSmoothed']))

# Map run values directly
df.loc[non_bip_df.index, 'xRV'] = [
    discrete_lookup_key.get(key, np.nan) for key in tqdm(non_bip_keys, desc="Mapping discrete xRV")
]

# 2. Calculate xRV for balls in play using predicted outcome probabilities
print("⚙️ Calculating xRV for balls in play...")

# Get the outcome labels in the same order as the model classes
outcome_labels = [num_to_label[c] for c in model.classes_]

# Create lookup key for actual results
play_result_mapping = {
    'Single': 'Single', 'Double': 'Double', 'Triple': 'Triple', 'HomeRun': 'HomeRun', 'Homerun': 'HomeRun',
    'Out': 'Out', 'Error': 'Out', 'Sacrifice': 'Out', 'FieldersChoice': 'Out',
    'SIngle': 'Single', 'error': 'Out', 'homerun': 'HomeRun', 'OUt': 'Out', 'sacrifice': 'Out'
}
df['PlayResultSmoothed'] = df['PlayResult'].replace(play_result_mapping)
df.loc[(df['PitchCallSmoothed'] == 'InPlay') & (df['PlayResultSmoothed'].isna()), 'PlayResultSmoothed'] = 'Out'

actual_lookup_key = actual_lookup.set_index(['Count', 'PlayResultSmoothed'])['RunValue']

# For balls in play, calculate weighted xRV based on predicted outcome probabilities
bip_mask = df['PitchCallSmoothed'] == 'InPlay'
bip_df = df[bip_mask].copy()

for count in tqdm(bip_df['Count'].unique(), desc="Calculating xRV for balls in play"):
    count_mask = (df['PitchCallSmoothed'] == 'InPlay') & (df['Count'] == count)
    count_df = df[count_mask]
    
    if len(count_df) == 0:
        continue
    
    # Get predicted probabilities for this count
    probabilities = model.predict_proba(count_df[features])
    
    # Calculate weighted xRV for each pitch
    for i, (idx, row) in enumerate(count_df.iterrows()):
        weighted_xrv = 0
        for j, outcome in enumerate(outcome_labels):
            prob = probabilities[i, j]
            # Look up xRV for this outcome and count
            xrv_for_outcome = actual_lookup_key.get((count, outcome), 0)
            weighted_xrv += prob * xrv_for_outcome
        
        df.loc[idx, 'xRV'] = weighted_xrv

# Save the dataset with xRV
df.to_csv('training_data_with_xrv.csv', index=False)

print("✅ xRV column (discrete for non-BIP, outcome-weighted for BIP) added successfully.") 