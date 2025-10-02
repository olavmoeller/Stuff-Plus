import pandas as pd
import numpy as np
import joblib
from statsmodels.nonparametric.smoothers_lowess import lowess
from collections import defaultdict
import matplotlib.pyplot as plt
import math

# Load the dataset
df = pd.read_csv('master_23_24.csv')

# Load your trained model
model = joblib.load('xwoba_model_calibrated.pkl')
features = ['ExitSpeed', 'Angle']

# Define wOBA weights
woba_weights = {
    'Out': 0.000, 'Single': 0.890, 'Double': 1.270,
    'Triple': 1.620, 'HomeRun': 2.100, 'HitByPitch': 0.720, 'Walk': 0.690
}

num_to_label = {0: 'Out', 1: 'Single', 2: 'Double', 3: 'Triple', 4: 'HomeRun'}

# Calculate xwOBAcon for balls in play
bip_mask = df['PitchCall'] == 'InPlay'
probabilities = model.predict_proba(df.loc[bip_mask, features])
woba_weights_list = [woba_weights[num_to_label[c]] for c in model.classes_]
xwoba_bip = np.sum(probabilities * woba_weights_list, axis=1)

df['xwOBAcon'] = np.nan
df.loc[bip_mask, 'xwOBAcon'] = xwoba_bip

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

# Create Half-Inning ID
df['HalfInningID'] = df['GameID'].astype(str) + '_' + df['Inning'].astype(str) + '_' + df['Top/Bottom']

# Calculate total runs in each half-inning
total_runs = df.groupby('HalfInningID')['RunsScored'].sum().reset_index().rename(columns={'RunsScored': 'TotalRunsInHalfInning'})
df = df.merge(total_runs, on='HalfInningID', how='left')

# Calculate cumulative runs scored up to each pitch
df['CumulativeRuns'] = df.groupby('HalfInningID')['RunsScored'].cumsum()

# Calculate runs remaining after each pitch
df['RunsRemainingAfter'] = df['TotalRunsInHalfInning'] - df['CumulativeRuns']

# ✅ Include runs scored on this pitch itself
df['RunsRemainingIncludingThisPitch'] = df['RunsRemainingAfter'] + df['RunsScored']

# Create Count string
df['Count'] = 'C_' + df['Balls'].astype(str) + '-' + df['Strikes'].astype(str)

# ✅ Remove logically impossible counts
invalid_counts = ['C_0-3', 'C_1-3', 'C_2-3', 'C_2-4', 'C_4-0', 'C_4-1', 'C_4-2']
df = df[~df['Count'].isin(invalid_counts)]

# Calculate average runs remaining after each count across all pitches
avg_runs_remaining_by_count = df.groupby('Count')['RunsRemainingIncludingThisPitch'].mean().reset_index().rename(columns={'RunsRemainingIncludingThisPitch': 'AvgRunsRemainingAtCount'})

# -------------------------------
# Calculate xRV based on xwOBAcon
# -------------------------------

bip_df = df[df['PitchCallSmoothed'] == 'InPlay']
unique_counts = bip_df['Count'].unique()

lowess_curves = defaultdict(dict)

for count in unique_counts:
    subset = bip_df[bip_df['Count'] == count]
    if len(subset) < 50:
        continue

    smoothed = lowess(
        endog=subset['RunsRemainingIncludingThisPitch'],
        exog=subset['xwOBAcon'],
        frac=0.1,
        return_sorted=True
    )

    avg_runs_remaining_at_count = avg_runs_remaining_by_count.loc[avg_runs_remaining_by_count['Count'] == count, 'AvgRunsRemainingAtCount'].values[0]

    lowess_curves[count]['xwOBAcon'] = smoothed[:, 0]
    lowess_curves[count]['AvgRunsRemainingAfter'] = smoothed[:, 1]
    lowess_curves[count]['AvgRunsRemainingAtCount'] = avg_runs_remaining_at_count
    lowess_curves[count]['RunValue'] = smoothed[:, 1] - avg_runs_remaining_at_count

# Save the Lowess curves
with open('xrv_lowess_curves_corrected.pkl', 'wb') as f:
    joblib.dump(lowess_curves, f)

# --------------------------------
# Calculate xRV based on Actual Result
# --------------------------------

play_result_mapping = {
    'Single': 'Single',
    'Double': 'Double',
    'Triple': 'Triple',
    'HomeRun': 'HomeRun',
    'Homerun': 'HomeRun',
    'Out': 'Out',
    'Error': 'Out',
    'Sacrifice': 'Out',
    'FieldersChoice': 'Out',
    'SIngle': 'Single',
    'error': 'Out',
    'homerun': 'HomeRun',
    'OUt': 'Out',
    'sacrifice': 'Out'
}

df['PlayResultSmoothed'] = df['PlayResult'].replace(play_result_mapping)

# ✅ Remove pitches that are InPlay but have an undefined PlayResult
df = df[~((df['PitchCallSmoothed'] == 'InPlay') & (df['PlayResultSmoothed'] == 'Undefined'))]

# Group by Count and PlayResult to get avg runs remaining after each event
actual_lookup = df[df['PitchCallSmoothed'] == 'InPlay'].groupby(['Count', 'PlayResultSmoothed'])['RunsRemainingIncludingThisPitch'].mean().reset_index().rename(columns={'RunsRemainingIncludingThisPitch': 'AvgRunsRemainingAfterEvent'})

# Merge in the baseline expected runs for each count
actual_lookup = actual_lookup.merge(avg_runs_remaining_by_count, on='Count', how='left')

# Calculate run value relative to the baseline
actual_lookup['RunValue'] = actual_lookup['AvgRunsRemainingAfterEvent'] - actual_lookup['AvgRunsRemainingAtCount']

# Save the actual result lookup table
actual_lookup.to_csv('xrv_actual_results_lookup_table_corrected.csv', index=False)

# --------------------------------
# ✅ Calculate Discrete Lookup Table for Non-BIP Events
# --------------------------------

non_bip_df = df[df['PitchCallSmoothed'] != 'InPlay']

discrete_lookup = non_bip_df.groupby(['Count', 'PitchCallSmoothed'])['RunsRemainingIncludingThisPitch'].mean().reset_index()
discrete_lookup.rename(columns={'RunsRemainingIncludingThisPitch': 'AvgRunsRemainingAfter'}, inplace=True)

discrete_lookup = discrete_lookup.merge(avg_runs_remaining_by_count, on='Count', how='left')
discrete_lookup['RunValue'] = discrete_lookup['AvgRunsRemainingAfter'] - discrete_lookup['AvgRunsRemainingAtCount']

# Save the discrete lookup table
discrete_lookup.to_csv('xrv_discrete_lookup_table_corrected.csv', index=False)

print("✅ All run value tables (Lowess, Actual Result, Discrete) created successfully.")


