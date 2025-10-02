import pandas as pd
import numpy as np

# Load the data with xRV
df = pd.read_csv('training_data_with_xrv.csv')

# Step 1: Calculate transformed accelerations (location-adjusted)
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

    return a_tang, a_horz, a_vert

# Apply the transformation to the entire dataset
a_tang, a_horz, a_vert = transform_accelerations(
    df['vx0'].values,
    df['vy0'].values,
    df['vz0'].values,
    df['ax0'].values,
    df['ay0'].values,
    df['az0'].values
)

df['a_tang'] = a_tang
df['a_horz'] = a_horz
df['a_vert'] = a_vert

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

# Save the result
df.to_csv('training_data_with_pitch_diffs.csv', index=False)

print("✅ Pitch differentials and location-adjusted accelerations added successfully.")
print(f"📊 Dataset shape: {df.shape}")
print(f"🎯 Features added: SpeedDiff, HBreakDiff, VBreakDiff, a_tang, a_horz, a_vert") 