import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error
from scipy import stats
import warnings

# Suppress warnings that clutter output
warnings.filterwarnings('ignore', category=UserWarning, module='sklearn.utils.validation')
warnings.filterwarnings('ignore', category=FutureWarning, module='pandas')

def load_data():
    """
    Load 2024 and 2025 Trackman data
    """
    print("📊 Loading Trackman data...")
    
    try:
        df_2024 = pd.read_csv('clean2024master.csv')
        df_2025 = pd.read_csv('clean2025master.csv')
        
        print(f"✅ 2024 data loaded: {df_2024.shape}")
        print(f"✅ 2025 data loaded: {df_2025.shape}")
        
        return df_2024, df_2025
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return None, None

def normalize_name(name):
    """
    Normalize pitcher names for matching
    """
    if pd.isna(name):
        return None
    
    name = str(name).replace('*', '').replace('+', '').replace('#', '').strip()
    parts = name.split()
    
    if len(parts) >= 2:
        first_name = parts[0]
        last_name = ' '.join(parts[1:])
        normalized = f"{last_name}, {first_name}"
    else:
        normalized = name
    
    return normalized

def match_players(df_2024, df_2025):
    """
    Match players between 2024 and 2025 datasets
    """
    print("\n🔍 MATCHING PLAYERS:")
    print("=" * 50)
    
    # Get unique pitchers from both datasets
    pitchers_2024 = df_2024['Pitcher'].unique()
    pitchers_2025 = df_2025['Pitcher'].unique()
    
    print(f"📊 Unique pitchers in 2024: {len(pitchers_2024)}")
    print(f"📊 Unique pitchers in 2025: {len(pitchers_2025)}")
    
    # Normalize names for matching
    pitchers_2024_norm = {normalize_name(name): name for name in pitchers_2024}
    pitchers_2025_norm = {normalize_name(name): name for name in pitchers_2025}
    
    # Find matches
    matches = []
    for norm_name in pitchers_2024_norm:
        if norm_name in pitchers_2025_norm:
            matches.append({
                'name_2024': pitchers_2024_norm[norm_name],
                'name_2025': pitchers_2025_norm[norm_name],
                'normalized_name': norm_name
            })
    
    print(f"📊 Found {len(matches)} matched players")
    
    if len(matches) > 0:
        print(f"📋 Sample matches:")
        for i, match in enumerate(matches[:5]):
            print(f"   {i+1}. {match['name_2024']} -> {match['name_2025']}")
        if len(matches) > 5:
            print(f"   ... and {len(matches) - 5} more")
    
    return matches

def get_result_vectorized(df):
    """
    Vectorized version of get_result function
    """
    # Initialize Result column with None
    result = pd.Series(index=df.index, dtype='object')
    
    # Hit by pitch (highest priority)
    hbp_mask = df['PitchCall'] == 'HitByPitch'
    result[hbp_mask] = 'HitByPitch'
    
    # Walk (second priority)
    walk_mask = (df['KorBB'] == 'Walk') & ~hbp_mask
    result[walk_mask] = 'Walk'
    
    # Strikeout
    k_mask = (df['KorBB'] == 'Strikeout') & ~hbp_mask & ~walk_mask
    result[k_mask] = 'Out'
    
    # In play - hits
    hit_results = ['Single', 'Double', 'Triple', 'HomeRun']
    inplay_mask = (df['PitchCall'] == 'InPlay') & ~hbp_mask & ~walk_mask & ~k_mask
    hit_mask = inplay_mask & df['PlayResult'].isin(hit_results)
    result[hit_mask] = df.loc[hit_mask, 'PlayResult']
    
    # In play - outs
    out_mask = inplay_mask & ~hit_mask
    result[out_mask] = 'Out'
    
    return result

def calculate_league_averages(df_2024, df_2025):
    """
    Calculate league average wOBA and ERA for scaling
    """
    print("\n📊 CALCULATING LEAGUE AVERAGES:")
    print("=" * 50)
    
    # Get final pitches for proper PA counting
    df_2024_sorted = df_2024.sort_values(['GameID', 'Inning', 'Top/Bottom', 'PAofInning', 'PitchofPA'])
    final_pitches_2024 = df_2024_sorted.groupby(['GameID', 'Inning', 'Top/Bottom', 'PAofInning']).tail(1).copy()
    
    # Calculate results using vectorized function
    final_pitches_2024['Result'] = get_result_vectorized(final_pitches_2024)
    final_pitches_2024 = final_pitches_2024[final_pitches_2024['Result'].notnull()]
    
    # wOBA weights
    woba_weights = {
        'Out': 0.000, 'Single': 0.890, 'Double': 1.270,
        'Triple': 1.620, 'HomeRun': 2.100, 'HitByPitch': 0.720, 'Walk': 0.690
    }
    
    league_woba_2024 = final_pitches_2024['Result'].map(woba_weights).mean()
    
    # Convert to ERA using our formula
    league_era_2024 = 43.691 * (league_woba_2024 ** 2) + 0.100
    
    print(f"📊 2024 League average wOBA: {league_woba_2024:.3f}")
    print(f"📊 2024 League average ERA: {league_era_2024:.3f}")
    
    # Calculate league HR/FB rate for xFIP
    flyballs = df_2024[df_2024['TaggedHitType'] == 'FlyBall']
    total_flyballs = len(flyballs)
    home_runs = len(flyballs[flyballs['PlayResult'] == 'HomeRun'])
    
    if total_flyballs > 0:
        hr_fb_rate = home_runs / total_flyballs
        print(f"📊 2024 League HR/FB rate: {hr_fb_rate:.3f} ({home_runs}/{total_flyballs})")
    else:
        print("❌ No flyballs found in 2024 data")
        print("❌ Cannot calculate xFIP without HR/FB rate data")
        return None
    
    return {
        'league_woba_2024': league_woba_2024,
        'league_era_2024': league_era_2024,
        'hr_fb_rate': hr_fb_rate,
        'final_pitches_2024': final_pitches_2024
    }

def calculate_fip_constant(df):
    """
    Calculate FIP constant using league-wide statistics
    FIP Constant = lgERA – (((13*lgHR)+(3*(lgBB+lgHBP))-(2*lgK))/lgIP)
    """
    print("📊 Calculating FIP constant...")
    
    # Calculate total innings pitched
    strikeouts = (df['KorBB'] == 'Strikeout').sum()
    outs_on_play = df['OutsOnPlay'].sum()
    total_outs = strikeouts + outs_on_play
    total_innings = total_outs / 3
    
    if total_innings == 0:
        print("❌ No innings found in data")
        return None
    
    # Get final pitches for proper PA counting
    df_sorted = df.sort_values(['GameID', 'Inning', 'Top/Bottom', 'PAofInning', 'PitchofPA'])
    final_pitches = df_sorted.groupby(['GameID', 'Inning', 'Top/Bottom', 'PAofInning']).tail(1).copy()
    
    # Calculate results using vectorized function
    final_pitches['Result'] = get_result_vectorized(final_pitches)
    final_pitches = final_pitches[final_pitches['Result'].notnull()]
    
    # Count events from Result column (this avoids double counting)
    home_runs = (final_pitches['Result'] == 'HomeRun').sum()
    walks = (final_pitches['Result'] == 'Walk').sum()
    hit_by_pitches = (final_pitches['Result'] == 'HitByPitch').sum()
    
    # wOBA weights
    woba_weights = {
        'Out': 0.000, 'Single': 0.890, 'Double': 1.270,
        'Triple': 1.620, 'HomeRun': 2.100, 'HitByPitch': 0.720, 'Walk': 0.690
    }
    
    league_woba = final_pitches['Result'].map(woba_weights).mean()
    league_era = 43.691 * (league_woba ** 2) + 0.100
    
    # Calculate FIP constant
    fip_constant = league_era - (((13 * home_runs) + (3 * (walks + hit_by_pitches)) - (2 * strikeouts)) / total_innings)
    
    print(f"📊 League statistics:")
    print(f"   Home Runs: {home_runs}")
    print(f"   Walks: {walks}")
    print(f"   Hit By Pitches: {hit_by_pitches}")
    print(f"   Strikeouts: {strikeouts}")
    print(f"   Total Innings: {total_innings:.1f}")
    print(f"   League ERA: {league_era:.3f}")
    print(f"   FIP Constant: {fip_constant:.3f}")
    
    return fip_constant

def calculate_woba_from_trackman(df, pitcher_name):
    """
    Calculate wOBA for a specific pitcher
    """
    pitcher_data = df[df['Pitcher'] == pitcher_name]
    
    if len(pitcher_data) == 0:
        return None, 0
    
    # Get final pitch of each PA
    pitcher_data = pitcher_data.sort_values(['GameID', 'Inning', 'Top/Bottom', 'PAofInning', 'PitchofPA'])
    final_pitches = pitcher_data.groupby(['GameID', 'Inning', 'Top/Bottom', 'PAofInning']).tail(1).copy()
    
    # Calculate wOBA using vectorized function
    final_pitches['Result'] = get_result_vectorized(final_pitches)
    final_pitches = final_pitches[final_pitches['Result'].notnull()]
    
    if len(final_pitches) == 0:
        return None, 0
    
    woba_weights = {
        'Out': 0.000, 'Single': 0.890, 'Double': 1.270,
        'Triple': 1.620, 'HomeRun': 2.100, 'HitByPitch': 0.720, 'Walk': 0.690
    }
    
    woba = final_pitches['Result'].map(woba_weights).mean()
    return woba, len(final_pitches)

def calculate_fip_from_trackman(df, pitcher_name, fip_constant):
    """
    Calculate FIP for a specific pitcher
    """
    pitcher_data = df[df['Pitcher'] == pitcher_name]
    
    if len(pitcher_data) == 0:
        return None
    
    # Get final pitches for proper PA counting
    pitcher_data = pitcher_data.sort_values(['GameID', 'Inning', 'Top/Bottom', 'PAofInning', 'PitchofPA'])
    final_pitches = pitcher_data.groupby(['GameID', 'Inning', 'Top/Bottom', 'PAofInning']).tail(1).copy()
    
    # Calculate results using vectorized function
    final_pitches['Result'] = get_result_vectorized(final_pitches)
    final_pitches = final_pitches[final_pitches['Result'].notnull()]
    
    if len(final_pitches) == 0:
        return None
    
    # Count events from Result column (this avoids double counting)
    home_runs = (final_pitches['Result'] == 'HomeRun').sum()
    walks = (final_pitches['Result'] == 'Walk').sum()
    hit_by_pitches = (final_pitches['Result'] == 'HitByPitch').sum()
    
    # Count strikeouts separately (since they're not in Result column)
    strikeouts = (pitcher_data['KorBB'] == 'Strikeout').sum()
    
    # Calculate innings pitched
    outs_on_play = pitcher_data['OutsOnPlay'].sum()
    total_outs = strikeouts + outs_on_play
    innings = total_outs / 3
    
    if innings == 0:
        return None
    
    # Calculate FIP
    fip = ((13 * home_runs + 3 * (walks + hit_by_pitches) - 2 * strikeouts) / innings) + fip_constant
    
    return fip

def calculate_kbb_pct_from_trackman(df, pitcher_name):
    """
    Calculate K-BB% for a specific pitcher
    """
    pitcher_data = df[df['Pitcher'] == pitcher_name]
    
    if len(pitcher_data) == 0:
        return None, 0
    
    # Get final pitches for PA counting
    pitcher_data = pitcher_data.sort_values(['GameID', 'Inning', 'Top/Bottom', 'PAofInning', 'PitchofPA'])
    final_pitches = pitcher_data.groupby(['GameID', 'Inning', 'Top/Bottom', 'PAofInning']).tail(1).copy()
    
    # Calculate results using vectorized function
    final_pitches['Result'] = get_result_vectorized(final_pitches)
    final_pitches = final_pitches[final_pitches['Result'].notnull()]
    
    total_pa = len(final_pitches)
    if total_pa == 0:
        return None, 0
    
    # Count from Result column to avoid double counting
    bb_count = (final_pitches['Result'] == 'Walk').sum()
    
    # Count strikeouts separately (since they're not in Result column)
    k_count = (pitcher_data['KorBB'] == 'Strikeout').sum()
    
    k_bb_pct = ((k_count - bb_count) / total_pa) * 100
    
    return k_bb_pct, total_pa

def calculate_xfip_from_trackman(df, pitcher_name, hr_fb_rate, fip_constant):
    """
    Calculate xFIP for a specific pitcher
    """
    pitcher_data = df[df['Pitcher'] == pitcher_name]
    
    if len(pitcher_data) == 0:
        return None
    
    # Get final pitches for proper PA counting
    pitcher_data = pitcher_data.sort_values(['GameID', 'Inning', 'Top/Bottom', 'PAofInning', 'PitchofPA'])
    final_pitches = pitcher_data.groupby(['GameID', 'Inning', 'Top/Bottom', 'PAofInning']).tail(1).copy()
    
    # Calculate results using vectorized function
    final_pitches['Result'] = get_result_vectorized(final_pitches)
    final_pitches = final_pitches[final_pitches['Result'].notnull()]
    
    if len(final_pitches) == 0:
        return None
    
    # Count events from Result column (this avoids double counting)
    walks = (final_pitches['Result'] == 'Walk').sum()
    hit_by_pitches = (final_pitches['Result'] == 'HitByPitch').sum()
    
    # Count strikeouts separately (since they're not in Result column)
    strikeouts = (pitcher_data['KorBB'] == 'Strikeout').sum()
    
    # Calculate innings pitched
    outs_on_play = pitcher_data['OutsOnPlay'].sum()
    total_outs = strikeouts + outs_on_play
    innings = total_outs / 3
    
    if innings == 0:
        return None
    
    # Count actual fly balls
    flyballs = len(pitcher_data[pitcher_data['TaggedHitType'] == 'FlyBall'])
    
    if flyballs == 0:
        return None
    
    # Calculate xFIP
    xfip = ((13 * (hr_fb_rate * flyballs) + 3 * (walks + hit_by_pitches) - 2 * strikeouts) / innings) + fip_constant
    
    return xfip

def load_stuff_models():
    """
    Load Stuff+ models (only unified diffs model)
    """
    print("📊 Loading Stuff+ models...")
    models = {}
    model_name = 'stuff_model_unified_diffs_weighted'
    try:
        model = joblib.load(f'{model_name}.pkl')
        models[model_name] = model
        print(f"✅ Loaded {model_name}")
    except Exception as e:
        print(f"❌ Error loading {model_name}: {e}")
    return models

def add_stuff_features(df):
    """
    Add Stuff+ model features to the dataframe
    """
    print("🔧 Adding Stuff+ features...")
    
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
    
    print("✅ Transformed accelerations added")
    
    return df

def filter_pitchers_with_complete_data(df_2024, df_2025, matches):
    """
    Unified filtering: pitchers must have at least 50 pitches in both years
    and at least 50 pitches with all required features in both 2024 and 2025
    """
    print("🔍 FILTERING PITCHERS WITH COMPLETE DATA:")
    print("=" * 50)
    
    # First, add all required features to both years
    df_2024 = add_stuff_features(df_2024)
    df_2025 = add_stuff_features(df_2025)
    
    # Define required features for Stuff+ models
    base_features = ['RelSpeed', 'SpinRate', 'SpinAxis', 'Extension', 'a_horz', 'a_vert', 'RelHeight', 'RelSide']
    diff_features = ['SpeedDiff', 'HBreakDiff', 'VBreakDiff']
    
    # Sort data chronologically and add pitch counts
    df_2024_sorted = df_2024.sort_values(['Pitcher', 'GameID', 'Inning', 'Top/Bottom', 'PAofInning', 'PitchofPA'])
    df_2024_sorted['PitchCount'] = df_2024_sorted.groupby('Pitcher').cumcount() + 1
    df_2025_sorted = df_2025.sort_values(['Pitcher', 'GameID', 'Inning', 'Top/Bottom', 'PAofInning', 'PitchofPA'])
    df_2025_sorted['PitchCount'] = df_2025_sorted.groupby('Pitcher').cumcount() + 1
    
    eligible_pitchers = []
    
    for match in matches:
        name_2024 = match['name_2024']
        name_2025 = match['name_2025']
        
        # Get pitcher data
        pitcher_2024 = df_2024_sorted[df_2024_sorted['Pitcher'] == name_2024]
        pitcher_2025 = df_2025_sorted[df_2025_sorted['Pitcher'] == name_2025]
        
        # Check 2024 pitch count
        if len(pitcher_2024) < 50:
            continue
        # Check 2025 pitch count
        if len(pitcher_2025) < 50:
            continue
        
        # Filter 2024 and 2025 data to only pitches with all required features
        missing_features_2024 = pitcher_2024[base_features].isnull().any(axis=1)
        pitcher_2024_with_features = pitcher_2024[~missing_features_2024].copy()
        missing_features_2025 = pitcher_2025[base_features].isnull().any(axis=1)
        pitcher_2025_with_features = pitcher_2025[~missing_features_2025].copy()
        
        # Recalculate pitch count for filtered data
        pitcher_2024_with_features['PitchCount'] = pitcher_2024_with_features.groupby('Pitcher').cumcount() + 1
        pitcher_2025_with_features['PitchCount'] = pitcher_2025_with_features.groupby('Pitcher').cumcount() + 1
        
        # Check if they have at least 50 pitches with all features in both years
        if len(pitcher_2024_with_features) < 50 or len(pitcher_2025_with_features) < 50:
            continue
        
        # If we get here, pitcher is eligible
        eligible_pitchers.append({
            'name_2024': name_2024,
            'name_2025': name_2025,
            'pitches_2024': len(pitcher_2024),
            'pitches_2024_with_features': len(pitcher_2024_with_features),
            'pitches_2025_total': len(pitcher_2025),
            'pitches_2025_with_features': len(pitcher_2025_with_features)
        })
    
    print(f"📊 Found {len(eligible_pitchers)} pitchers with complete data")
    print(f"   - At least 50 pitches in 2024 and 2025")
    print(f"   - At least 50 pitches with all required features in both years")
    
    return eligible_pitchers

def calculate_pitcher_fastball_averages(pitcher_data):
    """
    Calculate fastball averages for a single pitcher at different intervals
    """
    fastball_averages = {}
    
    # Identify fastball types
    fastball_types = ['Four-Seam', 'Sinker', 'Cutter']
    
    # Calculate intervals up to their max pitch count
    max_pitches = len(pitcher_data)
    intervals = [i for i in range(50, max_pitches + 1, 50)]
    
    for interval in intervals:
        interval_data = pitcher_data[pitcher_data['PitchCount'] <= interval]
        
        if len(interval_data) == 0:
            continue
            
        # Find fastballs in this interval
        fastballs = interval_data[interval_data['AutoPitchType'].isin(fastball_types)]
        
        if len(fastballs) > 0:
            # Use fastball averages
            avg_speed = fastballs['RelSpeed'].mean()
            avg_horz = fastballs['a_horz'].mean()
            avg_vert = fastballs['a_vert'].mean()
        else:
            # Fallback to fastest pitch in interval
            # Check if we have any valid RelSpeed values
            valid_speeds = interval_data['RelSpeed'].dropna()
            if len(valid_speeds) > 0:
                fastest_idx = valid_speeds.idxmax()
                fastest_pitch = interval_data.loc[fastest_idx]
                avg_speed = fastest_pitch['RelSpeed']
                avg_horz = fastest_pitch['a_horz']
                avg_vert = fastest_pitch['a_vert']
            else:
                # No valid speed data at all - skip this interval
                continue
        
        fastball_averages[interval] = {
            'speed': avg_speed,
            'horz': avg_horz,
            'vert': avg_vert
        }
    
    return fastball_averages

def calculate_all_pitcher_stats(df, pitcher_names, fip_constant, hr_fb_rate):
    """
    Calculate all statistics for multiple pitchers in one pass
    """
    results = {
        'woba': {},
        'fip': {},
        'kbb': {},
        'xfip': {},
        'pitch_counts': {}
    }
    
    # Pre-filter data for all pitchers at once
    pitcher_data = df[df['Pitcher'].isin(pitcher_names)].copy()
    
    if len(pitcher_data) == 0:
        return results
    
    # Sort and get final pitches for all pitchers at once - chronological order
    # GameID format: YYYYMMDD-Location-GameNumber ensures proper date ordering
    pitcher_data = pitcher_data.sort_values(['Pitcher', 'GameID', 'Inning', 'Top/Bottom', 'PAofInning', 'PitchofPA'])
    final_pitches = pitcher_data.groupby(['Pitcher', 'GameID', 'Inning', 'Top/Bottom', 'PAofInning']).tail(1).copy()
    
    # Calculate results using vectorized function
    final_pitches['Result'] = get_result_vectorized(final_pitches)
    final_pitches = final_pitches[final_pitches['Result'].notnull()]
    
    # Process each pitcher
    for pitcher in pitcher_names:
        pitcher_final = final_pitches[final_pitches['Pitcher'] == pitcher]
        pitcher_all = pitcher_data[pitcher_data['Pitcher'] == pitcher]
        
        if len(pitcher_final) == 0:
            continue
        
        # wOBA calculation
        woba_weights = {
            'Out': 0.000, 'Single': 0.890, 'Double': 1.270,
            'Triple': 1.620, 'HomeRun': 2.100, 'HitByPitch': 0.720, 'Walk': 0.690
        }
        woba = pitcher_final['Result'].map(woba_weights).mean()
        results['woba'][pitcher] = woba
        results['pitch_counts'][pitcher] = len(pitcher_final)
        
        # FIP calculation
        home_runs = (pitcher_final['Result'] == 'HomeRun').sum()
        walks = (pitcher_final['Result'] == 'Walk').sum()
        hit_by_pitches = (pitcher_final['Result'] == 'HitByPitch').sum()
        strikeouts = (pitcher_all['KorBB'] == 'Strikeout').sum()
        
        outs_on_play = pitcher_all['OutsOnPlay'].sum()
        total_outs = strikeouts + outs_on_play
        innings = total_outs / 3
        
        if innings > 0:
            fip = ((13 * home_runs + 3 * (walks + hit_by_pitches) - 2 * strikeouts) / innings) + fip_constant
            results['fip'][pitcher] = fip
        
        # K-BB% calculation
        bb_count = walks
        k_count = strikeouts
        k_bb_pct = ((k_count - bb_count) / len(pitcher_final)) * 100
        results['kbb'][pitcher] = k_bb_pct
        
        # xFIP calculation
        flyballs = len(pitcher_all[pitcher_all['TaggedHitType'] == 'FlyBall'])
        if flyballs > 0 and innings > 0:
            xfip = ((13 * (hr_fb_rate * flyballs) + 3 * (walks + hit_by_pitches) - 2 * strikeouts) / innings) + fip_constant
            results['xfip'][pitcher] = xfip
    
    return results

def calculate_stuff_predictions(df_2025, models, eligible_pitchers):
    """
    Calculate Stuff+ predictions at different pitch count intervals
    Uses only pitches with all required features for each pitcher
    """
    print("⚙️ Calculating Stuff+ predictions...")
    
    stuff_predictions = {}
    
    # Sort data chronologically and add pitch counts
    df_2025_sorted = df_2025.sort_values(['Pitcher', 'GameID', 'Inning', 'Top/Bottom', 'PAofInning', 'PitchofPA'])
    df_2025_sorted['PitchCount'] = df_2025_sorted.groupby('Pitcher').cumcount() + 1
    
    # Filter to only eligible pitchers
    eligible_names_2025 = [p['name_2025'] for p in eligible_pitchers]
    matched_data = df_2025_sorted[df_2025_sorted['Pitcher'].isin(eligible_names_2025)].copy()
    
    # Filter each pitcher's data to only include pitches with all required features
    base_features = ['RelSpeed', 'SpinRate', 'SpinAxis', 'Extension', 'a_horz', 'a_vert', 'RelHeight', 'RelSide']
    
    for model_name, model in models.items():
        print(f"🔧 Processing {model_name}...")
        
        # Get feature columns based on model type
        if 'diffs' in model_name:
            feature_cols = base_features + ['SpeedDiff', 'HBreakDiff', 'VBreakDiff']
        else:
            feature_cols = base_features
        
        # Calculate intervals for each pitcher based on their filtered pitch count
        for pitcher_info in eligible_pitchers:
            pitcher_name = pitcher_info['name_2025']
            pitcher_data = matched_data[matched_data['Pitcher'] == pitcher_name].copy()
            
            # Filter to only pitches with all required features
            missing_features = pitcher_data[base_features].isnull().any(axis=1)
            pitcher_data_filtered = pitcher_data[~missing_features].copy()
            
            if len(pitcher_data_filtered) < 50:
                continue
                
            # Recalculate pitch count for filtered data
            pitcher_data_filtered['PitchCount'] = pitcher_data_filtered.groupby('Pitcher').cumcount() + 1
            
            # Calculate fastball averages for this pitcher
            fastball_averages = calculate_pitcher_fastball_averages(pitcher_data_filtered)
            
            # Calculate intervals up to their max pitch count
            max_pitches = len(pitcher_data_filtered)
            intervals = [i for i in range(50, max_pitches + 1, 50)]
            
            for interval in intervals:
                interval_data = pitcher_data_filtered[pitcher_data_filtered['PitchCount'] <= interval]
                
                if len(interval_data) == 0:
                    continue
                    
                # For models with differentials, calculate differential features
                if 'diffs' in model_name:
                    if interval in fastball_averages:
                        avg_speed = fastball_averages[interval]['speed']
                        avg_horz = fastball_averages[interval]['horz']
                        avg_vert = fastball_averages[interval]['vert']
                        
                        # Create a copy to avoid SettingWithCopyWarning
                        interval_data = interval_data.copy()
                        interval_data['SpeedDiff'] = interval_data['RelSpeed'] - avg_speed
                        interval_data['HBreakDiff'] = interval_data['a_horz'] - avg_horz
                        interval_data['VBreakDiff'] = interval_data['a_vert'] - avg_vert
                    else:
                        continue  # Skip if no fastball data available
                
                # Check if all required features are available
                missing_features = [col for col in feature_cols if col not in interval_data.columns]
                if missing_features:
                    continue
                
                # Make prediction
                features = interval_data[feature_cols].values
                predictions = model.predict(features)
                avg_stuff = np.mean(predictions)
                
                # Store prediction
                key = f"{model_name}_{interval}_pitches"
                if key not in stuff_predictions:
                    stuff_predictions[key] = {}
                stuff_predictions[key][pitcher_name] = avg_stuff
    
    return stuff_predictions

def calculate_2024_stuffplus(df_2024, model, eligible_pitchers):
    """
    Calculate 2024 Stuff+ (unified diffs model) for each eligible pitcher using all pitches with features.
    Returns a dict {pitcher_name: avg_stuffplus}
    """
    base_features = ['RelSpeed', 'SpinRate', 'SpinAxis', 'Extension', 'a_horz', 'a_vert', 'RelHeight', 'RelSide']
    diff_features = ['SpeedDiff', 'HBreakDiff', 'VBreakDiff']
    stuffplus_2024 = {}
    
    # Sort and add pitch count
    df_2024_sorted = df_2024.sort_values(['Pitcher', 'GameID', 'Inning', 'Top/Bottom', 'PAofInning', 'PitchofPA'])
    df_2024_sorted['PitchCount'] = df_2024_sorted.groupby('Pitcher').cumcount() + 1
    
    for pitcher_info in eligible_pitchers:
        pitcher_name = pitcher_info['name_2024']
        pitcher_data = df_2024_sorted[df_2024_sorted['Pitcher'] == pitcher_name].copy()
        # Filter to only pitches with all required features
        missing_features = pitcher_data[base_features].isnull().any(axis=1)
        pitcher_data_filtered = pitcher_data[~missing_features].copy()
        if len(pitcher_data_filtered) < 50:
            continue
        # Calculate fastball averages for this pitcher (for diffs)
        fastball_averages = calculate_pitcher_fastball_averages(pitcher_data_filtered)
        # Use all pitches with features
        if len(pitcher_data_filtered) == 0:
            continue
        # Use the largest interval for diffs
        max_interval = max(fastball_averages.keys()) if fastball_averages else 50
        if max_interval in fastball_averages:
            avg_speed = fastball_averages[max_interval]['speed']
            avg_horz = fastball_averages[max_interval]['horz']
            avg_vert = fastball_averages[max_interval]['vert']
            pitcher_data_filtered['SpeedDiff'] = pitcher_data_filtered['RelSpeed'] - avg_speed
            pitcher_data_filtered['HBreakDiff'] = pitcher_data_filtered['a_horz'] - avg_horz
            pitcher_data_filtered['VBreakDiff'] = pitcher_data_filtered['a_vert'] - avg_vert
        else:
            continue
        feature_cols = base_features + diff_features
        if not all(col in pitcher_data_filtered.columns for col in feature_cols):
            continue
        features = pitcher_data_filtered[feature_cols].values
        predictions = model.predict(features)
        avg_stuff = np.mean(predictions)
        stuffplus_2024[pitcher_info['name_2025']] = avg_stuff  # use 2025 name for consistency
    return stuffplus_2024

def linear_transform_to_era_scale(values, league_era, league_era_std, direction='pos'):
    """
    Linear transformation to ERA scale using z-score (vectorized)
    direction: 'pos' (higher value = higher ERA, e.g. wOBA, FIP, xFIP),
               'neg' (higher value = lower ERA, e.g. K-BB%, Stuff+)
    """
    if len(values) == 0:
        return {}
    
    values_array = np.array(list(values.values()))
    mean_val = np.mean(values_array)
    std_val = np.std(values_array)
    
    # Vectorized z-score calculation
    z_scores = (values_array - mean_val) / std_val
    if direction == 'neg':
        era_estimates = league_era - (z_scores * league_era_std)
    else:
        era_estimates = league_era + (z_scores * league_era_std)
    
    # Create result dictionary
    keys = list(values.keys())
    transformed_values = dict(zip(keys, era_estimates))
    
    return transformed_values

def calculate_rmse(predictions, targets):
    """
    Calculate RMSE between predictions and targets
    """
    common_pitchers = set(predictions.keys()).intersection(set(targets.keys()))
    
    if len(common_pitchers) == 0:
        return None, 0
    
    mse_values = []
    for pitcher in common_pitchers:
        predicted = predictions[pitcher]
        actual = targets[pitcher]
        mse_values.append((predicted - actual) ** 2)
    
    rmse = np.sqrt(np.mean(mse_values))
    return rmse, len(common_pitchers)

def calculate_r2_and_correlation(predictions, targets):
    """
    Calculate R² and correlation coefficient between predictions and targets
    """
    common_pitchers = set(predictions.keys()).intersection(set(targets.keys()))
    
    if len(common_pitchers) < 2:
        return None, None, 0
    
    pred_values = [predictions[p] for p in common_pitchers]
    target_values = [targets[p] for p in common_pitchers]
    
    # Calculate correlation coefficient
    correlation = np.corrcoef(pred_values, target_values)[0, 1]
    
    # Calculate R²
    r2 = correlation ** 2
    
    return r2, correlation, len(common_pitchers)

def main():
    """
    Main evaluation function
    """
    print("🚀 Starting Stuff+ Evaluation...")
    
    # Load data
    df_2024, df_2025 = load_data()
    if df_2024 is None or df_2025 is None:
        return
    
    # Match players
    matches = match_players(df_2024, df_2025)
    if len(matches) == 0:
        print("❌ No matched players found")
        return
    
    # Calculate league averages
    league_info = calculate_league_averages(df_2024, df_2025)
    if league_info is None:
        print("❌ Failed to calculate league averages")
        return
    
    # Calculate FIP constant
    fip_constant = calculate_fip_constant(df_2024)
    if fip_constant is None:
        print("❌ Failed to calculate FIP constant")
        return
    
    # Load Stuff+ models
    models = load_stuff_models()
    if not models:
        print("❌ No Stuff+ models found")
        return
    
    # Check if we have any models loaded
    if len(models) == 0:
        print("❌ No Stuff+ models could be loaded")
        return
    
    # Unified filtering: get pitchers with complete data across all requirements
    eligible_pitchers = filter_pitchers_with_complete_data(df_2024, df_2025, matches)
    
    if len(eligible_pitchers) == 0:
        print("❌ No pitchers meet all data requirements")
        return
    
    # Extract pitcher names for calculations
    pitchers_2024 = [p['name_2024'] for p in eligible_pitchers]
    pitchers_2025 = [p['name_2025'] for p in eligible_pitchers]
    
    # Calculate all 2025 statistics in one pass
    print("\n📊 CALCULATING 2025 STATISTICS (TARGET):")
    print("=" * 50)
    
    stats_2025 = calculate_all_pitcher_stats(df_2025, pitchers_2025, fip_constant, league_info['hr_fb_rate'])
    
    woba_2025 = stats_2025['woba']
    pitch_counts_2025 = stats_2025['pitch_counts']
    
    if len(woba_2025) == 0:
        print("❌ No pitchers have 2025 data")
        return
    
    # Convert 2025 wOBA to ERA scale
    woba_era_2025 = {}
    for pitcher, woba in woba_2025.items():
        era = 43.691 * (woba ** 2) + 0.100
        woba_era_2025[pitcher] = era
    
    print(f"📊 2025 wOBA calculated for {len(woba_era_2025)} pitchers")
    
    # Calculate all 2024 statistics in one pass
    print("\n📊 CALCULATING 2024 PREDICTORS:")
    print("=" * 50)
    
    stats_2024 = calculate_all_pitcher_stats(df_2024, pitchers_2024, fip_constant, league_info['hr_fb_rate'])
    
    woba_2024 = stats_2024['woba']
    fip_2024 = stats_2024['fip']
    kbb_2024 = stats_2024['kbb']
    xfip_2024 = stats_2024['xfip']
    pitch_counts_2024 = stats_2024['pitch_counts']
    
    if len(woba_2024) == 0:
        print("❌ No pitchers have 2024 wOBA data")
        return
    
    if len(fip_2024) == 0:
        print("❌ No pitchers have 2024 FIP data")
        return
    
    if len(kbb_2024) == 0:
        print("❌ No pitchers have 2024 K-BB% data")
        return
    
    if len(xfip_2024) == 0:
        print("❌ No pitchers have 2024 xFIP data")
        return
    
    # Calculate Stuff+ predictions
    print("\n⚙️ CALCULATING STUFF+ PREDICTIONS:")
    print("=" * 50)
    stuff_predictions = calculate_stuff_predictions(df_2025, models, eligible_pitchers)
    
    if len(stuff_predictions) == 0:
        print("❌ No Stuff+ predictions could be calculated")
        return
    
    # Linear transform Stuff+ to ERA scale
    stuff_era_predictions = {}
    for key, predictions in stuff_predictions.items():
        stuff_era_predictions[key] = linear_transform_to_era_scale(predictions, league_info['league_era_2024'], 1.0, direction='neg')
    
    # Calculate 2024 Stuff+ for eligible pitchers
    print("\n📊 CALCULATING 2024 STUFF+ (UNIFIED DIFFS MODEL):")
    print("=" * 50)
    diffs_model = None
    for model_name, model in models.items():
        if 'diffs' in model_name:
            diffs_model = model
            break
    if diffs_model is None:
        print("❌ Unified diffs model not found!")
        return
    stuffplus_2024 = calculate_2024_stuffplus(df_2024, diffs_model, eligible_pitchers)
    stuffplus_2024_era = linear_transform_to_era_scale(stuffplus_2024, league_info['league_era_2024'], 1.0, direction='neg')

    # Filter all predictors to only eligible pitchers
    eligible_names_2025 = [p['name_2025'] for p in eligible_pitchers]
    
    # Filter 2025 wOBA to ERA scale for eligible pitchers
    woba_era_2025_filtered = {pitcher: woba_era_2025[pitcher] for pitcher in eligible_names_2025}
    
    # Filter 2025 wOBA (original scale) for R² calculations
    woba_2025_filtered = {pitcher: woba_2025[pitcher] for pitcher in eligible_names_2025}
    
    # Convert 2024 wOBA to ERA scale (only for eligible pitchers)
    woba_era_2024_filtered = {}
    woba_2024_filtered = {}  # Original scale for R²
    for pitcher_info in eligible_pitchers:
        name_2024 = pitcher_info['name_2024']
        name_2025 = pitcher_info['name_2025']
        if name_2024 in woba_2024:
            era = 43.691 * (woba_2024[name_2024] ** 2) + 0.100
            woba_era_2024_filtered[name_2025] = era
            woba_2024_filtered[name_2025] = woba_2024[name_2024]  # Original scale
    
    # Filter other 2024 predictors
    fip_2024_filtered = {}
    kbb_2024_filtered = {}
    xfip_2024_filtered = {}
    for pitcher_info in eligible_pitchers:
        name_2024 = pitcher_info['name_2024']
        name_2025 = pitcher_info['name_2025']
        if name_2024 in fip_2024:
            fip_2024_filtered[name_2025] = fip_2024[name_2024]
        if name_2024 in kbb_2024:
            kbb_2024_filtered[name_2025] = kbb_2024[name_2024]
        if name_2024 in xfip_2024:
            xfip_2024_filtered[name_2025] = xfip_2024[name_2024]
    
    # Linear transform K-BB% to ERA scale (for RMSE)
    kbb_era_2024_filtered = linear_transform_to_era_scale(kbb_2024_filtered, league_info['league_era_2024'], 1.0, direction='neg')

    # Filter Stuff+ predictions to only eligible pitchers
    stuff_era_predictions_filtered = {}
    for key, predictions in stuff_era_predictions.items():
        filtered_predictions = {pitcher: pred for pitcher, pred in predictions.items() 
                              if pitcher in eligible_names_2025}
        stuff_era_predictions_filtered[key] = filtered_predictions
    
    print(f"📊 Filtered predictors:")
    print(f"   2025 wOBA: {len(woba_era_2025_filtered)} pitchers")
    print(f"   2024 wOBA: {len(woba_era_2024_filtered)} pitchers")
    print(f"   2024 FIP: {len(fip_2024_filtered)} pitchers")
    print(f"   2024 K-BB%: {len(kbb_2024_filtered)} pitchers")
    print(f"   2024 xFIP: {len(xfip_2024_filtered)} pitchers")
    print(f"   2024 Stuff+: {len(stuffplus_2024_era)} pitchers")
    print(f"   Stuff+ predictions: {len([p for p in stuff_era_predictions_filtered.values() if p])} intervals")
    
    # Linear transform K-BB% to ERA scale
    kbb_era_2024_filtered = linear_transform_to_era_scale(kbb_2024_filtered, league_info['league_era_2024'], 1.0, direction='neg')
    
    # Calculate RMSE for each predictor
    print("\n📊 CALCULATING RMSE:")
    print("=" * 50)
    
    # 2024 predictors RMSE
    rmse_woba_2024, n_woba = calculate_rmse(woba_era_2024_filtered, woba_era_2025_filtered)
    rmse_fip_2024, n_fip = calculate_rmse(fip_2024_filtered, woba_era_2025_filtered)
    rmse_kbb_2024, n_kbb = calculate_rmse(kbb_era_2024_filtered, woba_era_2025_filtered)
    rmse_xfip_2024, n_xfip = calculate_rmse(xfip_2024_filtered, woba_era_2025_filtered)
    
    # Calculate RMSE for 2024 Stuff+
    rmse_stuffplus_2024, n_stuffplus_2024 = calculate_rmse(stuffplus_2024_era, woba_era_2025_filtered)

    print(f"📊 2024 Predictors RMSE:")
    print(f"   wOBA: {rmse_woba_2024:.3f} (n={n_woba})")
    print(f"   FIP: {rmse_fip_2024:.3f} (n={n_fip})")
    print(f"   K-BB%: {rmse_kbb_2024:.3f} (n={n_kbb})")
    print(f"   xFIP: {rmse_xfip_2024:.3f} (n={n_xfip})")
    print(f"   2024 Stuff+: {rmse_stuffplus_2024:.3f} (n={n_stuffplus_2024})")
    
    # Calculate R² and correlation for each predictor
    print("\n📊 CALCULATING R² AND CORRELATION:")
    print("=" * 50)
    
    # 2024 predictors R²
    r2_woba_2024, corr_woba_2024, n_woba_r2 = calculate_r2_and_correlation(woba_2024_filtered, woba_2025_filtered)
    r2_fip_2024, corr_fip_2024, n_fip_r2 = calculate_r2_and_correlation(fip_2024_filtered, woba_2025_filtered)
    r2_kbb_2024, corr_kbb_2024, n_kbb_r2 = calculate_r2_and_correlation(kbb_2024_filtered, woba_2025_filtered)
    r2_xfip_2024, corr_xfip_2024, n_xfip_r2 = calculate_r2_and_correlation(xfip_2024_filtered, woba_2025_filtered)
    
    # 2024 Stuff+ R²
    r2_stuffplus_2024, corr_stuffplus_2024, n_stuffplus_r2 = calculate_r2_and_correlation(stuffplus_2024, woba_2025_filtered)
    
    print(f"📊 2024 Predictors R² and Correlation:")
    print(f"   wOBA: R²={r2_woba_2024:.4f}, r={corr_woba_2024:.4f} (n={n_woba_r2})")
    print(f"   FIP: R²={r2_fip_2024:.4f}, r={corr_fip_2024:.4f} (n={n_fip_r2})")
    print(f"   K-BB%: R²={r2_kbb_2024:.4f}, r={corr_kbb_2024:.4f} (n={n_kbb_r2})")
    print(f"   xFIP: R²={r2_xfip_2024:.4f}, r={corr_xfip_2024:.4f} (n={n_xfip_r2})")
    print(f"   2024 Stuff+: R²={r2_stuffplus_2024:.4f}, r={corr_stuffplus_2024:.4f} (n={n_stuffplus_r2})")
    
    # Stuff+ RMSE at different intervals
    stuff_rmse_results = {}
    for key, predictions in stuff_era_predictions_filtered.items():
        rmse, n = calculate_rmse(predictions, woba_era_2025_filtered)
        if rmse is not None:
            stuff_rmse_results[key] = {'rmse': rmse, 'n': n}
    
    if len(stuff_rmse_results) == 0:
        print("❌ No Stuff+ RMSE results could be calculated")
        return
    
    print(f"\n📊 Stuff+ RMSE at pitch intervals:")
    for key, result in sorted(stuff_rmse_results.items()):
        print(f"   {key}: {result['rmse']:.3f} (n={result['n']})")
    
    # Show sample calculations
    print(f"\n📊 SAMPLE CALCULATIONS:")
    print("=" * 50)
    
    sample_matches = matches[:3]
    for match in sample_matches:
        name_2024 = match['name_2024']
        name_2025 = match['name_2025']
        
        print(f"\n📋 {name_2024} -> {name_2025}:")
        
        if name_2025 in woba_era_2025_filtered:
            print(f"   2025 wOBA ERA: {woba_era_2025_filtered[name_2025]:.3f}")
        
        if name_2025 in woba_era_2024_filtered:
            print(f"   2024 wOBA ERA: {woba_era_2024_filtered[name_2025]:.3f}")
        
        if name_2025 in fip_2024_filtered:
            print(f"   2024 FIP: {fip_2024_filtered[name_2025]:.3f}")
        
        if name_2025 in kbb_era_2024_filtered:
            print(f"   2024 K-BB% ERA: {kbb_era_2024_filtered[name_2025]:.3f}")
        
        if name_2025 in xfip_2024_filtered:
            print(f"   2024 xFIP: {xfip_2024_filtered[name_2025]:.3f}")
        
        if name_2025 in stuffplus_2024_era:
            print(f"   2024 Stuff+ ERA: {stuffplus_2024_era[name_2025]:.3f}")
    
    # Create visualization
    create_visualization(rmse_woba_2024, rmse_fip_2024, rmse_kbb_2024, rmse_xfip_2024, 
                        stuff_rmse_results, league_info, rmse_stuffplus_2024)

    # Stuff+ R² at different intervals
    stuff_r2_results = {}
    for key, predictions in stuff_predictions.items():
        r2, corr, n = calculate_r2_and_correlation(predictions, woba_2025_filtered)
        if r2 is not None:
            stuff_r2_results[key] = {'r2': r2, 'corr': corr, 'n': n}
    
    if len(stuff_r2_results) == 0:
        print("❌ No Stuff+ R² results could be calculated")
    else:
        print(f"\n📊 Stuff+ R² at pitch intervals:")
        for key, result in sorted(stuff_r2_results.items()):
            print(f"   {key}: R²={result['r2']:.4f}, r={result['corr']:.4f} (n={result['n']})")
    
    # Create R² visualization
    create_r2_visualization(r2_woba_2024, r2_fip_2024, r2_kbb_2024, r2_xfip_2024, 
                           r2_stuffplus_2024, stuff_r2_results, league_info)

def create_visualization(rmse_woba, rmse_fip, rmse_kbb, rmse_xfip, stuff_results, league_info, rmse_stuffplus_2024=None):
    """
    Create the evaluation visualization
    """
    print("\n📊 Creating visualization...")
    
    plt.figure(figsize=(12, 8))
    
    # Plot horizontal lines for 2024 predictors
    colors = ['blue', 'red', 'green', 'orange']
    labels = ['2024 wOBA', '2024 FIP', '2024 K-BB%', '2024 xFIP']
    values = [rmse_woba, rmse_fip, rmse_kbb, rmse_xfip]
    
    for i, (label, value, color) in enumerate(zip(labels, values, colors)):
        if value is not None:
            plt.axhline(y=value, color=color, linestyle='-', linewidth=2, label=f'{label}: {value:.3f}')
    
    # Plot 2024 Stuff+ horizontal line
    if rmse_stuffplus_2024 is not None:
        plt.axhline(y=rmse_stuffplus_2024, color='purple', linestyle='--', linewidth=2, label=f'2024 Stuff+: {rmse_stuffplus_2024:.3f}')
    
    # Plot Stuff+ line (only unified diffs model, sorted by interval)
    if stuff_results:
        intervals = []
        rmse_values = []
        for key, result in stuff_results.items():
            if 'diffs' not in key:
                continue  # Only plot unified diffs model
            # Extract pitch count from key (e.g., "stuff_model_unified_diffs_weighted_50_pitches" -> 50)
            parts = key.split('_')
            for part in parts:
                if part.isdigit():
                    intervals.append(int(part))
                    rmse_values.append(result['rmse'])
        # Sort by interval
        sorted_pairs = sorted(zip(intervals, rmse_values))
        sorted_intervals, sorted_rmse = zip(*sorted_pairs) if sorted_pairs else ([],[])
        if sorted_intervals:
            plt.plot(sorted_intervals, sorted_rmse, marker='o', color='purple', linewidth=2, label='2025 Stuff+ (intervals)')
    
    plt.xlabel('Pitch Interval (pitches)')
    plt.ylabel('RMSE (ERA scale)')
    plt.title('Predictive Power of Pitching Metrics (Lower RMSE = Better)')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig('stuff_evaluation_final.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("✅ Visualization saved as 'stuff_evaluation_final.png'")

def create_r2_visualization(r2_woba, r2_fip, r2_kbb, r2_xfip, r2_stuffplus_2024, stuff_results, league_info):
    """
    Create the R² evaluation visualization
    """
    print("\n📊 Creating R² visualization...")
    
    plt.figure(figsize=(12, 8))
    
    # Plot horizontal lines for 2024 predictors
    colors = ['blue', 'red', 'green', 'orange']
    labels = ['2024 wOBA', '2024 FIP', '2024 K-BB%', '2024 xFIP']
    values = [r2_woba, r2_fip, r2_kbb, r2_xfip]
    
    for i, (label, value, color) in enumerate(zip(labels, values, colors)):
        if value is not None:
            plt.axhline(y=value, color=color, linestyle='-', linewidth=2, label=f'{label}: R²={value:.4f}')
    
    # Plot 2024 Stuff+ horizontal line
    if r2_stuffplus_2024 is not None:
        plt.axhline(y=r2_stuffplus_2024, color='purple', linestyle='--', linewidth=2, label=f'2024 Stuff+: R²={r2_stuffplus_2024:.4f}')
    
    # Plot Stuff+ line (only unified diffs model, sorted by interval)
    if stuff_results:
        intervals = []
        r2_values = []
        for key, result in stuff_results.items():
            if 'diffs' not in key:
                continue  # Only plot unified diffs model
            # Extract pitch count from key (e.g., "stuff_model_unified_diffs_weighted_50_pitches" -> 50)
            parts = key.split('_')
            for part in parts:
                if part.isdigit():
                    intervals.append(int(part))
                    r2_values.append(result['r2'])
        # Sort by interval
        sorted_pairs = sorted(zip(intervals, r2_values))
        sorted_intervals, sorted_r2 = zip(*sorted_pairs) if sorted_pairs else ([],[])
        if sorted_intervals:
            plt.plot(sorted_intervals, sorted_r2, marker='o', color='purple', linewidth=2, label='2025 Stuff+ (intervals)')
    
    plt.xlabel('Pitch Interval (pitches)')
    plt.ylabel('R²')
    plt.title('Predictive Power of Pitching Metrics (Higher R² = Better)')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig('stuff_evaluation_r2.png', dpi=300, bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    main() 