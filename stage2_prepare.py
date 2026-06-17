#STAGE 2: Data Preparation & Feature Engineering
#Cleans data → Resamples → Creates features


import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore')

# ============================================
# CONFIGURATION
# ============================================
DATASET_PATH = r'C:\Users\Owner\Desktop\energy advisory project\data\ukdale'
OUTPUT_PATH = r'C:\Users\Owner\Desktop\energy advisory project\processed_data'
HOUSE_NUM = 1

# Create output folder if it doesn't exist
os.makedirs(OUTPUT_PATH, exist_ok=True)

# Key appliances to process (from Stage 1)
APPLIANCES_TO_PROCESS = {
    2: 'fridge',
    3: 'freezer',
    4: 'washer_dryer',
    5: 'dishwasher',
    6: 'microwave',
    7: 'tv',
    8: 'kettle',
    9: 'toaster',
    12: 'laptop',
    13: 'electric_heater'
}

# ============================================
# PART 1: LOAD & CLEAN
# ============================================
print("="*60)
print(" STAGE 2: DATA PREPARATION")
print("="*60)

def load_and_clean_channel(channel_num, appliance_name):
    """
    Load a channel file and clean it.
    """
    file_path = os.path.join(
        DATASET_PATH, 
        f'house_{HOUSE_NUM}', 
        f'channel_{channel_num}.dat'
    )
    
    print(f"\n  Processing: {appliance_name}...")
    
    # Load raw data
    df = pd.read_csv(file_path, sep=' ', header=None, 
                     names=['timestamp', 'power'])
    
    original_size = len(df)
    print(f"    Raw readings: {original_size:,}")
    
    # Convert timestamp to datetime
    df['datetime'] = pd.to_datetime(df['timestamp'], unit='s')
    df.set_index('datetime', inplace=True)
    df.drop('timestamp', axis=1, inplace=True)
    
    # CLEANING STEPS
    
    # 1. Remove NaN values
    df = df.dropna()
    
    # 2. Remove negative power values (measurement errors)
    df = df[df['power'] >= 0]
    
    # 3. Remove unrealistic spikes (>3000W for most appliances)
    if appliance_name not in ['kettle', 'electric_heater', 'washer_dryer']:
        df = df[df['power'] <= 3000]
    
    # 4. Remove zero values if appliance is never meant to be zero
    # (Keep zeros - they indicate OFF state, useful for analysis)
    
    removed = original_size - len(df)
    print(f"    Removed: {removed:,} invalid readings ({removed/original_size*100:.1f}%)")
    print(f"    Clean readings: {len(df):,}")
    
    return df

# ============================================
# PART 2: RESAMPLING
# ============================================
print("\n" + "="*60)
print(" RESAMPLING DATA")
print("="*60)

def resample_to_hourly(df, appliance_name):
    """
    Resample 6-second data to hourly aggregations.
    """
    # Mean power per hour
    hourly = df.resample('h').agg({
        'power': ['mean', 'max', 'min', 'std']
    })
    hourly.columns = ['power_mean', 'power_max', 'power_min', 'power_std']
    
    # Duration: how many seconds the appliance was ON
    # An appliance is ON if power > 5 Watts
    is_on = (df['power'] > 5).astype(int)
    hourly['on_seconds'] = is_on.resample('h').sum() * 6  # 6-second intervals
    
    # Energy consumption in kWh
    # E(kWh) = sum(P × Δt) / 1000, where Δt = 6/3600 hours
    hourly['energy_kwh'] = df['power'].resample('h').sum() * (6/3600) / 1000
    
    # Appliance label
    hourly['appliance'] = appliance_name
    
    return hourly

def resample_to_daily(df, appliance_name):
    """
    Resample 6-second data to daily aggregations.
    """
    daily = df.resample('D').agg({
        'power': ['mean', 'max', 'min', 'std']
    })
    daily.columns = ['power_mean', 'power_max', 'power_min', 'power_std']
    
    # Daily ON time and energy
    is_on = (df['power'] > 5).astype(int)
    daily['on_minutes'] = is_on.resample('D').sum() * 6 / 60  # Convert to minutes
    daily['energy_kwh'] = df['power'].resample('D').sum() * (6/3600) / 1000
    
    # Count number of usage events (ON→OFF→ON cycles)
    is_on_series = (df['power'] > 5).astype(int)
    state_changes = is_on_series.diff().fillna(0)
    daily['usage_events'] = (state_changes == 1).resample('D').sum()
    
    daily['appliance'] = appliance_name
    
    return daily

# ============================================
# PART 3: PROCESS ALL APPLIANCES
# ============================================
print("\n[Step 1/3] Loading and cleaning data...")

all_hourly = []
all_daily = []

for channel_num, appliance_name in APPLIANCES_TO_PROCESS.items():
    try:
        # Load & clean
        df_clean = load_and_clean_channel(channel_num, appliance_name)
        
        # Resample
        hourly = resample_to_hourly(df_clean, appliance_name)
        daily = resample_to_daily(df_clean, appliance_name)
        
        all_hourly.append(hourly)
        all_daily.append(daily)
        
        print(f"    ✓ Hourly shape: {hourly.shape}, Daily shape: {daily.shape}")
        
    except FileNotFoundError:
        print(f"    ✗ File not found for {appliance_name}, skipping...")

# Combine all appliances
print("\n[Step 2/3] Combining all appliances...")
hourly_df = pd.concat(all_hourly)
daily_df = pd.concat(all_daily)

print(f"  Combined hourly: {hourly_df.shape[0]:,} rows × {hourly_df.shape[1]} columns")
print(f"  Combined daily:  {daily_df.shape[0]:,} rows × {daily_df.shape[1]} columns")

# ============================================
# PART 4: FEATURE ENGINEERING
# ============================================
print("\n" + "="*60)
print(" FEATURE ENGINEERING")
print("="*60)

def add_temporal_features(df, freq='hourly'):
    """
    Add time-based features to the dataset.
    """
    df = df.reset_index()
    
    # Basic temporal features
    df['hour'] = df['datetime'].dt.hour
    df['day'] = df['datetime'].dt.day
    df['month'] = df['datetime'].dt.month
    df['year'] = df['datetime'].dt.year
    df['day_of_week'] = df['datetime'].dt.dayofweek  # 0=Monday, 6=Sunday
    df['day_name'] = df['datetime'].dt.day_name()
    df['month_name'] = df['datetime'].dt.month_name()
    
    # Binary features
    df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
    df['is_working_hour'] = df['hour'].between(9, 17).astype(int)
    
    # Time of day category
    conditions = [
        df['hour'].between(0, 5),
        df['hour'].between(6, 11),
        df['hour'].between(12, 17),
        df['hour'].between(18, 23)
    ]
    choices = ['Night', 'Morning', 'Afternoon', 'Evening']
    df['time_of_day'] = np.select(conditions, choices, default='Unknown')
    
    # Season
    season_map = {
        12: 'Winter', 1: 'Winter', 2: 'Winter',
        3: 'Spring', 4: 'Spring', 5: 'Spring',
        6: 'Summer', 7: 'Summer', 8: 'Summer',
        9: 'Autumn', 10: 'Autumn', 11: 'Autumn'
    }
    df['season'] = df['month'].map(season_map)
    
    # Set index back
    df.set_index('datetime', inplace=True)
    
    return df

print("\nAdding temporal features...")

# Add features to hourly data
hourly_df = add_temporal_features(hourly_df, 'hourly')
print(f"  Hourly features: {hourly_df.shape[1]} columns")

# Add features to daily data
daily_df = add_temporal_features(daily_df, 'daily')
print(f"  Daily features:  {daily_df.shape[1]} columns")

# ============================================
# PART 5: SUMMARY STATISTICS
# ============================================
print("\n" + "="*60)
print(" DATASET SUMMARIES")
print("="*60)

print(f"\nHourly Dataset:")
print(f"  Date range: {hourly_df.index.min()} to {hourly_df.index.max()}")
print(f"  Appliances: {hourly_df['appliance'].nunique()}")
print(f"  Total rows: {len(hourly_df):,}")
print(f"  Missing values: {hourly_df.isnull().sum().sum()}")

print(f"\nDaily Dataset:")
print(f"  Date range: {daily_df.index.min()} to {daily_df.index.max()}")
print(f"  Appliances: {daily_df['appliance'].nunique()}")
print(f"  Total rows: {len(daily_df):,}")
print(f"  Missing values: {daily_df.isnull().sum().sum()}")

# Energy summary by appliance
print(f"\nTop Energy Consumers (Total kWh):")
energy_summary = hourly_df.groupby('appliance')['energy_kwh'].sum().sort_values(ascending=False)
for app, energy in energy_summary.items():
    print(f"  {app:20s}: {energy:10.2f} kWh")

# Sample data preview
print(f"\nHourly Data Sample (first 5 rows):")
print(hourly_df.head())

print(f"\nDaily Data Sample (first 5 rows):")
print(daily_df.head())

# ============================================
# PART 6: EXPORT DATASETS
# ============================================
print("\n" + "="*60)
print(" EXPORTING DATASETS")
print("="*60)

# Save to CSV
hourly_file = os.path.join(OUTPUT_PATH, 'house_1_hourly_features.csv')
daily_file = os.path.join(OUTPUT_PATH, 'house_1_daily_features.csv')

hourly_df.to_csv(hourly_file)
daily_df.to_csv(daily_file)

# Get file sizes
hourly_size = os.path.getsize(hourly_file) / (1024*1024)
daily_size = os.path.getsize(daily_file) / (1024*1024)

print(f"  ✓ {hourly_file}")
print(f"    Size: {hourly_size:.1f} MB")
print(f"  ✓ {daily_file}")
print(f"    Size: {daily_size:.1f} MB")

# Save column descriptions
columns_doc = os.path.join(OUTPUT_PATH, 'feature_descriptions.txt')
with open(columns_doc, 'w') as f:
    f.write("FEATURE DESCRIPTIONS\n")
    f.write("="*50 + "\n\n")
    f.write("HOURLY & DAILY FEATURES:\n")
    f.write("  power_mean     - Average power in Watts\n")
    f.write("  power_max      - Maximum power in Watts\n")
    f.write("  power_min      - Minimum power in Watts\n")
    f.write("  power_std      - Standard deviation of power\n")
    f.write("  on_seconds     - Seconds appliance was ON (hourly)\n")
    f.write("  on_minutes     - Minutes appliance was ON (daily)\n")
    f.write("  energy_kwh     - Energy consumed in kWh\n")
    f.write("  usage_events   - Number of ON/OFF cycles (daily)\n")
    f.write("  appliance      - Appliance name\n")
    f.write("  hour           - Hour of day (0-23)\n")
    f.write("  day            - Day of month (1-31)\n")
    f.write("  month          - Month (1-12)\n")
    f.write("  year           - Year\n")
    f.write("  day_of_week    - Day of week (0=Mon, 6=Sun)\n")
    f.write("  day_name       - Day name (Monday, etc.)\n")
    f.write("  month_name     - Month name (January, etc.)\n")
    f.write("  is_weekend     - 1 if weekend, 0 if weekday\n")
    f.write("  is_working_hour - 1 if 9-5, 0 otherwise\n")
    f.write("  time_of_day    - Night/Morning/Afternoon/Evening\n")
    f.write("  season         - Spring/Summer/Autumn/Winter\n")

print(f"  ✓ {columns_doc}")

# ============================================
# PART 7: FINAL SUMMARY
# ============================================
print("\n" + "="*60)
print(" STAGE 2 COMPLETE")
print("="*60)
print(f"""
Summary:
  ✓ Data loaded & cleaned
  ✓ 6-second → Hourly resampling
  ✓ 6-second → Daily resampling
  ✓ Temporal features added
  ✓ Datasets exported to: {OUTPUT_PATH}

Files created:
  • house_1_hourly_features.csv
  • house_1_daily_features.csv
  • feature_descriptions.txt

Features generated: {hourly_df.shape[1]} columns
  • Power statistics (mean, max, min, std)
  • Energy consumption (kWh)
  • Usage duration
  • Time features (hour, day, month, season)
  • Binary flags (weekend, working hours)
  • Categories (time of day, day name)

Ready for Stage 3: Model Building
""")
