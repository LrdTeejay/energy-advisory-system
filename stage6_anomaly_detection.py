#STAGE 6: Anomaly Detection (FIXED)

import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import IsolationForest
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

# ============================================
# CONFIGURATION
# ============================================
DATA_PATH = r'C:\Users\Owner\Desktop\energy advisory project\processed_data'
OUTPUT_PATH = r'C:\Users\Owner\Desktop\energy advisory project\anomalies'
os.makedirs(OUTPUT_PATH, exist_ok=True)

CONTAMINATION = 0.05
APPLIANCE_LIST = ['fridge', 'freezer', 'kettle', 'dishwasher', 'tv', 'laptop']

# ============================================
# 1. LOAD HOURLY DATA
# ============================================
print("="*60)
print(" STAGE 6: ANOMALY DETECTION")
print("="*60)

print("\n[1/4] Loading hourly features...")
hourly_df = pd.read_csv(
    os.path.join(DATA_PATH, 'house_1_hourly_features.csv'),
    parse_dates=['datetime'],
    index_col='datetime'
)
print(f"  v {len(hourly_df):,} hours loaded")

# ============================================
# 2. DETECT ANOMALIES PER APPLIANCE
# ============================================
print(f"\n[2/4] Running Isolation Forest on selected appliances...")

all_anomalies = []

for appliance in APPLIANCE_LIST:
    print(f"\n  Processing: {appliance}")
    
    # Filter data for this appliance
    app_data = hourly_df[hourly_df['appliance'] == appliance].copy()
    
    if len(app_data) < 100:
        print(f"    Skipping - too few records")
        continue
    
    # Prepare features, dropping rows with any NaN
    features = app_data[['hour', 'day_of_week', 'energy_kwh', 
                         'power_mean', 'power_max', 'on_seconds']].dropna()
    
    # Ensure we only use the non-null index in app_data
    app_data_clean = app_data.loc[features.index].copy()
    
    # Isolation Forest
    iso_forest = IsolationForest(
        contamination=CONTAMINATION,
        random_state=42,
        n_estimators=100
    )
    
    predictions = iso_forest.fit_predict(features)
    scores = iso_forest.decision_function(features)
    
    # Assign results
    app_data_clean['anomaly'] = predictions
    app_data_clean['anomaly_score'] = scores
    
    n_anomalies = (predictions == -1).sum()
    print(f"    Detected {n_anomalies} anomalies ({n_anomalies/len(features)*100:.1f}%)")
    
    if n_anomalies > 0:
        anomaly_hours = app_data_clean[app_data_clean['anomaly'] == -1]
        peak_hour = anomaly_hours['hour'].mode().values[0]
        print(f"    Most common anomaly hour: {peak_hour}:00")
        weekend_frac = anomaly_hours['is_weekend'].mean() if 'is_weekend' in anomaly_hours else 0
        print(f"    Fraction on weekends: {weekend_frac:.1%}")
        normal_energy = app_data_clean[app_data_clean['anomaly'] == 1]['energy_kwh'].mean()
        anomaly_energy = anomaly_hours['energy_kwh'].mean()
        print(f"    Mean energy: normal={normal_energy:.3f} kWh, anomaly={anomaly_energy:.3f} kWh")
    
    all_anomalies.append(app_data_clean)

# Combine all appliances
if all_anomalies:
    anomaly_df = pd.concat(all_anomalies)
else:
    anomaly_df = hourly_df.copy()
    anomaly_df['anomaly'] = 1

# ============================================
# 3. VISUALIZE ANOMALIES
# ============================================
print(f"\n[3/4] Generating anomaly charts...")

# Chart A: Overview
fig, ax = plt.subplots(figsize=(16, 5))
total_energy = hourly_df.groupby('datetime')['energy_kwh'].sum()
ax.plot(total_energy.index, total_energy.values, color='steelblue', linewidth=0.5, label='Total Energy')

anomaly_hours_all = anomaly_df[anomaly_df['anomaly'] == -1].index.unique()
if len(anomaly_hours_all) > 0:
    ax.scatter(anomaly_hours_all, total_energy.loc[total_energy.index.intersection(anomaly_hours_all)],
               color='red', s=10, alpha=0.6, label='Anomaly')

ax.set_title('Hourly Total Energy Consumption with Anomalies', fontweight='bold')
ax.set_xlabel('Date')
ax.set_ylabel('Total kWh')
ax.legend()
plt.tight_layout()
fig.savefig(os.path.join(OUTPUT_PATH, 'anomalies_overview.png'), dpi=150)
plt.close(fig)
print("  v anomalies_overview.png")

# Chart B: Per-appliance
for appliance in APPLIANCE_LIST:
    app_data = anomaly_df[anomaly_df['appliance'] == appliance]
    if len(app_data) == 0:
        continue
    
    sample_start = app_data.index.min()
    sample_end = sample_start + pd.Timedelta(days=7)
    sample = app_data[(app_data.index >= sample_start) & (app_data.index <= sample_end)]
    if len(sample) < 10:
        sample = app_data.iloc[:168]
    
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(sample.index, sample['energy_kwh'], color='gray', alpha=0.7, linewidth=0.8)
    anom_points = sample[sample['anomaly'] == -1]
    if len(anom_points) > 0:
        ax.scatter(anom_points.index, anom_points['energy_kwh'],
                   color='red', s=30, zorder=5, label='Anomaly')
    ax.set_title(f'{appliance.title()} - Energy with Anomalies (Sample)', fontweight='bold')
    ax.set_xlabel('Date')
    ax.set_ylabel('Energy (kWh)')
    ax.legend()
    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_PATH, f'anomaly_{appliance}.png'), dpi=150)
    plt.close(fig)
print("  v Per-appliance anomaly charts saved")

# ============================================
# 4. INTERPRET & EXPORT
# ============================================
print(f"\n[4/4] Interpreting anomalies...")

print("\n  Top Anomaly Insights:")
print("-"*50)

for appliance in APPLIANCE_LIST:
    app_anom = anomaly_df[(anomaly_df['appliance'] == appliance) & (anomaly_df['anomaly'] == -1)]
    app_all = anomaly_df[anomaly_df['appliance'] == appliance]
    if len(app_anom) == 0:
        continue
    
    avg_hour_anom = app_anom['hour'].mean()
    avg_hour_normal = app_all[app_all['anomaly'] == 1]['hour'].mean()
    night_anom = app_anom[app_anom['hour'].between(0,5)]['energy_kwh'].mean()
    day_anom = app_anom[~app_anom['hour'].between(0,5)]['energy_kwh'].mean()
    
    print(f"  {appliance}:")
    print(f"    Avg anomaly hour: {avg_hour_anom:.1f} (normal: {avg_hour_normal:.1f})")
    print(f"    Night anomaly avg energy: {night_anom:.3f} kWh, Day: {day_anom:.3f} kWh")
    
    overnight_high = app_anom[(app_anom['hour'].between(0,5)) & (app_anom['energy_kwh'] > 0.1)]
    if len(overnight_high) > 0:
        print(f"    ALERT: {len(overnight_high)} overnight high-usage hours")
    
    weekend_anom = app_anom[app_anom['is_weekend'] == 1] if 'is_weekend' in app_anom else pd.DataFrame()
    if not weekend_anom.empty:
        print(f"    Weekend anomaly avg energy: {weekend_anom['energy_kwh'].mean():.3f} kWh")

# Save
anomaly_file = os.path.join(OUTPUT_PATH, 'anomaly_flags.csv')
anomaly_df.to_csv(anomaly_file, encoding='utf-8')
print(f"\n  v Full anomaly data saved to {anomaly_file}")

# Summary
summary = anomaly_df.groupby('appliance')['anomaly'].value_counts().unstack().fillna(0)
if -1 not in summary.columns:
    summary[-1] = 0
summary.columns = ['Normal', 'Anomaly']
summary['Anomaly %'] = summary['Anomaly'] / (summary['Normal'] + summary['Anomaly']) * 100
print("\n  Anomaly Counts per Appliance:")
print(summary.to_string())

print("\n" + "="*60)
print(" STAGE 6 COMPLETE")
print("="*60)
