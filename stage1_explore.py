
import pandas as pd
import numpy as np
import os

# ============================================
# CONFIGURATION
# ============================================
DATASET_PATH = r'C:\Users\Owner\Desktop\energy advisory project\data\ukdale'
HOUSE_NUM = 1

print("="*60)
print(" UK-DALE EXPLORATION (Quick Version)")
print("="*60)

# Load labels
house_path = os.path.join(DATASET_PATH, f'house_{HOUSE_NUM}')
labels_path = os.path.join(house_path, 'labels.dat')
labels = {}

with open(labels_path, 'r') as f:
    for line in f:
        parts = line.strip().split()
        if len(parts) >= 2:
            channel = int(parts[0])
            appliance = ' '.join(parts[1:])
            labels[channel] = appliance

print(f"\nAll {len(labels)} appliances in House {HOUSE_NUM}:")
print("-"*40)
for ch, app in labels.items():
    print(f"  Channel {ch:2d}: {app}")

# Load ONLY key appliances (skip many small/unused ones)
KEY_APPLIANCES = {
    2: 'fridge',
    3: 'freezer',
    4: 'washer dryer', 
    5: 'dishwasher',
    6: 'microwave',
    7: 'television',
    8: 'kettle',
    9: 'toaster',
    12: 'laptop computer',
    13: 'electric heater'
}

print("\n" + "="*60)
print(" LOADING KEY APPLIANCES ONLY")
print("="*60)

all_data = {}

for channel_num, appliance_name in KEY_APPLIANCES.items():
    if channel_num not in labels:
        continue
    
    file_path = os.path.join(house_path, f'channel_{channel_num}.dat')
    
    if not os.path.exists(file_path):
        print(f"  ✗ Missing: {appliance_name}")
        continue
    
    print(f"  Loading: {appliance_name}...", end=' ')
    
    df = pd.read_csv(file_path, sep=' ', header=None, 
                     names=['timestamp', 'power'])
    df['datetime'] = pd.to_datetime(df['timestamp'], unit='s')
    df.set_index('datetime', inplace=True)
    
    all_data[appliance_name] = df
    print(f"✓ {len(df):,} readings")

# Quick analysis
print("\n" + "="*60)
print(" QUICK USAGE ANALYSIS")
print("="*60)

for name, df in all_data.items():
    is_on = df['power'] > 5
    energy_kwh = (df.loc[is_on, 'power'].sum() * 6 / 3600) / 1000
    on_pct = (is_on.sum() / len(df)) * 100
    
    print(f"\n{name}:")
    print(f"  Readings: {len(df):,}")
    print(f"  ON%: {on_pct:.1f}%")
    print(f"  Energy: {energy_kwh:.2f} kWh")

print("\n" + "="*60)
print(" STAGE 1 COMPLETE")
print("="*60)
