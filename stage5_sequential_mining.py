
#STAGE 5: Sequential Pattern Mining (Encoding-Safe)


import pandas as pd
import numpy as np
import os
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

# ============================================
# CONFIGURATION
# ============================================
DATA_PATH = r'C:\Users\Owner\Desktop\energy advisory project\processed_data'
OUTPUT_PATH = r'C:\Users\Owner\Desktop\energy advisory project\patterns'
os.makedirs(OUTPUT_PATH, exist_ok=True)

ENERGY_THRESHOLD = 0.01
MIN_SUPPORT = 0.03
MAX_LENGTH = 4
TOP_K = 20

# ============================================
# 1. BUILD DAILY SEQUENCES
# ============================================
print("="*60)
print(" STAGE 5: SEQUENTIAL PATTERN MINING (Custom)")
print("="*60)

print("\n[1/3] Loading & building daily sequences...")

hourly_df = pd.read_csv(
    os.path.join(DATA_PATH, 'house_1_hourly_features.csv'),
    parse_dates=['datetime'],
    index_col='datetime'
)

binary = hourly_df.pivot_table(
    values='energy_kwh',
    index='datetime',
    columns='appliance',
    aggfunc='sum'
).fillna(0) > ENERGY_THRESHOLD

print(f"  Binary matrix: {binary.shape[0]} hours x {binary.shape[1]} appliances")

def day_to_sequence(day_df):
    seq = []
    for hour, row in day_df.iterrows():
        for app in binary.columns:
            if row[app]:
                seq.append(app)
                break
    compressed = []
    prev = None
    for app in seq:
        if app != prev:
            compressed.append(app)
            prev = app
    return compressed

daily_sequences = []
for date, day_data in binary.groupby(binary.index.date):
    seq = day_to_sequence(day_data)
    if len(seq) >= 2:
        daily_sequences.append(seq)

num_days = len(daily_sequences)
print(f"  Total days with sequences: {num_days}")

if daily_sequences:
    print(f"\n  Sample day sequence: {' -> '.join(daily_sequences[0])}")

# ============================================
# 2. MINE SUBSEQUENCES
# ============================================
print(f"\n[2/3] Mining subsequences (min_support={MIN_SUPPORT})...")

pattern_counts = defaultdict(int)

for day_seq in daily_sequences:
    seen_today = set()
    n = len(day_seq)
    for length in range(2, min(MAX_LENGTH+1, n+1)):
        for i in range(n - length + 1):
            subseq = tuple(day_seq[i:i+length])
            if subseq not in seen_today:
                seen_today.add(subseq)
    for subseq in seen_today:
        pattern_counts[subseq] += 1

min_abs_support = MIN_SUPPORT * num_days
frequent = {k: v for k, v in pattern_counts.items() if v >= min_abs_support}

sorted_patterns = sorted(frequent.items(),
                         key=lambda x: (x[1], len(x[0])),
                         reverse=True)

print(f"  Found {len(sorted_patterns)} frequent subsequences")

# ============================================
# 3. DISPLAY & SAVE (UTF-8 safe)
# ============================================
print(f"\n[3/3] Top {TOP_K} Sequential Patterns:")
print("-"*70)

results = []
for pattern_tuple, count in sorted_patterns[:TOP_K]:
    desc = ' -> '.join(pattern_tuple)   # ASCII arrow
    rel_support = count / num_days
    print(f"  {desc:50s} | {count:3d} days ({rel_support:.1%})")
    results.append((desc, count, rel_support))

# Save all patterns (UTF-8 encoding explicitly)
patterns_file = os.path.join(OUTPUT_PATH, 'sequential_patterns.csv')
with open(patterns_file, 'w', encoding='utf-8') as f:
    f.write("pattern,absolute_support,relative_support,length\n")
    for pattern_tuple, count in sorted_patterns:
        desc = ' -> '.join(pattern_tuple)
        length = len(pattern_tuple)
        rel_support = count / num_days
        f.write(f'"{desc}",{count},{rel_support:.4f},{length}\n')
print(f"\n  v Saved {len(sorted_patterns)} patterns to {patterns_file}")

# ============================================
# 4. INSIGHTS
# ============================================
print("\n" + "="*60)
print(" ROUTINE INSIGHTS")
print("="*60)

morning_apps = {'kettle', 'toaster', 'microwave', 'tv', 'coffee_machine'}
evening_apps = {'tv', 'laptop', 'electric_heater', 'htpc', 'livingroom_s_lamp'}
kitchen_apps = {'kettle', 'toaster', 'microwave', 'dishwasher', 'fridge', 'coffee_machine'}

print("\nPotential Daily Routines:")
for desc, count, rel_support in results[:15]:
    apps = set(desc.split(' -> '))
    if apps & morning_apps:
        tod = "Morning"
    elif apps & evening_apps:
        tod = "Evening"
    else:
        tod = "Any time"
    if apps & kitchen_apps:
        location = "Kitchen"
    else:
        location = "Living"
    print(f"  [{tod}] [{location:8s}] {desc} ({rel_support:.1%})")

print("\n" + "="*60)
print(" STAGE 5 COMPLETE")
print("="*60)
