#CHART 8 - Optimized for No Overlap


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
warnings.filterwarnings('ignore')

# ============================================
# CONFIGURATION
# ============================================
DATA_PATH = r'C:\Users\Owner\Desktop\energy advisory project\processed_data'
OUTPUT_PATH = r'C:\Users\Owner\Desktop\energy advisory project\eda_charts'

# ============================================
# LOAD DATA
# ============================================
print("Loading data...")

hourly_df = pd.read_csv(
    os.path.join(DATA_PATH, 'house_1_hourly_features.csv'),
    parse_dates=['datetime'],
    index_col='datetime'
)

# Top 4 appliances
appliance_energy = hourly_df.groupby('appliance')['energy_kwh'].sum().sort_values(ascending=False)
top4 = appliance_energy.head(4).index.tolist()

day_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']  # Short names
hour_labels = [f'{h:02d}' for h in range(24)]                  # 00 to 23

# ============================================
# CREATE HEATMAPS (OPTIMIZED FOR NO OVERLAP)
# ============================================
print("Creating heatmaps...")

# Set style with slightly smaller default font
sns.set_theme(style='white')
plt.rcParams['font.size'] = 8

fig, axes = plt.subplots(2, 2, figsize=(22, 15))
axes = axes.flatten()

for i, appliance in enumerate(top4):
    app_data = hourly_df[hourly_df['appliance'] == appliance]
    app_heatmap = app_data.pivot_table(
        values='energy_kwh',
        index='day_of_week',
        columns='hour',
        aggfunc='mean'
    )
    app_heatmap.index = day_names
    
    # Determine max for consistent color scale within this appliance
    vmax = app_heatmap.max().max() * 1.05
    
    sns.heatmap(
        app_heatmap,
        cmap='YlOrRd',
        annot=True,
        fmt='.2f',               # 2 decimal places
        linewidths=0.5,
        linecolor='white',
        cbar_kws={'label': 'kWh', 'shrink': 0.8},
        annot_kws={'size': 7},    # Small but readable inside cells
        ax=axes[i],
        vmin=0,
        vmax=vmax,
        xticklabels=hour_labels,
        yticklabels=day_names
    )
    
    axes[i].set_title(appliance.replace('_', ' ').title(), 
                      fontsize=10, fontweight='bold', pad=14)
    axes[i].set_xlabel('Hour of Day', fontsize=10)
    axes[i].set_ylabel('Day of Week', fontsize=10)
    axes[i].tick_params(axis='both', labelsize=9)
    
    # Rotate x labels horizontal for better readability
    axes[i].set_xticklabels(axes[i].get_xticklabels(), rotation=0)

plt.suptitle('Appliance Energy Usage Heatmaps (kWh)', 
             fontsize=16, fontweight='bold', y=1.01)

# Adjust spacing to prevent title overlap
plt.tight_layout(pad=3)

# Save
output_file = os.path.join(OUTPUT_PATH, '8_appliance_heatmaps.png')
plt.savefig(output_file, dpi=150, bbox_inches='tight', facecolor='white')
print(f"\n✓ Saved: {output_file}")

plt.show()
