#STAGE 3: Exploratory Data Analysis (EDA)
#Appliance rankings, peak hours, heatmaps, trends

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

os.makedirs(OUTPUT_PATH, exist_ok=True)

# Set style for all charts
plt.style.use('ggplot')
sns.set_palette("Set2")

# ============================================
# LOAD DATA
# ============================================
print("="*60)
print(" STAGE 3: EXPLORATORY DATA ANALYSIS")
print("="*60)

print("\n[1/8] Loading prepared datasets...")

hourly_df = pd.read_csv(
    os.path.join(DATA_PATH, 'house_1_hourly_features.csv'),
    parse_dates=['datetime'],
    index_col='datetime'
)

daily_df = pd.read_csv(
    os.path.join(DATA_PATH, 'house_1_daily_features.csv'),
    parse_dates=['datetime'],
    index_col='datetime'
)

print(f"  ✓ Hourly data: {len(hourly_df):,} rows")
print(f"  ✓ Daily data:  {len(daily_df):,} rows")
print(f"  Date range: {daily_df.index.min().date()} to {daily_df.index.max().date()}")

# ============================================
# 1. APPLIANCE RANKING - Top Energy Consumers
# ============================================
print("\n" + "="*60)
print(" [2/8] APPLIANCE RANKING")
print("="*60)

# Total energy per appliance
appliance_energy = hourly_df.groupby('appliance')['energy_kwh'].sum().sort_values(ascending=False)

# Daily average energy per appliance
appliance_daily_avg = daily_df.groupby('appliance')['energy_kwh'].mean().sort_values(ascending=False)

print("\nTop 10 Energy Consumers (Total kWh):")
print("-"*50)
for i, (app, energy) in enumerate(appliance_energy.head(10).items(), 1):
    daily_avg = energy / len(daily_df['appliance'].unique()) / (len(daily_df) / len(daily_df['appliance'].unique())) * 30
    monthly_avg = appliance_daily_avg[app] * 30
    print(f"  {i:2d}. {app:20s}: {energy:10.2f} kWh total | {monthly_avg:6.2f} kWh/month")

# Bar Chart: Total Energy by Appliance
fig, ax = plt.subplots(figsize=(12, 6))
bars = appliance_energy.head(10).plot(kind='bar', ax=ax, color='steelblue', edgecolor='white')
ax.set_title('Top 10 Energy Consuming Appliances', fontsize=16, fontweight='bold')
ax.set_ylabel('Total Energy (kWh)', fontsize=12)
ax.set_xlabel('Appliance', fontsize=12)
ax.tick_params(axis='x', rotation=45)

# Add value labels on bars
for bar, value in zip(bars.patches, appliance_energy.head(10)):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10, 
            f'{value:.0f}', ha='center', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_PATH, '1_appliance_ranking.png'), dpi=150)
plt.show()
print("  ✓ Saved: 1_appliance_ranking.png")

# ============================================
# 2. PEAK HOURS ANALYSIS
# ============================================
print("\n" + "="*60)
print(" [3/8] PEAK HOURS ANALYSIS")
print("="*60)

# Average energy by hour (all appliances combined)
hourly_energy = hourly_df.groupby('hour')['energy_kwh'].mean()

# Find peak hours
peak_threshold = hourly_energy.mean() + hourly_energy.std()
peak_hours = hourly_energy[hourly_energy > peak_threshold].index.tolist()

print(f"\nAverage hourly energy consumption:")
print(f"  Mean: {hourly_energy.mean():.4f} kWh")
print(f"  Peak threshold: {peak_threshold:.4f} kWh")
print(f"  Peak hours: {peak_hours}")

print(f"\nHourly Breakdown:")
for hour in sorted(hourly_energy.index):
    energy = hourly_energy[hour]
    marker = " ★ PEAK" if hour in peak_hours else ""
    bar = "█" * int(energy * 100)
    print(f"  {hour:02d}:00 | {energy:.4f} kWh | {bar}{marker}")

# Bar Chart: Average Energy by Hour
fig, ax = plt.subplots(figsize=(14, 6))
colors = ['#e74c3c' if h in peak_hours else '#3498db' for h in range(24)]
bars = ax.bar(range(24), hourly_energy, color=colors, edgecolor='white')

ax.set_title('Average Energy Consumption by Hour of Day', fontsize=16, fontweight='bold')
ax.set_xlabel('Hour of Day', fontsize=12)
ax.set_ylabel('Average Energy (kWh)', fontsize=12)
ax.set_xticks(range(24))
ax.set_xticklabels([f'{h:02d}:00' for h in range(24)], rotation=45)

# Legend
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor='#e74c3c', label='Peak Hours'),
                   Patch(facecolor='#3498db', label='Off-Peak Hours')]
ax.legend(handles=legend_elements, loc='upper left')

ax.axhline(y=peak_threshold, color='red', linestyle='--', alpha=0.5, label='Peak Threshold')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_PATH, '2_peak_hours.png'), dpi=150)
plt.show()
print("  ✓ Saved: 2_peak_hours.png")

# ============================================
# 3. PEAK HOURS BY APPLIANCE
# ============================================
print("\n" + "="*60)
print(" [4/8] PEAK HOURS BY APPLIANCE")
print("="*60)

# Top 5 appliances
top5 = appliance_energy.head(5).index.tolist()

fig, axes = plt.subplots(5, 1, figsize=(14, 18))

for i, appliance in enumerate(top5):
    app_data = hourly_df[hourly_df['appliance'] == appliance]
    hourly_avg = app_data.groupby('hour')['energy_kwh'].mean()
    
    axes[i].bar(range(24), hourly_avg, color='steelblue', edgecolor='white')
    axes[i].set_title(f'{appliance} - Average Energy by Hour', fontsize=12, fontweight='bold')
    axes[i].set_ylabel('kWh')
    axes[i].set_xticks(range(24))
    
    # Find peak for this appliance
    peak_hour = hourly_avg.idxmax()
    axes[i].axvline(x=peak_hour, color='red', linestyle='--', alpha=0.7)
    axes[i].text(peak_hour + 0.5, hourly_avg.max() * 0.9, 
                f'Peak: {int(peak_hour)}:00', fontsize=9, color='red')

axes[-1].set_xlabel('Hour of Day')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_PATH, '3_peak_hours_by_appliance.png'), dpi=150)
plt.show()
print("  ✓ Saved: 3_peak_hours_by_appliance.png")

# ============================================
# 4. ENERGY USAGE HEATMAPS
# ============================================
print("\n" + "="*60)
print(" [5/8] USAGE HEATMAPS")
print("="*60)

# Create pivot tables for heatmaps
# Hour of Day vs Day of Week (all appliances total)
heatmap_data = hourly_df.pivot_table(
    values='energy_kwh',
    index='day_of_week',
    columns='hour',
    aggfunc='mean'
)

# Map day numbers to names
day_names = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
heatmap_data.index = [day_names[d] for d in heatmap_data.index]

# Heatmap: Hour vs Day of Week
fig, ax = plt.subplots(figsize=(16, 6))
sns.heatmap(heatmap_data, cmap='YlOrRd', annot=True, fmt='.2f', 
            linewidths=0.5, cbar_kws={'label': 'Average kWh'}, ax=ax)
ax.set_title('Energy Usage Heatmap: Hour of Day vs Day of Week', fontsize=16, fontweight='bold')
ax.set_xlabel('Hour of Day', fontsize=12)
ax.set_ylabel('Day of Week', fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_PATH, '4_heatmap_hour_vs_day.png'), dpi=150)
plt.show()
print("  ✓ Saved: 4_heatmap_hour_vs_day.png")

# Heatmap: Month vs Hour
heatmap_month = hourly_df.pivot_table(
    values='energy_kwh',
    index='month',
    columns='hour',
    aggfunc='mean'
)

month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
               'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
heatmap_month.index = [month_names[m-1] for m in heatmap_month.index]

fig, ax = plt.subplots(figsize=(16, 6))
sns.heatmap(heatmap_month, cmap='YlOrRd', annot=True, fmt='.2f',
            linewidths=0.5, cbar_kws={'label': 'Average kWh'}, ax=ax)
ax.set_title('Energy Usage Heatmap: Hour of Day vs Month', fontsize=16, fontweight='bold')
ax.set_xlabel('Hour of Day', fontsize=12)
ax.set_ylabel('Month', fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_PATH, '5_heatmap_hour_vs_month.png'), dpi=150)
plt.show()
print("  ✓ Saved: 5_heatmap_hour_vs_month.png")

# ============================================
# 5. WEEKLY TRENDS
# ============================================
print("\n" + "="*60)
print(" [6/8] WEEKLY TRENDS")
print("="*60)

# Average energy by day of week
weekly_energy = daily_df.groupby('day_of_week')['energy_kwh'].mean()
weekly_energy.index = [day_names[d] for d in weekly_energy.index]

print("\nAverage Daily Energy by Day of Week:")
for day, energy in weekly_energy.items():
    bar = "█" * int(energy * 10)
    print(f"  {day:10s}: {energy:.4f} kWh | {bar}")

# Weekend vs Weekday
weekday_avg = daily_df[daily_df['is_weekend'] == 0]['energy_kwh'].mean()
weekend_avg = daily_df[daily_df['is_weekend'] == 1]['energy_kwh'].mean()

print(f"\n  Weekday average: {weekday_avg:.4f} kWh/day")
print(f"  Weekend average: {weekend_avg:.4f} kWh/day")
print(f"  Difference: {((weekend_avg - weekday_avg)/weekday_avg)*100:.1f}%")

# Bar Chart: Weekly Pattern
fig, ax = plt.subplots(figsize=(10, 6))
colors = ['#3498db' if i < 5 else '#e74c3c' for i in range(7)]
bars = ax.bar(weekly_energy.index, weekly_energy.values, color=colors, edgecolor='white')

for bar, value in zip(bars, weekly_energy.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
            f'{value:.3f}', ha='center', fontsize=10)

ax.set_title('Average Daily Energy Consumption by Day of Week', fontsize=14, fontweight='bold')
ax.set_ylabel('Average Energy (kWh)', fontsize=12)
ax.set_xlabel('Day of Week', fontsize=12)
ax.axhline(y=weekday_avg, color='blue', linestyle='--', alpha=0.5, label=f'Weekday Avg: {weekday_avg:.3f}')
ax.axhline(y=weekend_avg, color='red', linestyle='--', alpha=0.5, label=f'Weekend Avg: {weekend_avg:.3f}')
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_PATH, '6_weekly_trends.png'), dpi=150)
plt.show()
print("  ✓ Saved: 6_weekly_trends.png")

# ============================================
# 6. SEASONAL TRENDS
# ============================================
print("\n" + "="*60)
print(" [7/8] SEASONAL TRENDS")
print("="*60)

# Average energy by season
season_order = ['Spring', 'Summer', 'Autumn', 'Winter']
seasonal_energy = daily_df.groupby('season')['energy_kwh'].mean()
seasonal_energy = seasonal_energy.reindex(season_order)

print("\nAverage Daily Energy by Season:")
for season, energy in seasonal_energy.items():
    bar = "█" * int(energy * 10)
    print(f"  {season:8s}: {energy:.4f} kWh | {bar}")

# Monthly trend
monthly_energy = daily_df.groupby('month')['energy_kwh'].mean()
monthly_energy.index = [month_names[m-1] for m in monthly_energy.index]

# Bar Chart: Seasonal
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

season_colors = ['#27ae60', '#e74c3c', '#f39c12', '#3498db']
axes[0].bar(seasonal_energy.index, seasonal_energy.values, color=season_colors, edgecolor='white')
axes[0].set_title('Average Energy by Season', fontsize=14, fontweight='bold')
axes[0].set_ylabel('Average Daily Energy (kWh)')
axes[0].tick_params(axis='x', rotation=45)

# Line Chart: Monthly
axes[1].plot(monthly_energy.index, monthly_energy.values, marker='o', 
             color='steelblue', linewidth=2, markersize=8)
axes[1].fill_between(range(len(monthly_energy)), monthly_energy.values, alpha=0.3)
axes[1].set_title('Average Daily Energy by Month', fontsize=14, fontweight='bold')
axes[1].set_ylabel('Average Daily Energy (kWh)')
axes[1].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_PATH, '7_seasonal_trends.png'), dpi=150)
plt.show()
print("  ✓ Saved: 7_seasonal_trends.png")

# ============================================
# 7. APPLIANCE-SPECIFIC HEATMAPS (Top 4 appliances)
# ============================================
print("\n" + "="*60)
print(" [8/8] APPLIANCE-SPECIFIC HEATMAPS")
print("="*60)

top4 = appliance_energy.head(4).index.tolist()

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
axes = axes.flatten()

for i, appliance in enumerate(top4):
    app_data = hourly_df[hourly_df['appliance'] == appliance]
    app_heatmap = app_data.pivot_table(
        values='energy_kwh',
        index='day_of_week',
        columns='hour',
        aggfunc='mean'
    )
    app_heatmap.index = [day_names[d][:3] for d in app_heatmap.index]
    
    sns.heatmap(app_heatmap, cmap='YlOrRd', annot=True, fmt='.2f',
                linewidths=0.3, cbar_kws={'label': 'kWh'}, ax=axes[i])
    axes[i].set_title(f'{appliance.title()} - Usage Pattern', fontsize=12, fontweight='bold')
    axes[i].set_xlabel('Hour of Day')
    axes[i].set_ylabel('Day of Week')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_PATH, '8_appliance_heatmaps.png'), dpi=150)
plt.show()
print("  ✓ Saved: 8_appliance_heatmaps.png")

# ============================================
# FINAL SUMMARY
# ============================================
print("\n" + "="*60)
print(" STAGE 3 COMPLETE - EDA SUMMARY")
print("="*60)

print(f"""
Key Findings:
  1. Top Consumer: {appliance_energy.index[0]} ({appliance_energy.iloc[0]:.0f} kWh)
  2. Peak Hours: {peak_hours} (average {peak_threshold:.3f} kWh)
  3. Highest Day: {weekly_energy.idxmax()} ({weekly_energy.max():.3f} kWh)
  4. Highest Season: {seasonal_energy.idxmax()} ({seasonal_energy.max():.3f} kWh/day)
  5. Weekend vs Weekday: {((weekend_avg - weekday_avg)/weekday_avg)*100:+.1f}%

Charts saved to: {OUTPUT_PATH}
  • 1_appliance_ranking.png
  • 2_peak_hours.png
  • 3_peak_hours_by_appliance.png
  • 4_heatmap_hour_vs_day.png
  • 5_heatmap_hour_vs_month.png
  • 6_weekly_trends.png
  • 7_seasonal_trends.png
  • 8_appliance_heatmaps.png

Ready for Stage 4: What's next in your plan?
""")
