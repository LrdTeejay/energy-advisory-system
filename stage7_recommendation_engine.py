
#STAGE 7: Rule-Based Recommendation Engine (FIXED)
#Converts appliance usage patterns into actionable energy-saving advice.



import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore')

# ============================================
# CONFIGURATION
# ============================================
DATA_PATH = r'C:\Users\Owner\Desktop\energy advisory project\processed_data'
ANOMALY_PATH = r'C:\Users\Owner\Desktop\energy advisory project\anomalies'
PATTERN_PATH = r'C:\Users\Owner\Desktop\energy advisory project\patterns'
OUTPUT_PATH = r'C:\Users\Owner\Desktop\energy advisory project\recommendations'
os.makedirs(OUTPUT_PATH, exist_ok=True)

COST_PER_KWH = 0.34
PEAK_START = 16
PEAK_END = 20
OFF_PEAK_START = 21

# ============================================
# 1. LOAD DATA
# ============================================
print("="*60)
print(" STAGE 7: RULE-BASED RECOMMENDATION ENGINE")
print("="*60)

print("\n[1/3] Loading prepared data...")

hourly_df = pd.read_csv(
    os.path.join(DATA_PATH, 'house_1_hourly_features.csv'),
    parse_dates=['datetime'],
    index_col='datetime'
)

# Try to load anomaly flags (optional)
try:
    anomaly_df = pd.read_csv(
        os.path.join(ANOMALY_PATH, 'anomaly_flags.csv'),
        parse_dates=['datetime'],
        index_col='datetime'
    )
    has_anomalies = True
    print("  v Anomaly data loaded")
except:
    has_anomalies = False
    print("  o Anomaly data not found")

try:
    freq_items = pd.read_csv(os.path.join(PATTERN_PATH, 'frequent_itemsets.csv'))
    has_patterns = True
    print("  v Frequent patterns loaded")
except:
    has_patterns = False
    print("  o Frequent patterns not found")

# ============================================
# 2. DEFINE RULES (same as before)
# ============================================
print("\n[2/3] Defining recommendation rules...")

rules = []

def check_peak_high_energy(row):
    if row['appliance'] in ['washer_dryer', 'dishwasher']:
        if PEAK_START <= row['hour'] <= PEAK_END:
            if row['energy_kwh'] > 0.5:
                return True
    return False

rules.append({
    'name': 'Shift high-energy tasks off peak',
    'condition': check_peak_high_energy,
    'recommendation': "Run the {appliance} outside peak hours (4PM-8PM) to save on electricity costs.",
    'category': 'Peak shifting',
    'saving_formula': lambda row: row['energy_kwh'] * 0.15,
    'severity': 'high'
})

def check_long_entertainment(row):
    if row['appliance'] in ['tv', 'laptop']:
        if row['on_seconds'] > 14400:
            return True
    return False

rules.append({
    'name': 'Reduce extended screen time',
    'condition': check_long_entertainment,
    'recommendation': "The {appliance} was running for over 4 hours. Consider enabling sleep timers or taking breaks to save energy.",
    'category': 'Behavioral',
    'saving_formula': lambda row: (row['on_seconds'] - 10800) / 3600 * 0.1,
    'severity': 'medium'
})

def check_fridge_anomaly(row):
    if row['appliance'] in ['fridge', 'freezer']:
        if row['power_mean'] > 200:
            return True
    return False

rules.append({
    'name': 'Fridge/freezer high power draw',
    'condition': check_fridge_anomaly,
    'recommendation': "The {appliance} is consuming more power than usual. Check door seals, clean coils, and ensure proper ventilation.",
    'category': 'Appliance health',
    'saving_formula': lambda row: (row['power_mean'] - 150) / 1000 * row['on_seconds']/3600 * 0.5,
    'severity': 'high'
})

def check_overnight_on(row):
    if 0 <= row['hour'] <= 5:
        if row['appliance'] not in ['fridge', 'freezer', 'boiler', 'adsl_router']:
            if row['energy_kwh'] > 0.05:
                return True
    return False

rules.append({
    'name': 'Appliance possibly left on overnight',
    'condition': check_overnight_on,
    'recommendation': "The {appliance} was active overnight. Verify if it was intentionally left on or consider using a timer/auto-off plug.",
    'category': 'Standby/Overnight',
    'saving_formula': lambda row: row['energy_kwh'],
    'severity': 'medium'
})

def check_small_appliance_peak(row):
    if row['appliance'] in ['kettle', 'toaster', 'microwave']:
        if PEAK_START <= row['hour'] <= PEAK_END:
            if row['energy_kwh'] > 0.05:
                return True
    return False

rules.append({
    'name': 'Use small appliances outside peak',
    'condition': check_small_appliance_peak,
    'recommendation': "Using the {appliance} during peak time adds to grid strain. If possible, shift this activity to after {OFF_PEAK_START}:00.",
    'category': 'Peak shifting',
    'saving_formula': lambda row: row['energy_kwh'] * 0.1,
    'severity': 'low'
})

def check_standby(row):
    if row['appliance'] in ['tv', 'laptop', 'htpc', 'lcd_office']:
        if row['power_mean'] < 20 and row['on_seconds'] > 3600:
            return True
    return False

rules.append({
    'name': 'Reduce standby power',
    'condition': check_standby,
    'recommendation': "The {appliance} is in low-power mode but still drawing {power_mean:.0f}W. Unplug or switch off at the wall when not in use.",
    'category': 'Standby',
    'saving_formula': lambda row: row['energy_kwh'] * 0.7,
    'severity': 'low'
})

def check_high_power_pair(row):
    high_power = ['washer_dryer', 'dishwasher', 'kettle', 'electric_heater']
    if row['appliance'] in high_power and row['energy_kwh'] > 0.3:
        return True
    return False

rules.append({
    'name': 'Avoid simultaneous high-power devices',
    'condition': check_high_power_pair,
    'recommendation': "High power usage from {appliance}. If other heavy appliances are also on, stagger their use to avoid peak demand charges.",
    'category': 'Peak demand',
    'saving_formula': lambda row: row['energy_kwh'] * 0.1,
    'severity': 'medium'
})

print(f"  Defined {len(rules)} recommendation rules.")

# ============================================
# 3. APPLY RULES
# ============================================
print("\n[3/3] Applying rules to generate personalized advice...")

all_recommendations = []

for index, row in hourly_df.iterrows():
    for rule in rules:
        try:
            if rule['condition'](row):
                saving_kwh = rule['saving_formula'](row)
                saving_cost = saving_kwh * COST_PER_KWH
                rec_text = rule['recommendation'].format(
                    appliance=row['appliance'],
                    power_mean=row['power_mean'],
                    hour=row['hour'],
                    OFF_PEAK_START=OFF_PEAK_START
                )
                all_recommendations.append({
                    'datetime': index,
                    'appliance': row['appliance'],
                    'rule_name': rule['name'],
                    'category': rule['category'],
                    'severity': rule['severity'],
                    'recommendation': rec_text,
                    'potential_saving_kwh': round(saving_kwh, 3),
                    'potential_saving_cost': round(saving_cost, 3)
                })
        except:
            pass

if all_recommendations:
    rec_df = pd.DataFrame(all_recommendations)
    rec_df = rec_df.sort_values('datetime')
else:
    rec_df = pd.DataFrame(columns=['datetime','appliance','rule_name','category','severity','recommendation','potential_saving_kwh','potential_saving_cost'])

print(f"  Generated {len(rec_df)} hourly recommendations.")

# Daily summary
if not rec_df.empty:
    daily_summary = rec_df.groupby([rec_df['datetime'].dt.date, 'category', 'rule_name']).agg(
        count=('recommendation', 'count'),
        total_saving_kwh=('potential_saving_kwh', 'sum'),
        total_saving_cost=('potential_saving_cost', 'sum')
    ).reset_index()
    daily_summary.columns = ['date', 'category', 'rule_name', 'count', 'total_saving_kwh', 'total_saving_cost']
else:
    daily_summary = pd.DataFrame()

# Monthly projection
if not rec_df.empty:
    days_in_data = (rec_df['datetime'].max() - rec_df['datetime'].min()).days
    monthly_factor = 30 / max(days_in_data, 1)
    monthly_saving = rec_df['potential_saving_cost'].sum() * monthly_factor
    print(f"  Estimated monthly saving potential: £{monthly_saving:.2f}")
else:
    monthly_saving = 0

# ============================================
# 4. EXPORT
# ============================================
print("\nSaving recommendation database...")

detail_file = os.path.join(OUTPUT_PATH, 'recommendations_detail.csv')
rec_df.to_csv(detail_file, index=False, encoding='utf-8')
print(f"  v {detail_file}")

daily_file = os.path.join(OUTPUT_PATH, 'recommendations_daily_summary.csv')
daily_summary.to_csv(daily_file, index=False, encoding='utf-8')
print(f"  v {daily_file}")

# Recommendation pattern database
if not rec_df.empty:
    pattern_db = rec_df.groupby('rule_name').agg(
        sample_recommendation=('recommendation', 'first'),
        category=('category', 'first'),
        severity=('severity', 'first'),
        total_occurrences=('recommendation', 'count'),
        total_potential_saving=('potential_saving_cost', 'sum')
    ).reset_index()
    pattern_db.columns = ['Pattern', 'Recommendation', 'Category', 'Severity', 'Occurrences', 'Potential Saving (GBP)']
    pattern_db.to_csv(os.path.join(OUTPUT_PATH, 'recommendation_database.csv'), index=False, encoding='utf-8')
    print("  v recommendation_database.csv")

# ============================================
# 5. DISPLAY TOP ADVICE (FIXED)
# ============================================
print("\n" + "="*60)
print(" TOP 10 PERSONALIZED RECOMMENDATIONS")
print("="*60)

if not rec_df.empty:
    top_recs = rec_df.groupby(['rule_name', 'category']).agg(
        sample_advice=('recommendation', 'first'),
        count=('recommendation', 'count'),
        total_saving=('potential_saving_cost', 'sum')
    ).sort_values('total_saving', ascending=False).head(10)
    
    for idx, ((rule, category), row_data) in enumerate(top_recs.iterrows(), 1):
        print(f"\n{idx}. [{category}] {rule}")
        print(f"   Advice: {row_data['sample_advice']}")
        print(f"   Occurred {row_data['count']} times, potential saving £{row_data['total_saving']:.2f}")
else:
    print("  No recommendations triggered.")

print("\n" + "="*60)
print(" STAGE 7 COMPLETE")
print("="*60)
print(f"Output files in: {OUTPUT_PATH}")
if not rec_df.empty:
    print(f"Monthly saving estimate: £{monthly_saving:.2f}")
