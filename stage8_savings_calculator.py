
#STAGE 8: Savings & Carbon Calculator (Nigerian Naira)
#Estimates cost savings (₦) and carbon reduction (kg CO₂) from recommendations


import pandas as pd
import numpy as np
import os
import json
import warnings
warnings.filterwarnings('ignore')

# ============================================
# CONFIGURATION
# ============================================
RECOMMENDATIONS_FILE = r'C:\Users\Owner\Desktop\energy advisory project\recommendations\recommendations_detail.csv'
OUTPUT_PATH = r'C:\Users\Owner\Desktop\energy advisory project\savings'
os.makedirs(OUTPUT_PATH, exist_ok=True)

# NIGERIA-SPECIFIC CONSTANTS
TARIFF_PER_KWH = 30.0         # ₦ per kWh (typical Band A tariff ≈ ₦30/kWh; adjust for your location)
EMISSION_FACTOR = 0.5         # kg CO₂ per kWh (Nigeria grid average; mainly gas thermal)
DAYS_IN_MONTH = 30
CURRENCY_SYMBOL = "₦"

# ============================================
# 1. LOAD RECOMMENDATIONS
# ============================================
print("="*60)
print(" STAGE 8: SAVINGS & CARBON CALCULATOR (NAIRA)")
print("="*60)

print("\n[1/3] Loading recommendations...")

try:
    rec_df = pd.read_csv(
        RECOMMENDATIONS_FILE,
        parse_dates=['datetime'],
        encoding='utf-8'
    )
    print(f"  ✓ Loaded {len(rec_df)} recommendations from Stage 7")
except FileNotFoundError:
    print("  ✗ Recommendations file not found. Run Stage 7 first.")
    print("    Creating sample data for demonstration...")
    sample_data = {
        'datetime': pd.date_range('2024-01-01', periods=100, freq='h'),
        'appliance': ['kettle']*50 + ['tv']*50,
        'rule_name': ['Shift high-energy tasks off peak']*50 + ['Reduce extended screen time']*50,
        'category': ['Peak shifting']*50 + ['Behavioral']*50,
        'severity': ['high']*50 + ['medium']*50,
        'recommendation': ['Run the kettle outside peak']*50 + ['Enable sleep timer on TV']*50,
        'potential_saving_kwh': [0.1]*50 + [0.05]*50,
        'potential_saving_cost': [0.034]*50 + [0.017]*50  # old GBP values, will be ignored
    }
    rec_df = pd.DataFrame(sample_data)
    print(f"  ✓ Created {len(rec_df)} sample recommendations for demo")

# Recalculate cost in Naira based on kwh saved (ignore old potential_saving_cost column)
rec_df['potential_saving_cost_ngn'] = rec_df['potential_saving_kwh'] * TARIFF_PER_KWH

# ============================================
# 2. CALCULATE SAVINGS
# ============================================
print("\n[2/3] Computing savings in Naira...")

total_kwh = rec_df['potential_saving_kwh'].sum()
total_ngn = rec_df['potential_saving_cost_ngn'].sum()

# Time span
if 'datetime' in rec_df.columns:
    data_start = rec_df['datetime'].min()
    data_end = rec_df['datetime'].max()
    days_span = (data_end - data_start).days
    if days_span <= 0:
        days_span = 1
else:
    days_span = 7

monthly_factor = DAYS_IN_MONTH / days_span
monthly_kwh = total_kwh * monthly_factor
monthly_ngn = total_ngn * monthly_factor

carbon_kg = monthly_kwh * EMISSION_FACTOR

# Category breakdown
category_stats = rec_df.groupby('category').agg(
    kwh_saved=('potential_saving_kwh', 'sum'),
    naira_saved=('potential_saving_cost_ngn', 'sum'),
    count=('recommendation', 'count')
).reset_index()
category_stats['monthly_kwh'] = category_stats['kwh_saved'] * monthly_factor
category_stats['monthly_naira'] = category_stats['naira_saved'] * monthly_factor
category_stats['monthly_carbon_kg'] = category_stats['monthly_kwh'] * EMISSION_FACTOR

# Top 5 recommendations
top_recs = rec_df.groupby('rule_name').agg(
    total_kwh=('potential_saving_kwh', 'sum'),
    total_naira=('potential_saving_cost_ngn', 'sum'),
    examples=('recommendation', 'first')
).sort_values('total_naira', ascending=False).head(5)

# ============================================
# 3. OUTPUT RESULTS
# ============================================
print("\n[3/3] Generating savings report...")

# Terminal Output
print("\n" + "="*60)
print(" SAVINGS SUMMARY")
print("="*60)
print(f"  Data period:           {days_span} days")
print(f"  Total savings in data: {CURRENCY_SYMBOL}{total_ngn:,.2f}")
print(f"  Projected monthly:     {CURRENCY_SYMBOL}{monthly_ngn:,.2f}")
print(f"  Monthly energy saved:  {monthly_kwh:,.2f} kWh")
print(f"  Carbon reduction:      {carbon_kg:,.2f} kg CO₂")

print("\n--- By Category ---")
for _, row in category_stats.iterrows():
    print(f"  {row['category']:25s}: {CURRENCY_SYMBOL}{row['monthly_naira']:>8,.2f} | {row['monthly_kwh']:6.2f} kWh | {row['monthly_carbon_kg']:6.2f} kg CO₂")

print("\n--- Top 5 Recommendations (by Naira) ---")
for rank, (rule, row) in enumerate(top_recs.iterrows(), 1):
    print(f"  {rank}. {rule}")
    print(f"     Advice: {row['examples']}")
    print(f"     Saved: {CURRENCY_SYMBOL}{row['total_naira']:,.2f} ({row['total_kwh']:.2f} kWh)")

# Save files
summary = {
    "data_period_days": days_span,
    "total_saving_data_ngn": round(total_ngn, 2),
    "projected_monthly_saving_ngn": round(monthly_ngn, 2),
    "monthly_energy_saved_kwh": round(monthly_kwh, 2),
    "monthly_carbon_reduction_kg_co2": round(carbon_kg, 2),
    "tariff_per_kwh": TARIFF_PER_KWH,
    "currency": "NGN",
    "categories": category_stats.to_dict(orient='records'),
    "top_recommendations": top_recs.reset_index().to_dict(orient='records')
}

json_file = os.path.join(OUTPUT_PATH, 'savings_summary_ngn.json')
with open(json_file, 'w') as f:
    json.dump(summary, f, indent=2)
print(f"\n  ✓ JSON summary: {json_file}")

report_csv = os.path.join(OUTPUT_PATH, 'savings_report_ngn.csv')
pd.DataFrame({
    'Metric': ['Monthly Cost Savings (₦)', 'Monthly Energy Saved (kWh)', 'Monthly Carbon Reduction (kg CO₂)'],
    'Value': [round(monthly_ngn, 2), round(monthly_kwh, 2), round(carbon_kg, 2)]
}).to_csv(report_csv, index=False, encoding='utf-8')
print(f"  ✓ CSV report: {report_csv}")

category_csv = os.path.join(OUTPUT_PATH, 'savings_by_category_ngn.csv')
category_stats.to_csv(category_csv, index=False, encoding='utf-8')
print(f"  ✓ Category breakdown: {category_csv}")

print("\n" + "="*60)
print(" STAGE 8 COMPLETE")
print("="*60)
print(f"""
Potential Monthly Savings: {CURRENCY_SYMBOL}{monthly_ngn:,.2f}
Carbon Reduction: {carbon_kg:.1f} kg CO₂
(Equivalent to driving a petrol car for {carbon_kg * 4.5:.0f} km*)

* Approximation: 0.22 kg CO₂ per km for average petrol car.
""")
