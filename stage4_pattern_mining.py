#STAGE 4: Pattern Mining Engine
#Frequent Appliance Usage Patterns via FP-Growth


import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore')

# Install mlxtend if needed:
# pip install mlxtend

from mlxtend.frequent_patterns import fpgrowth, association_rules

# ============================================
# CONFIGURATION
# ============================================
DATA_PATH = r'C:\Users\Owner\Desktop\energy advisory project\processed_data'
OUTPUT_PATH = r'C:\Users\Owner\Desktop\energy advisory project\patterns'
os.makedirs(OUTPUT_PATH, exist_ok=True)

# Pattern mining parameters
MIN_SUPPORT = 0.05      # Minimum fraction of hours where pattern appears
MIN_CONFIDENCE = 0.5    # Minimum confidence for rules (X → Y)
ENERGY_THRESHOLD = 0.01 # kWh per hour to consider appliance "ON"

# ============================================
# 1. LOAD & PREPARE BINARY USAGE DATA
# ============================================
print("="*60)
print(" STAGE 4: PATTERN MINING ENGINE")
print("="*60)

print("\n[1/5] Loading hourly data...")
hourly_df = pd.read_csv(
    os.path.join(DATA_PATH, 'house_1_hourly_features.csv'),
    parse_dates=['datetime'],
    index_col='datetime'
)
print(f"  ✓ {len(hourly_df):,} hours across {hourly_df['appliance'].nunique()} appliances")

# Pivot: rows = hour, columns = appliance, values = energy_kwh
energy_pivot = hourly_df.pivot_table(
    values='energy_kwh',
    index='datetime',          # each row is one hour
    columns='appliance',
    aggfunc='sum'
).fillna(0)

print(f"  Pivot shape: {energy_pivot.shape}")

# Convert to binary: True if energy > threshold
binary_usage = energy_pivot > ENERGY_THRESHOLD
print(f"  Binary matrix created (1=ON, 0=OFF)")

# Show ON percentage for each appliance
print("\nAppliance ON percentage:")
on_pct = binary_usage.mean() * 100
for app, pct in on_pct.sort_values(ascending=False).items():
    print(f"  {app:20s}: {pct:5.1f}%")

# ============================================
# 2. FIND FREQUENT ITEMSETS (FP-GROWTH)
# ============================================
print(f"\n[2/5] Mining frequent itemsets (min_support={MIN_SUPPORT})...")

# The mlxtend function expects boolean DataFrame
frequent_itemsets = fpgrowth(
    binary_usage,
    min_support=MIN_SUPPORT,
    use_colnames=True,
    max_len=3           # Itemsets of size 1, 2, or 3 appliances
)

# Sort by support (most frequent first)
frequent_itemsets = frequent_itemsets.sort_values('support', ascending=False)
print(f"  ✓ Found {len(frequent_itemsets)} frequent itemsets")

# Show top itemsets
print("\nTop 20 Frequent Itemsets:")
print("-"*60)
for idx, row in frequent_itemsets.head(20).iterrows():
    items = ', '.join(row['itemsets'])
    print(f"  [{items}]  support={row['support']:.3f} ({row['support']*100:.1f}% of hours)")

# Save itemsets
itemsets_file = os.path.join(OUTPUT_PATH, 'frequent_itemsets.csv')
frequent_itemsets.to_csv(itemsets_file, index=False)
print(f"\n  ✓ Saved: {itemsets_file}")

# ============================================
# 3. GENERATE ASSOCIATION RULES
# ============================================
print(f"\n[3/5] Generating association rules (min_confidence={MIN_CONFIDENCE})...")

# Only generate rules for itemsets with length >=2
if len(frequent_itemsets[frequent_itemsets['itemsets'].apply(len) >= 2]) > 0:
    rules = association_rules(
        frequent_itemsets,
        metric="confidence",
        min_threshold=MIN_CONFIDENCE
    )
    
    # Sort by lift (interestingness)
    rules = rules.sort_values('lift', ascending=False)
    
    # Add human-readable rule descriptions
    rules['antecedent_str'] = rules['antecedents'].apply(lambda x: ', '.join(x))
    rules['consequent_str'] = rules['consequents'].apply(lambda x: ', '.join(x))
    rules['rule'] = rules['antecedent_str'] + ' → ' + rules['consequent_str']
    
    print(f"  ✓ Generated {len(rules)} rules")
    
    # Show top rules
    print("\nTop 15 Association Rules (by Lift):")
    print("-"*80)
    for idx, row in rules.head(15).iterrows():
        print(f"  {row['rule']:45s} | conf={row['confidence']:.2f} "
              f"lift={row['lift']:.2f} supp={row['support']:.3f}")
    
    # Save rules
    rules_file = os.path.join(OUTPUT_PATH, 'association_rules.csv')
    rules.to_csv(rules_file, index=False)
    print(f"\n  ✓ Saved: {rules_file}")
else:
    print("  ⚠ Not enough frequent itemsets of length 2+ to generate rules.")
    rules = pd.DataFrame()

# ============================================
# 4. INTERPRET RULES FOR ADVISORY SYSTEM
# ============================================
print(f"\n[4/5] Interpreting patterns for advisory system...")

if not rules.empty:
    # Strong rules: high lift and confidence
    strong_rules = rules[
        (rules['lift'] > 1.5) & 
        (rules['confidence'] > 0.6)
    ]
    
    print(f"\n  Strong Co-usage Patterns (lift>1.5, confidence>0.6):")
    print("-"*60)
    for _, row in strong_rules.iterrows():
        ante = row['antecedent_str']
        cons = row['consequent_str']
        lift = row['lift']
        conf = row['confidence']
        print(f"  🔹 When [{ante}] is used, [{cons}] is also used "
              f"({conf:.0%} confidence, {lift:.1f}x more likely)")
    
    # Identify "high consumption combinations" (appliances with high individual energy)
    appliance_mean_power = hourly_df.groupby('appliance')['power_mean'].mean()
    high_power_apps = appliance_mean_power[appliance_mean_power > 500].index.tolist()
    
    if high_power_apps:
        print(f"\n  High-consumption appliances: {high_power_apps}")
        print("  Combinations involving these (potential cost-saving targets):")
        for _, row in rules.iterrows():
            ante_set = row['antecedents']
            cons_set = row['consequents']
            combined = ante_set.union(cons_set)
            high_in_combo = [app for app in combined if app in high_power_apps]
            if len(high_in_combo) >= 1:
                print(f"    ⚡ {row['rule']} (contains {high_in_combo})")
else:
    print("  No rules to interpret. Try lowering min_support or min_confidence.")

# ============================================
# 5. VISUALIZE TOP RULES (optional)
# ============================================
print(f"\n[5/5] Saving rule visualizations...")

if not rules.empty:
    try:
        import matplotlib.pyplot as plt
        
        # Plot top 15 rules by lift
        top_rules = rules.head(15)
        
        fig, ax = plt.subplots(figsize=(12, 6))
        y_pos = range(len(top_rules))
        ax.barh(y_pos, top_rules['lift'], color='steelblue', edgecolor='white')
        ax.set_yticks(y_pos)
        ax.set_yticklabels(top_rules['rule'])
        ax.set_xlabel('Lift (how strongly associated)')
        ax.set_title('Top Association Rules by Lift', fontweight='bold')
        ax.invert_yaxis()
        ax.axvline(x=1, color='red', linestyle='--', alpha=0.7, label='No association (lift=1)')
        ax.legend()
        plt.tight_layout()
        
        chart_file = os.path.join(OUTPUT_PATH, 'top_rules_lift.png')
        plt.savefig(chart_file, dpi=150)
        plt.show()
        print(f"  ✓ Saved: {chart_file}")
    except Exception as e:
        print(f"  ⚠ Visualization skipped: {e}")

# ============================================
# SUMMARY
# ============================================
print("\n" + "="*60)
print(" STAGE 4 COMPLETE")
print("="*60)

print(f"""
Results saved to: {OUTPUT_PATH}
  • frequent_itemsets.csv    - All itemsets with min_support={MIN_SUPPORT}
  • association_rules.csv    - Rules with confidence≥{MIN_CONFIDENCE}

Key parameters:
  • Energy threshold: {ENERGY_THRESHOLD} kWh to consider appliance ON
  • Min support: {MIN_SUPPORT} (must appear in {MIN_SUPPORT*100:.0f}% of hours)
  • Min confidence: {MIN_CONFIDENCE} (if X happens, Y happens {MIN_CONFIDENCE*100:.0f}% of the time)

Example advisory from patterns:
  If a rule "TV → Lamp" has high confidence:
    → When TV is ON, suggest turning ON Lamp automatically
  If a rule "Washing Machine + Dishwasher" has high lift:
    → Advise staggering usage to avoid simultaneous high load
""")
