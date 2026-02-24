#!/usr/bin/env python3
"""
SIMPLE STANDALONE VERSION - Grid Frequency Outlier Detection
All 3 filters in one simple script
"""

import pandas as pd
import numpy as np

# ============================================================================
# CONFIGURATION
# ============================================================================
INPUT_FILE = 'NLDC_Frequency_Consolidated.csv'

# ============================================================================
# LOAD DATA
# ============================================================================
print("\n" + "="*80)
print("LOADING DATA")
print("="*80)

df = pd.read_csv('NLDC_Frequency_Consolidated.csv')
df['Timestamp'] = pd.to_datetime(df['Timestamp'])

print(f"✓ Loaded {len(df):,} records")
print(f"✓ Date range: {df['Timestamp'].min()} to {df['Timestamp'].max()}")

# ============================================================================
# CALCULATE STATISTICS
# ============================================================================
print("\n" + "="*80)
print("STATISTICS")
print("="*80)

mean_freq = df['Frequency_Hz'].mean()
std_freq = df['Frequency_Hz'].std()

print(f"Mean:     {mean_freq:.6f} Hz")
print(f"Std Dev:  {std_freq:.6f} Hz")
print(f"Min:      {df['Frequency_Hz'].min():.6f} Hz")
print(f"Max:      {df['Frequency_Hz'].max():.6f} Hz")

# ============================================================================
# FILTER 1: +2 SIGMA
# ============================================================================
print("\n" + "="*80)
print("FILTER 1: +2 SIGMA (Statistical Outliers)")
print("="*80)

threshold_1 = mean_freq + 2 * std_freq
print(f"Threshold: {threshold_1:.6f} Hz")

df['filter_1'] = df['Frequency_Hz'] > threshold_1
filter_1_count = df['filter_1'].sum()

print(f"Outliers: {filter_1_count:,} ({100*filter_1_count/len(df):.2f}%)")

if filter_1_count > 0:
    top = df[df['filter_1']].nlargest(5, 'Frequency_Hz')
    print("\nTop 5:")
    for _, row in top.iterrows():
        print(f"  {row['Timestamp']} → {row['Frequency_Hz']:.6f} Hz")

# ============================================================================
# FILTER 2: HARD LIMIT > 50.3 Hz
# ============================================================================
print("\n" + "="*80)
print("FILTER 2: HARD LIMIT (>50.3 Hz)")
print("="*80)

threshold_2 = 50.3
print(f"Threshold: {threshold_2:.1f} Hz")

df['filter_2'] = df['Frequency_Hz'] > threshold_2
filter_2_count = df['filter_2'].sum()

print(f"Outliers: {filter_2_count:,} ({100*filter_2_count/len(df):.2f}%)")

if filter_2_count > 0:
    top = df[df['filter_2']].nlargest(5, 'Frequency_Hz')
    print("\nTop 5:")
    for _, row in top.iterrows():
        print(f"  {row['Timestamp']} → {row['Frequency_Hz']:.6f} Hz")

# ============================================================================
# FILTER 3: CONSECUTIVE BLOCKS >= 50.15 Hz (2+ readings)
# ============================================================================
print("\n" + "="*80)
print("FILTER 3: CONSECUTIVE BLOCKS (>=50.15 Hz for 2+ readings)")
print("="*80)

threshold_3 = 50.15
print(f"Threshold: {threshold_3:.2f} Hz for 2+ consecutive readings")

# Mark high frequency readings
df['is_high'] = df['Frequency_Hz'] >= threshold_3

# Create groups of consecutive high readings
df['group'] = (df['is_high'] != df['is_high'].shift()).cumsum()

# Count readings in each group
df['group_size'] = df.groupby('group')['is_high'].transform('sum')

# Mark as filter_3 if in group of 2+ consecutive high readings
df['filter_3'] = (df['is_high']) & (df['group_size'] >= 2)
filter_3_count = df['filter_3'].sum()

print(f"Outliers: {filter_3_count:,} ({100*filter_3_count/len(df):.2f}%)")

# Show consecutive block examples
if filter_3_count > 0:
    print("\nConsecutive Block Examples:")
    
    # Find unique blocks
    blocks = []
    last_group = None
    for _, row in df[df['filter_3']].iterrows():
        if row['group'] != last_group:
            last_group = row['group']
            block_data = df[(df['group'] == last_group) & (df['is_high'])]
            blocks.append(block_data)
    
    for i, block in enumerate(blocks[:3], 1):
        duration = len(block) * 10
        print(f"\nBlock #{i}: {len(block)} readings ({duration} seconds)")
        for _, row in block.iterrows():
            print(f"  {row['Timestamp']} → {row['Frequency_Hz']:.6f} Hz")

# ============================================================================
# SUMMARY
# ============================================================================
print("\n" + "="*80)
print("SUMMARY")
print("="*80)

print(f"\nFilter 1 (+2 Sigma):        {filter_1_count:>10,} outliers")
print(f"Filter 2 (Hard Limit):      {filter_2_count:>10,} outliers")
print(f"Filter 3 (Consecutive):     {filter_3_count:>10,} outliers")

# Count unique outliers
df['is_outlier'] = df['filter_1'] | df['filter_2'] | df['filter_3']
total_outliers = df['is_outlier'].sum()

print(f"{'─'*50}")
print(f"Total unique outliers:      {total_outliers:>10,} ({100*total_outliers/len(df):.2f}%)")

# ============================================================================
# SAVE RESULTS
# ============================================================================
print("\n" + "="*80)
print("SAVING RESULTS")
print("="*80)

# File 1: All data with flags
cols = ['Timestamp', 'Frequency_Hz', 'filter_1', 'filter_2', 'filter_3']
df[cols].to_csv('frequency_with_all_filters.csv', index=False)
print("✓ frequency_with_all_filters.csv")

# File 2: Only outliers
outliers = df[df['is_outlier']][cols]
outliers.to_csv('outliers_all_filters.csv', index=False)
print("✓ outliers_all_filters.csv")

# File 3: Filter 1 only
df[df['filter_1']][['Timestamp', 'Frequency_Hz']].to_csv('filter_1_outliers_2sigma.csv', index=False)
print("✓ filter_1_outliers_2sigma.csv")

# File 4: Filter 2 only
df[df['filter_2']][['Timestamp', 'Frequency_Hz']].to_csv('filter_2_outliers_hard_limit.csv', index=False)
print("✓ filter_2_outliers_hard_limit.csv")

# File 5: Filter 3 only
df[df['filter_3']][['Timestamp', 'Frequency_Hz']].to_csv('filter_3_outliers_consecutive.csv', index=False)
print("✓ filter_3_outliers_consecutive.csv")

print("\n✓ Complete! All files saved.")
print("="*80)