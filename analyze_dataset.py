import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# Load the dataset
df = pd.read_csv('tesla_deliveries_dataset_2015_2025.csv')

print("=" * 80)
print("TESLA DELIVERIES DATASET - COMPREHENSIVE ANALYSIS REPORT")
print("=" * 80)
print()

# 1. BASIC DATASET INFORMATION
print("1. DATASET OVERVIEW")
print("-" * 80)
print(f"Total Records: {len(df)}")
print(f"Total Columns: {len(df.columns)}")
print(f"Date Range: {df['Year'].min()}-{df['Year'].max()}")
print(f"Memory Usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
print()

# 2. COLUMN INFORMATION
print("2. COLUMN DETAILS")
print("-" * 80)
print(df.dtypes)
print()

# 3. MISSING VALUES ANALYSIS
print("3. DATA QUALITY - MISSING VALUES")
print("-" * 80)
missing_values = df.isnull().sum()
missing_percentage = (missing_values / len(df)) * 100
missing_df = pd.DataFrame({
    'Missing_Count': missing_values,
    'Percentage': missing_percentage
})
print(missing_df[missing_df['Missing_Count'] > 0] if missing_df['Missing_Count'].sum() > 0 else "✓ No missing values found!")
print()

# 4. DUPLICATE ROWS
print("4. DATA QUALITY - DUPLICATE RECORDS")
print("-" * 80)
duplicates = df.duplicated().sum()
print(f"Duplicate Rows: {duplicates}")
if duplicates > 0:
    print("⚠ Warning: Duplicates found! Consider removing them.")
else:
    print("✓ No duplicate rows found!")
print()

# 5. DATA TYPES AND RANGES
print("5. NUMERICAL COLUMNS - STATISTICAL SUMMARY")
print("-" * 80)
print(df.describe())
print()

# 6. CATEGORICAL COLUMNS ANALYSIS
print("6. CATEGORICAL COLUMNS ANALYSIS")
print("-" * 80)
categorical_cols = ['Region', 'Model', 'Source_Type']
for col in categorical_cols:
    print(f"\n{col}:")
    print(df[col].value_counts())
    print(f"Unique values: {df[col].nunique()}")
print()

# 7. DATA ANOMALIES - NEGATIVE VALUES
print("7. DATA QUALITY - NEGATIVE VALUES CHECK")
print("-" * 80)
numeric_cols = df.select_dtypes(include=[np.number]).columns
negative_found = False
for col in numeric_cols:
    negative_count = (df[col] < 0).sum()
    if negative_count > 0:
        print(f"⚠ {col}: {negative_count} negative values found")
        negative_found = True
if not negative_found:
    print("✓ No negative values found in numerical columns!")
print()

# 8. OUTLIERS DETECTION (IQR Method)
print("8. OUTLIERS DETECTION (IQR Method)")
print("-" * 80)
key_numeric_cols = ['Estimated_Deliveries', 'Production_Units', 'Avg_Price_USD', 
                    'Battery_Capacity_kWh', 'Range_km', 'CO2_Saved_tons', 'Charging_Stations']
outlier_summary = []
for col in key_numeric_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
    outlier_summary.append({
        'Column': col,
        'Outliers_Count': len(outliers),
        'Percentage': f"{(len(outliers)/len(df)*100):.2f}%",
        'Lower_Bound': f"{lower_bound:.2f}",
        'Upper_Bound': f"{upper_bound:.2f}"
    })

outlier_df = pd.DataFrame(outlier_summary)
print(outlier_df.to_string(index=False))
print()

# 9. DATA CONSISTENCY CHECKS
print("9. DATA CONSISTENCY CHECKS")
print("-" * 80)

# Check if Production >= Deliveries (should be true in most cases)
production_issues = df[df['Production_Units'] < df['Estimated_Deliveries']]
print(f"Records where Deliveries > Production: {len(production_issues)} ({len(production_issues)/len(df)*100:.2f}%)")

# Check Year and Month ranges
invalid_months = df[(df['Month'] < 1) | (df['Month'] > 12)]
print(f"Invalid Month values: {len(invalid_months)}")

invalid_years = df[(df['Year'] < 2015) | (df['Year'] > 2025)]
print(f"Invalid Year values (outside 2015-2025): {len(invalid_years)}")

# Check for unrealistic prices
unrealistic_prices = df[(df['Avg_Price_USD'] < 30000) | (df['Avg_Price_USD'] > 150000)]
print(f"Unrealistic prices (<$30k or >$150k): {len(unrealistic_prices)} ({len(unrealistic_prices)/len(df)*100:.2f}%)")
print()

# 10. TEMPORAL ANALYSIS
print("10. TEMPORAL DISTRIBUTION")
print("-" * 80)
print("Records by Year:")
print(df['Year'].value_counts().sort_index())
print()

# 11. KEY INSIGHTS
print("11. KEY BUSINESS INSIGHTS")
print("-" * 80)
print(f"Total Estimated Deliveries: {df['Estimated_Deliveries'].sum():,.0f} units")
print(f"Total Production Units: {df['Production_Units'].sum():,.0f} units")
print(f"Average Price per Vehicle: ${df['Avg_Price_USD'].mean():,.2f}")
print(f"Total CO2 Saved: {df['CO2_Saved_tons'].sum():,.2f} tons")
print()

print("Top 3 Models by Total Deliveries:")
model_deliveries = df.groupby('Model')['Estimated_Deliveries'].sum().sort_values(ascending=False)
print(model_deliveries.head(3))
print()

print("Top 3 Regions by Total Deliveries:")
region_deliveries = df.groupby('Region')['Estimated_Deliveries'].sum().sort_values(ascending=False)
print(region_deliveries.head(3))
print()

# 12. DATA CLEANING RECOMMENDATIONS
print("=" * 80)
print("12. DATA CLEANING RECOMMENDATIONS")
print("=" * 80)

recommendations = []

if duplicates > 0:
    recommendations.append(f"✗ Remove {duplicates} duplicate records")

if missing_df['Missing_Count'].sum() > 0:
    recommendations.append(f"✗ Handle missing values in affected columns")

if len(production_issues) > 0:
    recommendations.append(f"✗ Review {len(production_issues)} records where deliveries exceed production")

if len(unrealistic_prices) > 0:
    recommendations.append(f"✗ Verify {len(unrealistic_prices)} records with unusual pricing")

outlier_cols_significant = outlier_df[outlier_df['Outliers_Count'] > len(df) * 0.05]
if len(outlier_cols_significant) > 0:
    recommendations.append(f"✗ Investigate outliers in: {', '.join(outlier_cols_significant['Column'].tolist())}")

if len(invalid_months) > 0 or len(invalid_years) > 0:
    recommendations.append(f"✗ Fix invalid date values")

if len(recommendations) == 0:
    print("✓ DATASET IS CLEAN! No major issues detected.")
    print("✓ The dataset appears to be well-structured and ready for analysis.")
else:
    print("⚠ CLEANING REQUIRED - Issues detected:")
    print()
    for i, rec in enumerate(recommendations, 1):
        print(f"{i}. {rec}")

print()
print("=" * 80)
print("ANALYSIS COMPLETE")
print("=" * 80)
