
"""
ISM2411 Capstone — Retail Store Sales Analysis
Author: Aaron Zusman
Dataset: Retail Store Sales
"""

import pandas as pd
import matplotlib.pyplot as plt

# 1. LOAD THE DATASET
df = pd.read_csv("data/capstone_retail.csv")

print("Original dataset size:", df.shape)

# 2. INSPECT THE RAW DATA
print("\nFirst five rows:")
print(df.head())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDescriptive statistics:")
print(df.describe())

# 3. CLEAN THE DATA

# Standardize column names
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Convert dates into a consistent format
df["order_date"] = pd.to_datetime(
    df["order_date"], errors="coerce"
)

# Remove rows with missing or invalid dates
df = df.dropna(subset=["order_date"])

# Convert unit_price from text into numbers
df["unit_price"] = (
    df["unit_price"]
    .str.replace("$", "", regex=False)
    .str.replace(",", "", regex=False)
    .astype(float)
)

# Keep negative prices because they represent returns

# Replace missing regions with Unknown
df["region"] = df["region"].fillna("Unknown")

# Standardize product category names
df["product_category"] = (
    df["product_category"].str.strip().str.title()
)

# Correct category misspellings
df["product_category"] = df["product_category"].replace({
    "Electronix": "Electronics",
    "Furnitu Re": "Furniture"
})

# Remove impossible quantity values
df = df[df["quantity_sold"] != 9999]

# Fill missing quantities with the median
median_quantity = df["quantity_sold"].median()
df["quantity_sold"] = df["quantity_sold"].fillna(
    median_quantity
)

# Remove exact duplicate rows
df = df.drop_duplicates()

# 4. CHECK THE CLEANED DATA
print("\nCleaned dataset size:")
print(df.shape)

print("\nRemaining missing values:")
print(df.isnull().sum())

print("\nCleaned product categories:")
print(df["product_category"].value_counts())

print("\nNumber of returns remaining:")
print((df["unit_price"] < 0).sum())

# 5. CREATE ADDITIONAL COLUMNS
df["revenue"] = df["unit_price"] * df["quantity_sold"]
df["month"] = df["order_date"].dt.month
df["quarter"] = df["order_date"].dt.quarter

# Save cleaned data
df.to_csv("data/clean_data.csv", index=False)

print("\nCleaning complete!")
print("Cleaned data saved to data/clean_data.csv")

# 6. BUSINESS QUESTION 1:
# Which category drives most revenue,
# and is it the same in every region?

category_revenue = (
    df.groupby("product_category")["revenue"]
    .sum()
    .sort_values(ascending=False)
)

print("\nRevenue by Product Category:")
print(category_revenue)

region_category_revenue = df.pivot_table(
    index="product_category",
    columns="region",
    values="revenue",
    aggfunc="sum",
    fill_value=0
)

print("\nRevenue by Category and Region:")
print(region_category_revenue)

region_category_revenue.plot(
    kind="bar",
    figsize=(12, 7)
)

plt.title("Revenue by Product Category and Region")
plt.xlabel("Product Category")
plt.ylabel("Revenue ($)")
plt.xticks(rotation=45, ha="right")
plt.legend(title="Region")
plt.tight_layout()

plt.savefig("charts/revenue_by_category_region.png")
plt.close()

print("\nChart saved to charts/revenue_by_category_region.png")

# 7. BUSINESS QUESTION 2:
# Which categories get returned most,
# and what do returns cost?

returns = df[df["unit_price"] < 0].copy()

returns["return_value"] = (
    returns["unit_price"].abs() * returns["quantity_sold"]
)

return_counts = (
    returns.groupby("product_category")
    .size()
    .sort_values(ascending=False)
)

print("\nNumber of Returns by Product Category:")
print(return_counts)

return_values = (
    returns.groupby("product_category")["return_value"]
    .sum()
    .sort_values(ascending=False)
)

print("\nReturn Value by Product Category:")
print(return_values)

print("\nTotal Return Value:")
print(f"${return_values.sum():,.2f}")

return_counts.plot(
    kind="bar",
    figsize=(10, 6)
)

plt.title("Number of Returns by Product Category")
plt.xlabel("Product Category")
plt.ylabel("Number of Returns")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()

plt.savefig("charts/returns_by_category.png")
plt.close()

print("\nChart saved to charts/returns_by_category.png")

# 8. BUSINESS QUESTION 3:
# Do Corporate customers place bigger orders
# than Consumers?

# Calculate average order value and total revenue
# by customer segment
segment_analysis = df.groupby("customer_segment").agg(
    average_order_value=("revenue", "mean"),
    total_revenue=("revenue", "sum"),
    number_of_orders=("revenue", "count")
)

print("\nCustomer Segment Analysis:")
print(segment_analysis)

# Compare Corporate and Consumer customers
print("\nCorporate vs. Consumer:")
print(
    segment_analysis.loc[
        ["Corporate", "Consumer"]
    ]
)

# Create third chart
segment_analysis["average_order_value"].plot(
    kind="bar",
    figsize=(10, 6)
)
plt.title("Average Revenue per Transaction Row by Customer Segment")
plt.xlabel("Customer Segment")
plt.ylabel("Average Order Value ($)")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig("charts/average_order_value_by_segment.png")
plt.close()

print(
    "\nChart saved to "
    "charts/average_order_value_by_segment.png"
)

print("\nALL THREE ANALYSES COMPLETED!")
