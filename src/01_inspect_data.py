# 01_inspect_data.py
# Goal: take a first honest look at the lead data BEFORE we change anything.

import pandas as pd  # pandas = our tool for working with tables of data

# Load the CSV into a "DataFrame" (think: a spreadsheet living in memory)
df = pd.read_csv("data/leads.csv")

# 1) How big is it? rows = leads, columns = info per lead
print("=" * 60)
print("SHAPE (rows, columns):", df.shape)

# 2) What are the columns called?
print("=" * 60)
print("COLUMN NAMES:")
for col in df.columns:
    print("  -", col)

# 3) How much data is MISSING in each column?
print("=" * 60)
print("MISSING VALUES (only columns that have gaps, worst first):")
missing_count = df.isna().sum()
missing_pct = (df.isna().mean() * 100).round(1)
summary = pd.DataFrame({"missing_count": missing_count, "missing_%": missing_pct})
print(summary[summary["missing_count"] > 0].sort_values("missing_count", ascending=False))

# 4) The TARGET we want to predict: did the lead convert? (1 = yes, 0 = no)
print("=" * 60)
print("TARGET 'Converted' counts:")
print(df["Converted"].value_counts())
print("Overall conversion rate: {:.1f}%".format(df["Converted"].mean() * 100))

# 5) Peek at the first 5 rows
print("=" * 60)
print("FIRST 5 ROWS:")
print(df.head())