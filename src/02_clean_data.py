# 02_clean_data.py
# Goal: turn the raw, messy leads file into a clean, HONEST dataset a model can use.
# We keep the raw file untouched and save a new clean copy.

import pandas as pd

# --- Load the raw data ---
df = pd.read_csv("data/leads.csv")
print("Starting shape:", df.shape)

# --- 1) Treat "Select" as missing -------------------------------------------
# The web form saved the word "Select" when a user picked nothing.
# That's really a blank in disguise, so we convert it to a true missing value.
df = df.replace("Select", pd.NA)

# --- 2) ID columns: unique labels, zero predictive value --------------------
id_cols = ["Prospect ID", "Lead Number"]

# --- 3) "Cheating"/leakage columns: known only DURING/AFTER the sale ---------
# Using these to predict conversion is like using the final score to predict the match.
leakage_cols = ["Tags", "Lead Quality"]

# --- 4) Too empty OR too low-signal to trust --------------------------------
sparse_cols = [
    "Asymmetrique Activity Index", "Asymmetrique Profile Index",
    "Asymmetrique Activity Score", "Asymmetrique Profile Score",
    "How did you hear about X Education", "Lead Profile",
    "What matters most to you in choosing a course",
    "Country", "City",
]

# --- 5) Near-constant columns: almost all one value = no signal --------------
dead_cols = [
    "Magazine", "Receive More Updates About Our Courses",
    "Update me on Supply Chain Content", "Get updates on DM Content",
    "I agree to pay the amount through cheque", "Search",
    "Newspaper Article", "X Education Forums", "Newspaper",
    "Digital Advertisement", "Through Recommendations",
]

# Drop them all in one go
df = df.drop(columns=id_cols + leakage_cols + sparse_cols + dead_cols)
print("After dropping columns:", df.shape)

# --- 6) Fill the small gaps that remain -------------------------------------
# Numeric columns -> fill with the median (a robust "typical" value)
for col in ["TotalVisits", "Page Views Per Visit"]:
    df[col] = df[col].fillna(df[col].median())

# Text columns -> fill blanks with the word "Unknown"
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].fillna("Unknown")

# --- 7) Final checks --------------------------------------------------------
print("Missing values remaining:", int(df.isna().sum().sum()))
print("Final shape:", df.shape)
print("Conversion rate (should still be ~38.5%): {:.1f}%".format(df["Converted"].mean() * 100))
print("Columns we kept:")
for c in df.columns:
    print("  -", c)

# --- 8) Save the clean dataset ----------------------------------------------
df.to_csv("data/leads_clean.csv", index=False)
print("Saved -> data/leads_clean.csv")