# 04_score_and_explain.py
# Goal: score EVERY lead, sort into Hot/Warm/Cold, attach a next action,
# and reveal which factors drive conversion up or down.

import pandas as pd
import joblib

# --- Load the clean data and the trained model ---
df = pd.read_csv("data/leads_clean.csv")
model = joblib.load("outputs/lead_scoring_model.joblib")

# --- Use the model to predict each lead's chance of converting (0 to 1) ---
X = df.drop(columns=["Converted"])
df["conversion_probability"] = model.predict_proba(X)[:, 1]
df["score"] = (df["conversion_probability"] * 100).round(1)   # 0-100, easy to read

# --- Sort into tiers by probability (these cutoffs are a business choice) ---
def tier(p):
    if p >= 0.70:
        return "Hot"
    elif p >= 0.40:
        return "Warm"
    return "Cold"

df["segment"] = df["conversion_probability"].apply(tier)

# --- Recommend an action per tier (a human still decides) ---
actions = {
    "Hot":  "Call within 24 hours - high intent",
    "Warm": "Add to a nurture email sequence",
    "Cold": "Low-touch: newsletter / re-engage later",
}
df["recommended_action"] = df["segment"].map(actions)

# --- Does it actually work? Compare each tier's REAL conversion rate ---
print("=" * 55)
print("LEADS PER SEGMENT (and their real conversion rate):")
summary = df.groupby("segment").agg(
    leads=("Converted", "size"),
    actual_conversion_rate=("Converted", "mean"),
).reindex(["Hot", "Warm", "Cold"])
summary["actual_conversion_rate"] = (summary["actual_conversion_rate"] * 100).round(1)
print(summary)

# --- WHICH FACTORS DRIVE CONVERSION (the model's reasoning, made visible) ---
feature_names = model.named_steps["prep"].get_feature_names_out()
coefficients = model.named_steps["clf"].coef_[0]
drivers = pd.DataFrame({"feature": feature_names, "weight": coefficients})

print("=" * 55)
print("TOP 8 factors PUSHING conversion UP:")
print(drivers.sort_values("weight", ascending=False).head(8).to_string(index=False))
print("=" * 55)
print("TOP 8 factors PUSHING conversion DOWN:")
print(drivers.sort_values("weight").head(8).to_string(index=False))

# --- Save the fully scored leads (the dashboard will read this) ---
df.to_csv("outputs/leads_scored.csv", index=False)
print("=" * 55)
print("Saved scored leads -> outputs/leads_scored.csv")