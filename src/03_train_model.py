# 03_train_model.py
# Goal: train a simple, explainable model that predicts a lead's chance of converting.

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score

# --- Load the clean data ---
df = pd.read_csv("data/leads_clean.csv")

# --- Split into target (what we predict) and features (the clues) ---
y = df["Converted"]
X = df.drop(columns=["Converted"])

# --- Tell the code which columns are numbers vs text ---
numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
categorical_features = X.select_dtypes(include=["object"]).columns.tolist()
print("Numeric features:", numeric_features)
print("Text features:", categorical_features)

# --- Build a reusable "assembly line" (pipeline):
#     scale the numbers, turn text into numbers, then run the model ---
preprocess = ColumnTransformer([
    ("num", StandardScaler(), numeric_features),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
])
model = Pipeline([
    ("prep", preprocess),
    ("clf", LogisticRegression(max_iter=1000)),
])

# --- Split 80% train / 20% test. stratify keeps the 38.5% balance in both. ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# --- Teach the model on the training leads ---
model.fit(X_train, y_train)

# --- Test it on leads it has NEVER seen ---
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]  # chance of converting

print("=" * 50)
print("Accuracy (how often it's right):", round(accuracy_score(y_test, predictions), 3))
print("ROC-AUC (how well it RANKS leads):", round(roc_auc_score(y_test, probabilities), 3))

# --- Save the trained model so the dashboard can reuse it later ---
joblib.dump(model, "outputs/lead_scoring_model.joblib")
print("Saved model -> outputs/lead_scoring_model.joblib")