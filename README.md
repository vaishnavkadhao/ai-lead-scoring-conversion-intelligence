# AI-Powered Lead Scoring & Conversion Intelligence

![Python](https://img.shields.io/badge/Python-3.x-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-app-red)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![Status](https://img.shields.io/badge/status-live-brightgreen)

> A **transparent machine-learning model** that scores marketing leads by their likelihood to convert, ranks them **Hot / Warm / Cold**, explains *why* each lead scores the way it does, and recommends a next-best action — all in an interactive Streamlit dashboard.

**🔗 Live demo:** https://ai-lead-scoring-conversion-intelligence-6hbdet9neqq3q84jtayql6.streamlit.app

## Live App Preview

![Lead Scoring Dashboard Demo](https://github.com/user-attachments/assets/bb0e8265-74ca-4546-bda5-be18233b1b86)

---

## The problem it solves

Marketing generates far more leads than sales can ever call. Treating every lead the same wastes time on people who will never convert, while genuinely hot prospects go cold waiting. This project ranks leads by their probability of converting, so a sales team knows exactly where to spend its hours first.

## What it does

- **Scores** every lead from 0–100 on its probability of converting.
- **Segments** leads into Hot / Warm / Cold tiers.
- **Recommends** a next-best action per tier (a human still decides).
- **Explains** the model's reasoning — the factors pushing conversion up and down.
- **Visualizes** everything in an interactive dashboard (KPIs, tiers, drivers, a searchable scored-lead table).

## Results (on held-out test data the model never saw)

| Metric | Value | What it means |
|---|---|---|
| ROC-AUC | **0.878** | Strong ranking ability — it reliably scores converters above non-converters. |
| Hot vs Cold conversion | **~86% vs ~14%** | A ~6x separation — proof the scores actually sort good leads from bad. |
| Accuracy | **~80%** | Correct prediction rate on unseen leads. |

## Honest scope — what this is, and what it isn't

- **It IS:** a transparent, explainable machine-learning model (logistic regression) trained on a real, public dataset.
- **It IS NOT:** an autonomous "AI agent," a production system, or anything trained on real client data.
- **Built leakage-free on purpose.** Columns that are only known *after* the sales process (e.g. sales-rep `Tags`, manual `Lead Quality`) were deliberately removed. Keeping them would have inflated the score but made the model useless on a brand-new lead. Removing them traded a flashy number for a trustworthy one.
- **The data is real but static** (a snapshot). True real-time scoring would connect to live CRM / marketing APIs — a natural next step.

## Tech stack

Python · pandas · scikit-learn (logistic regression in a Pipeline with one-hot encoding + scaling) · Plotly · Streamlit

## How it works (pipeline)

1. **Inspect** the raw data — 9,240 leads, 37 columns.
2. **Clean** — unmask hidden `"Select"` blanks, drop ID / leakage / near-empty columns, fill the small remaining gaps → **13 honest features**.
3. **Train** a logistic-regression model on an 80/20 train/test split.
4. **Score** every lead, assign Hot/Warm/Cold tiers, and attach a recommended action.
5. **Visualize** it all in a Streamlit dashboard.

## Project structure

```
ai-lead-scoring-conversion-intelligence/
├── app.py                       # Streamlit dashboard
├── requirements.txt
├── .streamlit/
│   └── config.toml              # dashboard theme
├── data/
│   ├── leads.csv                # raw dataset
│   └── leads_clean.csv          # cleaned (generated)
├── outputs/
│   ├── lead_scoring_model.joblib # trained model (generated)
│   └── leads_scored.csv         # scored leads (generated)
└── src/
    ├── 01_inspect_data.py
    ├── 02_clean_data.py
    ├── 03_train_model.py
    └── 04_score_and_explain.py
```

## Run it locally

```bash
git clone https://github.com/vaishnavkadhao/ai-lead-scoring-conversion-intelligence.git
cd ai-lead-scoring-conversion-intelligence

python -m venv venv
venv\Scripts\Activate.ps1        # Windows (Mac/Linux: source venv/bin/activate)

pip install -r requirements.txt

python src/02_clean_data.py
python src/03_train_model.py
python src/04_score_and_explain.py
streamlit run app.py
```

> **Note:** this project uses public sample data only. Never commit API keys, tokens, or real customer data.

## Dataset

Built on the public **X Education "Lead Scoring" dataset** (available on Kaggle), used here for educational and portfolio purposes. The data is real but static. All credit for the dataset goes to its original publishers.

## Screenshots

<!-- To add a screenshot: save a PNG of your live dashboard as assets/dashboard.png in the repo, then delete the surrounding comment markers on the line below. -->
<!-- ![Dashboard](assets/dashboard.png) -->
