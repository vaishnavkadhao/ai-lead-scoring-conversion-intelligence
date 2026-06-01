# app.py - AI-Powered Lead Scoring & Conversion Intelligence (styled)
# Run with:  streamlit run app.py

import pandas as pd
import joblib
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Lead Scoring & Conversion Intelligence",
                   page_icon="🎯", layout="wide")

# ---------- Fonts + layout polish ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Poppins:wght@600;700&display=swap');
.stApp { font-family: 'Inter', sans-serif; }
h1, h2, h3 { font-family: 'Poppins', sans-serif !important; letter-spacing:-.5px; }
.block-container { padding-top: 1.5rem; }
[data-testid="stSidebar"] { background:#10142a; }
</style>
""", unsafe_allow_html=True)

SEG_COLORS = {"Hot": "#e63946", "Warm": "#f4a261", "Cold": "#457b9d"}

def style_chart(fig, height=340):
    fig.update_layout(template="plotly_dark",
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Inter", color="#e6e6e6", size=13),
                      margin=dict(l=10, r=10, t=40, b=10), height=height)
    return fig

def kpi_card(icon, label, value, sub, accent):
    return f"""
    <div style="background:#161b2e;border:1px solid #2b3553;border-left:5px solid {accent};
                border-radius:14px;padding:16px 20px;box-shadow:0 4px 18px rgba(0,0,0,.35);">
      <div style="font-size:13px;color:#9aa4c2;letter-spacing:.03em;">{icon} {label}</div>
      <div style="font-size:30px;font-weight:700;color:#fff;margin-top:2px;">{value}</div>
      <div style="font-size:12px;color:{accent};margin-top:6px;font-weight:600;">{sub}</div>
    </div>"""

@st.cache_data
def load_data():
    return pd.read_csv("outputs/leads_scored.csv")

@st.cache_resource
def load_model():
    return joblib.load("outputs/lead_scoring_model.joblib")

df = load_data()
model = load_model()

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("### 🎯 Lead Scoring")
    st.caption("Predicts each lead's chance to convert, ranks them Hot / Warm / Cold, "
               "and recommends a next action. Built on a real, public marketing dataset.")
    st.divider()
    picked = st.multiselect("Show segments", ["Hot", "Warm", "Cold"],
                            default=["Hot", "Warm", "Cold"])
    st.divider()
    st.caption("Model: Logistic Regression · leakage-free features.")

# ---------- Hero ----------
st.markdown("""
<div style="background:linear-gradient(135deg,#1b1f3a 0%,#2a1840 60%,#3a1d2e 100%);
            border:1px solid #2b3553;border-radius:18px;padding:26px 32px;margin-bottom:18px;">
  <span style="background:rgba(108,140,255,.15);color:#9db4ff;padding:4px 12px;border-radius:999px;
               font-size:12px;font-weight:600;letter-spacing:.06em;">⚡ POWERED BY AN EXPLAINABLE ML MODEL</span>
  <h1 style="margin:14px 0 4px 0;font-size:40px;line-height:1.1;color:#fff;">
     AI-Powered Lead Scoring <span style="color:#8aa0ff;">&amp; Conversion Intelligence</span></h1>
  <p style="color:#b9c0d8;font-size:15px;margin:0;">Turning a raw marketing lead list into a prioritized, explainable action plan.</p>
</div>
""", unsafe_allow_html=True)

# ---------- KPI cards ----------
stats = (df.groupby("segment")
           .agg(leads=("Converted","size"), rate=("Converted","mean"))
           .reindex(["Hot","Warm","Cold"]))
c1,c2,c3,c4 = st.columns(4)
c1.markdown(kpi_card("👥","TOTAL LEADS", f"{len(df):,}", "all scored", "#6c8cff"), unsafe_allow_html=True)
c2.markdown(kpi_card("🔥","HOT", f"{int(stats.loc['Hot','leads']):,}", f"{stats.loc['Hot','rate']*100:.0f}% convert", "#e63946"), unsafe_allow_html=True)
c3.markdown(kpi_card("🌤️","WARM", f"{int(stats.loc['Warm','leads']):,}", f"{stats.loc['Warm','rate']*100:.0f}% convert", "#f4a261"), unsafe_allow_html=True)
c4.markdown(kpi_card("❄️","COLD", f"{int(stats.loc['Cold','leads']):,}", f"{stats.loc['Cold','rate']*100:.0f}% convert", "#457b9d"), unsafe_allow_html=True)

st.write("")

tab1, tab2, tab3 = st.tabs(["📊 Overview", "🧭 What drives conversion", "📋 Lead explorer"])

with tab1:
    seg = stats.reset_index()
    seg["rate_pct"] = (seg["rate"]*100).round(1)
    col1, col2 = st.columns([1, 1.3])
    with col1:
        st.markdown("##### 🍩 Where the leads sit")
        donut = px.pie(seg, names="segment", values="leads", hole=0.58,
                       color="segment", color_discrete_map=SEG_COLORS)
        donut.update_traces(textinfo="label+percent")
        st.plotly_chart(style_chart(donut), use_container_width=True, config={"displayModeBar": False})
    with col2:
        st.markdown("##### 📈 Does the scoring work? (real conversion rate per tier)")
        bar = px.bar(seg, x="segment", y="rate_pct", color="segment", text="rate_pct",
                     color_discrete_map=SEG_COLORS,
                     labels={"rate_pct":"Conversion rate (%)","segment":""})
        bar.update_traces(textposition="outside")
        bar.update_layout(showlegend=False, yaxis_range=[0,100])
        st.plotly_chart(style_chart(bar), use_container_width=True, config={"displayModeBar": False})
    st.info("🔥 Hot leads convert about **6x more often** than ❄️ Cold leads — that wide gap is the proof "
            "the model separates good leads from bad ones.")

with tab2:
    drivers = pd.DataFrame({"factor": model.named_steps["prep"].get_feature_names_out(),
                            "weight": model.named_steps["clf"].coef_[0]})
    drivers["factor"] = (drivers["factor"].str.replace("cat__","",regex=False)
                         .str.replace("num__","",regex=False).str.replace("_"," "))
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("##### ⬆️ Pushes conversion UP")
        up = drivers.sort_values("weight", ascending=False).head(8)
        f_up = px.bar(up, x="weight", y="factor", orientation="h", color_discrete_sequence=["#2a9d8f"])
        f_up.update_layout(yaxis={"categoryorder":"total ascending"}, yaxis_title="", xaxis_title="influence")
        st.plotly_chart(style_chart(f_up, 380), use_container_width=True, config={"displayModeBar": False})
    with col2:
        st.markdown("##### ⬇️ Pushes conversion DOWN")
        down = drivers.sort_values("weight").head(8)
        f_dn = px.bar(down, x="weight", y="factor", orientation="h", color_discrete_sequence=["#e76f51"])
        f_dn.update_layout(yaxis={"categoryorder":"total descending"}, yaxis_title="", xaxis_title="influence")
        st.plotly_chart(style_chart(f_dn, 380), use_container_width=True, config={"displayModeBar": False})
    st.caption("These weights come straight from the model — the 'explainable' part: anyone can see *why* a lead scores the way it does.")

with tab3:
    view = df[df["segment"].isin(picked)].sort_values("score", ascending=False)
    st.markdown(f"##### 📋 {len(view):,} leads — filter by segment in the sidebar")
    show = view[["score","segment","recommended_action","Lead Origin","Lead Source",
                 "Total Time Spent on Website","What is your current occupation","Converted"]]
    st.dataframe(show, hide_index=True, use_container_width=True, height=460,
        column_config={
            "score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%.0f"),
            "segment": "Segment",
            "recommended_action": "Recommended action",
            "Total Time Spent on Website": st.column_config.NumberColumn("Time on site (s)"),
            "Converted": st.column_config.NumberColumn("Converted"),
        })

st.divider()
st.caption("Built on the public *X Education Lead Scoring* dataset (Kaggle). Real but static data; "
           "model trained on leakage-free features only.")