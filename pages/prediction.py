import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from joblib import load

# ── dark-mode safe chart style ───────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor":  "none",
    "axes.facecolor":    "none",
    "axes.edgecolor":    "#aaaaaa",
    "axes.labelcolor":   "#dddddd",
    "xtick.color":       "#dddddd",
    "ytick.color":       "#dddddd",
    "text.color":        "#dddddd",
    "legend.facecolor":  "#2a2a2a",
    "legend.edgecolor":  "#555555",
    "legend.labelcolor": "#dddddd",
})

# Set page config (must be first)
st.set_page_config(page_title="Assessment Results", layout="wide")

# ── redirect if no results ───────────────────────────────────────────────────
if 'results' not in st.session_state:
    st.error("No assessment results found. Please complete the assessment form first.")
    st.stop()

results  = st.session_state['results']
input_data       = results['input_data']
prediction       = results['prediction']
prediction_prob  = results['prediction_prob']

# ── load model & dataset ─────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    return load("model/depi_xgb.pkl")

@st.cache_data
def load_population():
    df = pd.read_csv("data/diabetes.csv")
    return df

model = load_model()
pop_df = load_population()

# If model is a GridSearchCV wrapper, unwrap the best estimator
xgb_model = model.best_estimator_ if hasattr(model, "best_estimator_") else model

# ── derived values ────────────────────────────────────────────────────────────
risk_level  = "HIGH" if prediction == 1 else "LOW"
confidence  = prediction_prob if prediction == 1 else (1 - prediction_prob)
risk_color  = "#e05252" if risk_level == "HIGH" else "#4caf7d"

# ── feature importance from model ─────────────────────────────────────────────
feature_names = list(input_data.keys())
importances   = xgb_model.feature_importances_      # one value per feature
feat_imp_df   = (
    pd.DataFrame({"Feature": feature_names, "Importance": importances})
    .sort_values("Importance", ascending=False)
    .head(10)
    .reset_index(drop=True)
)

# ── population stats for key numeric features ─────────────────────────────────
KEY_NUMERIC = ["BMI", "MentHlth", "PhysHlth", "Age", "GenHlth"]

pop_diabetic     = pop_df[pop_df["Diabetes_binary"] == 1]
pop_nondiabetic  = pop_df[pop_df["Diabetes_binary"] == 0]

# ── patient risk factors in plain english ─────────────────────────────────────
RISK_FLAGS = {
    "HighBP":              ("High blood pressure",          1),
    "HighChol":            ("High cholesterol",             1),
    "Smoker":              ("Smoker",                       1),
    "Stroke":              ("History of stroke",            1),
    "HeartDiseaseorAttack":("Heart disease / attack",       1),
    "DiffWalk":            ("Difficulty walking",           1),
    "HvyAlcoholConsump":   ("Heavy alcohol consumption",    1),
    "NoDocbcCost":         ("Couldn't afford doctor visit", 1),
}

PROTECTIVE_FLAGS = {
    "PhysActivity": ("Physically active",       1),
    "Fruits":       ("Eats fruit daily",        1),
    "Veggies":      ("Eats vegetables daily",   1),
    "AnyHealthcare":("Has healthcare coverage", 1),
    "CholCheck":    ("Had cholesterol check",   1),
}

active_risks      = [label for key, (label, val) in RISK_FLAGS.items()
                     if input_data.get(key, 0) == val]
active_protectors = [label for key, (label, val) in PROTECTIVE_FLAGS.items()
                     if input_data.get(key, 0) == val]

# ══════════════════════════════════════════════════════════════════════════════
#  PAGE LAYOUT
# ══════════════════════════════════════════════════════════════════════════════

st.title("Diabetes Risk Assessment Results")
st.markdown("---")

# ── SECTION 1 · Prediction banner ─────────────────────────────────────────────
col_res, col_gauge = st.columns([2, 1])

with col_res:
    st.markdown(
        f"""
        <div style="background:{risk_color}18; border-left:5px solid {risk_color};
                    padding:20px 24px; border-radius:8px;">
            <h2 style="color:{risk_color}; margin:0;">Your diabetes risk is: {risk_level}</h2>
            <p style="font-size:16px; margin:8px 0 0;">
                Model confidence: <strong>{confidence:.1%}</strong>
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<br>", unsafe_allow_html=True)

    # Recommendations
    if risk_level == "HIGH":
        st.warning(
            "**Recommended actions**\n\n"
            "- Consult a healthcare provider soon\n"
            "- Monitor blood sugar regularly\n"
            "- Consider lifestyle changes (diet, exercise)\n"
            "- Ask your doctor about a formal diabetes screening"
        )
    else:
        st.success(
            "**Keep up the good work**\n\n"
            "- Maintain your current healthy habits\n"
            "- Get regular check-ups annually\n"
            "- Continue monitoring your BMI and blood pressure"
        )

with col_gauge:
    # Probability gauge (simple donut)
    fig, ax = plt.subplots(figsize=(3, 3))
    vals  = [prediction_prob, 1 - prediction_prob]
    colors = ["#e05252" if risk_level == "HIGH" else "#4caf7d", "#444444"]
    ax.pie(vals, colors=colors, startangle=90,
           wedgeprops=dict(width=0.45, edgecolor="white"))
    ax.text(0, 0, f"{prediction_prob:.0%}", ha="center", va="center",
            fontsize=18, fontweight="bold", color=risk_color)
    ax.set_title("Risk probability", fontsize=11)
    fig.patch.set_alpha(0)
    st.pyplot(fig, use_container_width=True)

st.markdown("---")

# ── SECTION 2 · Your risk factors ─────────────────────────────────────────────
st.subheader("Your personal risk profile")

col_risk, col_prot = st.columns(2)

with col_risk:
    st.markdown("**Risk factors present**")
    if active_risks:
        for r in active_risks:
            st.markdown(f"🔴 {r}")
    else:
        st.markdown("✅ No major risk flags detected")

with col_prot:
    st.markdown("**Protective factors present**")
    if active_protectors:
        for p in active_protectors:
            st.markdown(f"🟢 {p}")
    else:
        st.markdown("⚠️ No protective factors detected")

st.markdown("---")

# ── SECTION 3 · Feature importance ───────────────────────────────────────────
st.subheader("What drove this prediction?")
st.caption("Top 10 features the model used — based on XGBoost feature importances")

fig, ax = plt.subplots(figsize=(8, 4))

bar_colors = []
for feat in feat_imp_df["Feature"]:
    if feat in RISK_FLAGS and input_data.get(feat, 0) == 1:
        bar_colors.append("#e05252")   # active risk = red
    elif feat in PROTECTIVE_FLAGS and input_data.get(feat, 0) == 1:
        bar_colors.append("#4caf7d")   # active protector = green
    else:
        bar_colors.append("#7b9ccc")   # neutral = blue

bars = ax.barh(feat_imp_df["Feature"][::-1],
               feat_imp_df["Importance"][::-1],
               color=bar_colors[::-1], edgecolor="white", height=0.6)

ax.set_xlabel("Importance score", fontsize=10)
ax.set_title("Top 10 feature importances", fontsize=12)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.tick_params(left=False)

legend_patches = [
    mpatches.Patch(color="#e05252", label="Risk factor (active)"),
    mpatches.Patch(color="#4caf7d", label="Protective factor (active)"),
    mpatches.Patch(color="#7b9ccc", label="Other feature"),
]
ax.legend(handles=legend_patches, fontsize=9, framealpha=0.4,
          loc="lower right")

fig.tight_layout()
fig.patch.set_alpha(0)
st.pyplot(fig, use_container_width=True)

st.markdown("---")

# ── SECTION 4 · You vs the population ────────────────────────────────────────
st.subheader("How do your metrics compare to the population?")
st.caption("Your values vs. the average diabetic and non-diabetic in the dataset")

LABELS = {
    "BMI":      "BMI",
    "GenHlth":  "General health (1=excellent, 5=poor)",
    "PhysHlth": "Physical health issues (days/month)",
    "MentHlth": "Mental health issues (days/month)",
    "Age":      "Age group (1=18-24 … 13=80+)",
}

compare_rows = []
for feat, label in LABELS.items():
    if feat in input_data and feat in pop_df.columns:
        compare_rows.append({
            "Metric":             label,
            "Your value":         round(input_data[feat], 1),
            "Avg — diabetic":     round(pop_diabetic[feat].mean(), 1),
            "Avg — non-diabetic": round(pop_nondiabetic[feat].mean(), 1),
        })

if compare_rows:
    compare_df = pd.DataFrame(compare_rows).set_index("Metric")

    # Visualise as grouped bar chart
    fig, ax = plt.subplots(figsize=(10, 4))
    x      = np.arange(len(compare_df))
    width  = 0.25

    ax.bar(x - width, compare_df["Your value"],         width, label="You",
           color="#5b8dd9", edgecolor="white")
    ax.bar(x,          compare_df["Avg — diabetic"],    width, label="Avg diabetic",
           color="#e05252", edgecolor="white", alpha=0.8)
    ax.bar(x + width,  compare_df["Avg — non-diabetic"],width, label="Avg non-diabetic",
           color="#4caf7d", edgecolor="white", alpha=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels(compare_df.index, rotation=18, ha="right", fontsize=9)
    ax.set_ylabel("Value", fontsize=10)
    ax.set_title("Your metrics vs. population averages", fontsize=12)
    ax.legend(fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.patch.set_alpha(0)
    st.pyplot(fig, use_container_width=True)

    # Also show as a clean table
    st.dataframe(compare_df, use_container_width=True)

st.markdown("---")

# ── SECTION 5 · BMI spotlight ─────────────────────────────────────────────────
st.subheader("BMI distribution — where do you stand?")

fig, ax = plt.subplots(figsize=(9, 3.5))

bmi_vals_d  = pop_diabetic["BMI"].dropna()
bmi_vals_nd = pop_nondiabetic["BMI"].dropna()
user_bmi    = input_data.get("BMI", None)

ax.hist(bmi_vals_nd, bins=60, alpha=0.5, color="#4caf7d",
        label="Non-diabetic", density=True)
ax.hist(bmi_vals_d,  bins=60, alpha=0.5, color="#e05252",
        label="Diabetic",     density=True)

if user_bmi is not None:
    ax.axvline(user_bmi, color="#5b8dd9", linewidth=2.5,
               linestyle="--", label=f"Your BMI ({user_bmi})")

ax.set_xlabel("BMI", fontsize=10)
ax.set_ylabel("Density", fontsize=10)
ax.set_title("BMI distribution by diabetes status", fontsize=12)
ax.legend(fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.patch.set_alpha(0)
st.pyplot(fig, use_container_width=True)

st.markdown("---")

# ── Footer button ─────────────────────────────────────────────────────────────
if st.button("🔄 Perform new assessment"):
    del st.session_state['results']
    st.switch_page("pages/input_form.py")