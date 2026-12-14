"""
AI-Based Student Performance Prediction System
Class XII Artificial Intelligence Project | Academic Session 2026-27

Dataset: UCI Student Performance (Mathematics), dataset ID 320.
The application attempts to download the public UCI dataset on first run.
If internet is unavailable, it uses a clearly labelled synthetic demonstration
dataset. Synthetic data is for demonstrating the software only and must not be
reported as real student observations.
"""

from pathlib import Path
import io
import zipfile
import urllib.request

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)
CSV_PATH = DATA_DIR / "student-mat.csv"
UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/320/student+performance.zip"

FEATURES = [
    "G1", "G2", "studytime", "failures", "absences",
    "schoolsup", "famsup", "paid", "activities", "health"
]
TARGET = "G3"

def make_demo_data(n=500, seed=42):
    """Create labelled synthetic data only as an offline demonstration fallback."""
    rng = np.random.default_rng(seed)
    g1 = rng.integers(4, 20, n)
    g2 = np.clip(g1 + rng.normal(0.5, 3.0, n), 0, 20).round()
    studytime = rng.integers(1, 5, n)
    failures = rng.choice([0, 1, 2, 3], n, p=[0.78, 0.14, 0.06, 0.02])
    absences = np.clip(rng.poisson(4, n), 0, 25)
    schoolsup = rng.integers(0, 2, n)
    famsup = rng.integers(0, 2, n)
    paid = rng.integers(0, 2, n)
    activities = rng.integers(0, 2, n)
    health = rng.integers(1, 6, n)
    noise = rng.normal(0, 1.8, n)
    g3 = (0.22*g1 + 0.55*g2 + 0.65*studytime - 0.75*failures
          - 0.06*absences + 0.25*schoolsup + 0.18*famsup
          + 0.15*paid + 0.12*activities + 0.08*health + noise)
    g3 = np.clip(np.round(g3), 0, 20)
    return pd.DataFrame({
        "G1": g1, "G2": g2, "studytime": studytime,
        "failures": failures, "absences": absences,
        "schoolsup": schoolsup, "famsup": famsup, "paid": paid,
        "activities": activities, "health": health, "G3": g3
    })

@st.cache_data
def load_dataset():
    if CSV_PATH.exists():
        try:
            return pd.read_csv(CSV_PATH, sep=";"), "UCI public dataset (local copy)"
        except Exception:
            pass
    try:
        request = urllib.request.Request(UCI_ZIP_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=12) as response:
            payload = response.read()
        with zipfile.ZipFile(io.BytesIO(payload)) as zf:
            member = next((n for n in zf.namelist() if n.endswith("student-mat.csv")), None)
            if member is None:
                raise FileNotFoundError("student-mat.csv was not found in the UCI archive.")
            raw = zf.read(member)
        CSV_PATH.write_bytes(raw)
        return pd.read_csv(CSV_PATH, sep=";"), "UCI public dataset (downloaded)"
    except Exception:
        return make_demo_data(), "Synthetic demonstration data (offline fallback)"

@st.cache_resource
def train_model(data):
    clean = data[FEATURES + [TARGET]].dropna().copy()
    X = clean[FEATURES].copy()
    y = clean[TARGET].astype(float)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    model = RandomForestRegressor(
        n_estimators=250, max_depth=8, min_samples_leaf=2, random_state=42
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = {
        "MAE": mean_absolute_error(y_test, predictions),
        "RMSE": mean_squared_error(y_test, predictions) ** 0.5,
        "R2": r2_score(y_test, predictions),
        "n_train": len(X_train),
        "n_test": len(X_test),
    }
    return model, metrics, clean, X_test, y_test, predictions

def performance_band(score):
    if score < 10:
        return "Needs additional support"
    if score < 14:
        return "Developing"
    return "Strong"

st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓", layout="wide")
st.title("🎓 AI-Based Student Performance Prediction System")
st.caption("Class XII Artificial Intelligence Project | Altab Husain | K.V. BHEL | 2026–27")
st.write(
    "This educational application estimates a student's final Mathematics grade "
    "on the UCI dataset's 0–20 scale using earlier academic and study-related information."
)

data, data_source = load_dataset()
model, metrics, clean, X_test, y_test, y_pred = train_model(data)
st.info(f"Dataset status: **{data_source}**. Predictions are estimates, not guarantees.")

with st.sidebar:
    st.header("Enter student information")
    g1 = st.slider("First-period grade (G1)", 0, 20, 11)
    g2 = st.slider("Second-period grade (G2)", 0, 20, 12)
    studytime = st.select_slider(
        "Weekly study time",
        options=[1, 2, 3, 4],
        value=2,
        format_func=lambda x: {1:"Less than 2 hours", 2:"2–5 hours", 3:"5–10 hours", 4:"More than 10 hours"}[x]
    )
    failures = st.selectbox("Past class failures", [0, 1, 2, 3], index=0)
    absences = st.number_input("School absences", min_value=0, max_value=93, value=3)
    schoolsup = st.selectbox("Extra school support", ["No", "Yes"])
    famsup = st.selectbox("Family educational support", ["No", "Yes"])
    paid = st.selectbox("Extra paid classes", ["No", "Yes"])
    activities = st.selectbox("Extra-curricular activities", ["No", "Yes"])
    health = st.slider("Self-reported health (1 = poor, 5 = very good)", 1, 5, 4)
    predict_button = st.button("Predict performance", type="primary", use_container_width=True)

if predict_button:
    row = pd.DataFrame([{
        "G1": g1, "G2": g2, "studytime": studytime, "failures": failures,
        "absences": absences, "schoolsup": int(schoolsup == "Yes"),
        "famsup": int(famsup == "Yes"), "paid": int(paid == "Yes"),
        "activities": int(activities == "Yes"), "health": health
    }], columns=FEATURES)
    predicted = float(np.clip(model.predict(row)[0], 0, 20))
    left, right = st.columns(2)
    left.metric("Estimated final grade", f"{predicted:.1f} / 20")
    right.metric("Performance band", performance_band(predicted))
    st.progress(int(round(predicted / 20 * 100)))
    st.subheader("Suggestions for improvement")
    suggestions = []
    if studytime <= 2:
        suggestions.append("Build a consistent weekly study timetable and increase focused revision gradually.")
    if absences >= 8:
        suggestions.append("Improve attendance and revise lessons missed during absences.")
    if g2 < 10:
        suggestions.append("Review difficult topics from the previous term and seek teacher feedback.")
    if failures > 0:
        suggestions.append("Identify the topics causing difficulty and practise them with support.")
    if schoolsup == "No" and predicted < 10:
        suggestions.append("Consider asking the teacher about additional academic support.")
    if not suggestions:
        suggestions.append("Maintain consistent study habits, practise questions and review progress regularly.")
    for item in suggestions:
        st.write("• " + item)
    st.caption("The band is a simple project interpretation of the predicted 0–20 score, not an official school grade.")

st.divider()
st.header("Model evaluation")
m1, m2, m3 = st.columns(3)
m1.metric("Mean Absolute Error", f"{metrics['MAE']:.2f}")
m2.metric("Root Mean Squared Error", f"{metrics['RMSE']:.2f}")
m3.metric("R² score", f"{metrics['R2']:.2f}")
st.caption(
    f"Evaluation uses a held-out test set: {metrics['n_test']} records; "
    f"training set: {metrics['n_train']} records. Metrics are calculated when the app starts."
)

chart_col1, chart_col2 = st.columns(2)
with chart_col1:
    st.subheader("Actual vs predicted grades")
    fig, ax = plt.subplots()
    ax.scatter(y_test, y_pred, alpha=0.65)
    ax.plot([0, 20], [0, 20], linestyle="--")
    ax.set_xlabel("Actual grade (G3)")
    ax.set_ylabel("Predicted grade")
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 20)
    st.pyplot(fig)
    plt.close(fig)
with chart_col2:
    st.subheader("Feature importance")
    importance = pd.Series(model.feature_importances_, index=FEATURES).sort_values()
    fig, ax = plt.subplots()
    importance.plot(kind="barh", ax=ax)
    ax.set_xlabel("Relative importance")
    st.pyplot(fig)
    plt.close(fig)

st.subheader("Dataset overview")
c1, c2, c3 = st.columns(3)
c1.metric("Records", f"{len(clean)}")
c2.metric("Input features", f"{len(FEATURES)}")
c3.metric("Target", "G3 (0–20)")
st.dataframe(clean[FEATURES + [TARGET]].head(10), use_container_width=True)

with st.expander("Important notes and limitations"):
    st.write(
        "- The UCI dataset describes students from two Portuguese schools; it may not represent every school or country.\n"
        "- G1 and G2 are earlier-period grades. They are useful predictors when those grades are already known, "
        "but the model is less suitable before any term grades exist.\n"
        "- The dataset does not contain attendance percentage; it records number of absences.\n"
        "- If the UCI file cannot be downloaded, the app uses generated synthetic demonstration data. "
        "Check the dataset status message before interpreting any metrics.\n"
        "- Predictions can be inaccurate and should never be used to label, punish or make high-stakes decisions about students."
    )
