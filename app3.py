.import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    precision_recall_curve
)

from xgboost import XGBClassifier

# ------------------------------------------------
# PAGE CONFIG
# ------------------------------------------------
st.set_page_config(page_title="Credit Card Fraud Detection", layout="wide")

st.title("💳 Credit Card Fraud Detection")
st.write("XGBoost | Imbalanced Dataset | Threshold Tuning")

# ------------------------------------------------
# LOAD DATA
# ------------------------------------------------
@st.cache_data
def load_data():
    return pd.read_csv("creditcard.csv")

data = load_data()

# ------------------------------------------------
# DATA OVERVIEW
# ------------------------------------------------
st.subheader("📊 Dataset Overview")
st.write(data.head())

st.bar_chart(data["Class"].value_counts())

# ------------------------------------------------
# SPLIT FEATURES & TARGET
# ------------------------------------------------
X = data.drop("Class", axis=1)
y = data["Class"]

# ------------------------------------------------
# TRAIN TEST SPLIT
# ------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# ------------------------------------------------
# PREPROCESSING
# ------------------------------------------------
preprocessor = ColumnTransformer(
    [("num", StandardScaler(), ["Amount"])],
    remainder="passthrough"
)

X_train_scaled = preprocessor.fit_transform(X_train)
X_test_scaled = preprocessor.transform(X_test)

# ------------------------------------------------
# HANDLE IMBALANCE
# ------------------------------------------------
scale_pos_weight = y_train.value_counts()[0] / y_train.value_counts()[1]

# ------------------------------------------------
# TRAIN MODEL
# ------------------------------------------------
@st.cache_resource
def train_model(X, y, weight):
    model = XGBClassifier(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=weight,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )
    model.fit(X, y)
    return model

xgb = train_model(X_train_scaled, y_train, scale_pos_weight)

# ------------------------------------------------
# PREDICTIONS
# ------------------------------------------------
y_proba = xgb.predict_proba(X_test_scaled)[:, 1]

# ------------------------------------------------
# THRESHOLD SLIDER (USER CONTROL)
# ------------------------------------------------
st.sidebar.header("⚙️ Threshold Control")

threshold = st.sidebar.slider(
    "Classification Threshold",
    min_value=0.10,
    max_value=0.99,
    value=0.45,
    step=0.01
)

y_pred = (y_proba >= threshold).astype(int)

# ------------------------------------------------
# METRICS
# ------------------------------------------------
st.subheader("📈 Model Performance")

c1, c2, c3 = st.columns(3)
c1.metric("Precision", f"{precision_score(y_test, y_pred):.3f}")
c2.metric("Recall", f"{recall_score(y_test, y_pred):.3f}")
c3.metric("F1 Score", f"{f1_score(y_test, y_pred):.3f}")

# ------------------------------------------------
# CONFUSION MATRIX
# ------------------------------------------------
st.subheader("🧩 Confusion Matrix")

cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots()
ax.imshow(cm)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title("Confusion Matrix")
st.pyplot(fig)

# ------------------------------------------------
# PRECISION-RECALL CURVE
# ------------------------------------------------
st.subheader("📉 Precision–Recall Curve")

precision, recall, thresholds = precision_recall_curve(y_test, y_proba)

fig, ax = plt.subplots()
ax.plot(thresholds, precision[:-1], label="Precision")
ax.plot(thresholds, recall[:-1], label="Recall")
ax.set_xlabel("Threshold")
ax.set_ylabel("Score")
ax.legend()
st.pyplot(fig)

# ------------------------------------------------
# FEATURE IMPORTANCE
# ------------------------------------------------
st.subheader("⭐ Feature Importance")

fig, ax = plt.subplots()
ax.plot(xgb.feature_importances_)
ax.set_xlabel("Feature Index")
ax.set_ylabel("Importance")
ax.set_title("XGBoost Feature Importance")
st.pyplot(fig)

# ------------------------------------------------
# CLASSIFICATION REPORT
# ------------------------------------------------
st.subheader("📄 Classification Report (Styled)")

# Convert classification report to DataFrame
report_dict = classification_report(
    y_test,
    y_pred,
    output_dict=True
)

report_df = pd.DataFrame(report_dict).T.round(3)

# ---------------------------------------------
# Styling Functions
# ---------------------------------------------
def color_metrics(val):
    if isinstance(val, float):
        if val >= 0.90:
            return "background-color: #c6f6d5; color: black"   # Green
        elif val >= 0.75:
            return "background-color: #fefcbf; color: black"   # Yellow
        else:
            return "background-color: #fed7d7; color: black"   # Red
    return ""

def highlight_fraud(row):
    if row.name == "1":
        return ["background-color: #fff5f5; font-weight: bold"] * len(row)
    return [""] * len(row)

# ---------------------------------------------
# Apply Styling
# ---------------------------------------------
styled_report = (
    report_df.style
    .applymap(color_metrics, subset=["precision", "recall", "f1-score"])
    .apply(highlight_fraud, axis=1)
    .format({
        "precision": "{:.3f}",
        "recall": "{:.3f}",
        "f1-score": "{:.3f}",
        "support": "{:.0f}"
    })
    .set_properties(**{
        "text-align": "center",
        "font-size": "14px",
        "border": "1px solid #e5e7eb"
    })
    .set_table_styles([
        {
            "selector": "th",
            "props": [
                ("background-color", "#1f2937"),
                ("color", "white"),
                ("font-size", "14px"),
                ("text-align", "center")
            ]
        },
        {
            "selector": "td",
            "props": [
                ("padding", "8px")
            ]
        }
    ])
)

st.dataframe(styled_report, use_container_width=True)
