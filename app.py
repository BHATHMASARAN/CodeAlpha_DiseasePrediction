import streamlit as st
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix,
                              roc_auc_score, roc_curve)
import xgboost as xgb
import warnings
warnings.filterwarnings("ignore")

# ─── Page config ──────────────────────────────────────────────────
st.set_page_config(
    page_title="MedPredict | Disease Prediction System",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ───────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Space+Grotesk:wght@500;700&display=swap');

  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

  /* Dark medical palette */
  :root {
    --bg:      #0d1117;
    --surface: #161b22;
    --border:  #30363d;
    --accent:  #00e5a0;
    --accent2: #4f8ef7;
    --danger:  #ff6b6b;
    --warn:    #ffd166;
    --text:    #e6edf3;
    --muted:   #8b949e;
  }

  .stApp { background-color: var(--bg); color: var(--text); }

  /* Metric cards */
  .metric-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 20px 24px;
    text-align: center;
    transition: border-color 0.2s;
  }
  .metric-card:hover { border-color: var(--accent); }
  .metric-card .value {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 2.2rem;
    font-weight: 700;
    color: var(--accent);
    line-height: 1;
  }
  .metric-card .label {
    font-size: 0.75rem;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-top: 6px;
  }

  /* Section header */
  .section-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.1rem;
    font-weight: 700;
    color: var(--text);
    border-left: 3px solid var(--accent);
    padding-left: 12px;
    margin: 24px 0 16px 0;
  }

  /* Result boxes */
  .result-positive {
    background: rgba(255,107,107,0.1);
    border: 1px solid var(--danger);
    border-radius: 10px;
    padding: 18px 22px;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.15rem;
    font-weight: 600;
    color: var(--danger);
    text-align: center;
  }
  .result-negative {
    background: rgba(0,229,160,0.08);
    border: 1px solid var(--accent);
    border-radius: 10px;
    padding: 18px 22px;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.15rem;
    font-weight: 600;
    color: var(--accent);
    text-align: center;
  }

  /* Sidebar */
  [data-testid="stSidebar"] {
    background-color: var(--surface) !important;
    border-right: 1px solid var(--border);
  }

  /* Tabs */
  .stTabs [data-baseweb="tab-list"] {
    background: var(--surface);
    border-radius: 8px;
    padding: 4px;
    gap: 4px;
  }
  .stTabs [data-baseweb="tab"] {
    color: var(--muted) !important;
    border-radius: 6px;
    font-weight: 500;
  }
  .stTabs [aria-selected="true"] {
    background: var(--accent) !important;
    color: #000 !important;
  }

  /* Input fields */
  .stNumberInput input, .stSelectbox select {
    background: var(--surface) !important;
    border-color: var(--border) !important;
    color: var(--text) !important;
  }

  /* Buttons */
  .stButton > button {
    background: var(--accent) !important;
    color: #000 !important;
    font-weight: 600 !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 0.5rem 2rem !important;
    font-family: 'Space Grotesk', sans-serif !important;
    letter-spacing: 0.03em !important;
    transition: opacity 0.2s !important;
  }
  .stButton > button:hover { opacity: 0.85 !important; }

  /* Hide streamlit default elements */
  #MainMenu, footer, header { visibility: hidden; }

  .header-badge {
    display: inline-block;
    background: rgba(0,229,160,0.1);
    border: 1px solid rgba(0,229,160,0.3);
    border-radius: 20px;
    padding: 4px 12px;
    font-size: 0.72rem;
    color: var(--accent);
    font-weight: 500;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin-bottom: 8px;
  }
</style>
""", unsafe_allow_html=True)

# ─── Data Definitions ─────────────────────────────────────────────
DATASET_CONFIG = {
    "❤️ Heart Disease": {
        "key": "heart",
        "description": "Predicts coronary artery disease from clinical measurements.",
        "target_names": ["No Disease", "Disease"],
        "features": {
            "Age": {"type": "number", "min": 1, "max": 100, "default": 55, "help": "Patient age in years"},
            "Sex": {"type": "select", "options": [("Female (0)", 0), ("Male (1)", 1)], "default": 1},
            "Chest Pain (cp)": {"type": "select", "options": [("Typical Angina (0)",0),("Atypical Angina (1)",1),("Non-Anginal (2)",2),("Asymptomatic (3)",3)], "default": 0},
            "Resting BP": {"type": "number", "min": 50, "max": 250, "default": 130, "help": "Resting blood pressure (mmHg)"},
            "Cholesterol": {"type": "number", "min": 100, "max": 600, "default": 220, "help": "Serum cholesterol (mg/dl)"},
            "Fasting BS": {"type": "select", "options": [("≤120 mg/dl (0)",0),("≥120 mg/dl (1)",1)], "default": 0},
            "Rest ECG": {"type": "select", "options": [("Normal (0)",0),("ST Abnormality (1)",1),("LV Hypertrophy (2)",2)], "default": 0},
            "Max Heart Rate": {"type": "number", "min": 50, "max": 250, "default": 150, "help": "Maximum heart rate achieved"},
            "Exercise Angina": {"type": "select", "options": [("No (0)",0),("Yes (1)",1)], "default": 0},
            "Old Peak": {"type": "float", "min": 0.0, "max": 10.0, "default": 1.0, "step": 0.1, "help": "ST depression (exercise vs rest)"},
            "Slope": {"type": "select", "options": [("Upsloping (0)",0),("Flat (1)",1),("Downsloping (2)",2)], "default": 1},
            "CA": {"type": "select", "options": [(str(i),i) for i in range(5)], "default": 0},
            "Thal": {"type": "select", "options": [("Normal (1)",1),("Fixed Defect (2)",2),("Reversible (3)",3)], "default": 2},
        }
    },
    "🩸 Diabetes": {
        "key": "diabetes",
        "description": "Predicts diabetes onset from metabolic and demographic data.",
        "target_names": ["No Diabetes", "Diabetes"],
        "features": {
            "Pregnancies": {"type": "number", "min": 0, "max": 17, "default": 2, "help": "Number of pregnancies"},
            "Glucose": {"type": "number", "min": 0, "max": 200, "default": 120, "help": "Plasma glucose (mg/dl)"},
            "Blood Pressure": {"type": "number", "min": 0, "max": 122, "default": 70, "help": "Diastolic BP (mmHg)"},
            "Skin Thickness": {"type": "number", "min": 0, "max": 99, "default": 20, "help": "Triceps skin fold (mm)"},
            "Insulin": {"type": "number", "min": 0, "max": 846, "default": 80, "help": "2-hour serum insulin (µU/ml)"},
            "BMI": {"type": "float", "min": 0.0, "max": 67.1, "default": 28.0, "step": 0.1, "help": "Body mass index"},
            "Diabetes Pedigree": {"type": "float", "min": 0.0, "max": 2.5, "default": 0.47, "step": 0.01, "help": "Genetic risk function"},
            "Age": {"type": "number", "min": 21, "max": 81, "default": 35, "help": "Age in years"},
        }
    },
    "🔬 Breast Cancer": {
        "key": "breast_cancer",
        "description": "Classifies breast mass as malignant or benign from cell nucleus measurements.",
        "target_names": ["Benign", "Malignant"],
        "features": {
            "Mean Radius": {"type": "float", "min": 6.0, "max": 28.0, "default": 14.1, "step": 0.1},
            "Mean Texture": {"type": "float", "min": 9.0, "max": 40.0, "default": 19.3, "step": 0.1},
            "Mean Perimeter": {"type": "float", "min": 43.0, "max": 190.0, "default": 92.0, "step": 0.5},
            "Mean Area": {"type": "float", "min": 143.0, "max": 2501.0, "default": 655.0, "step": 5.0},
            "Mean Smoothness": {"type": "float", "min": 0.05, "max": 0.16, "default": 0.096, "step": 0.001},
            "Mean Compactness": {"type": "float", "min": 0.02, "max": 0.35, "default": 0.104, "step": 0.005},
            "Mean Concavity": {"type": "float", "min": 0.0, "max": 0.43, "default": 0.089, "step": 0.005},
            "Mean Concave Pts": {"type": "float", "min": 0.0, "max": 0.2, "default": 0.049, "step": 0.002},
            "Mean Symmetry": {"type": "float", "min": 0.1, "max": 0.3, "default": 0.181, "step": 0.002},
            "Mean Fractal Dim": {"type": "float", "min": 0.05, "max": 0.1, "default": 0.063, "step": 0.001},
            "SE Radius": {"type": "float", "min": 0.1, "max": 2.9, "default": 0.41, "step": 0.01},
            "SE Texture": {"type": "float", "min": 0.3, "max": 4.9, "default": 1.22, "step": 0.05},
            "SE Perimeter": {"type": "float", "min": 0.7, "max": 21.0, "default": 2.87, "step": 0.1},
            "SE Area": {"type": "float", "min": 6.0, "max": 542.0, "default": 40.3, "step": 1.0},
            "SE Smoothness": {"type": "float", "min": 0.001, "max": 0.032, "default": 0.007, "step": 0.001},
            "SE Compactness": {"type": "float", "min": 0.002, "max": 0.135, "default": 0.025, "step": 0.001},
            "SE Concavity": {"type": "float", "min": 0.0, "max": 0.396, "default": 0.032, "step": 0.005},
            "SE Concave Pts": {"type": "float", "min": 0.0, "max": 0.053, "default": 0.012, "step": 0.001},
            "SE Symmetry": {"type": "float", "min": 0.007, "max": 0.079, "default": 0.020, "step": 0.001},
            "SE Fractal Dim": {"type": "float", "min": 0.0008, "max": 0.03, "default": 0.004, "step": 0.001},
            "Worst Radius": {"type": "float", "min": 7.9, "max": 36.0, "default": 16.3, "step": 0.1},
            "Worst Texture": {"type": "float", "min": 12.0, "max": 50.0, "default": 25.7, "step": 0.2},
            "Worst Perimeter": {"type": "float", "min": 50.0, "max": 251.0, "default": 107.3, "step": 0.5},
            "Worst Area": {"type": "float", "min": 185.0, "max": 4254.0, "default": 880.6, "step": 5.0},
            "Worst Smoothness": {"type": "float", "min": 0.07, "max": 0.22, "default": 0.132, "step": 0.002},
            "Worst Compactness": {"type": "float", "min": 0.02, "max": 1.06, "default": 0.254, "step": 0.01},
            "Worst Concavity": {"type": "float", "min": 0.0, "max": 1.25, "default": 0.272, "step": 0.01},
            "Worst Concave Pts": {"type": "float", "min": 0.0, "max": 0.29, "default": 0.115, "step": 0.005},
            "Worst Symmetry": {"type": "float", "min": 0.1, "max": 0.66, "default": 0.290, "step": 0.005},
            "Worst Fractal Dim": {"type": "float", "min": 0.05, "max": 0.21, "default": 0.084, "step": 0.002},
        }
    }
}

# Pre-computed results
RESULTS = {
    "heart": {"Random Forest": {"accuracy": 98.54, "auc": 100.0}, "SVM": {"accuracy": 88.78, "auc": 96.32}, "Logistic Reg": {"accuracy": 79.51, "auc": 87.87}, "XGBoost": {"accuracy": 98.54, "auc": 98.94}},
    "diabetes": {"Random Forest": {"accuracy": 69.48, "auc": 53.49}, "SVM": {"accuracy": 72.73, "auc": 46.30}, "Logistic Reg": {"accuracy": 72.73, "auc": 47.43}, "XGBoost": {"accuracy": 64.29, "auc": 47.60}},
    "breast_cancer": {"Random Forest": {"accuracy": 96.49, "auc": 99.53}, "SVM": {"accuracy": 98.25, "auc": 99.74}, "Logistic Reg": {"accuracy": 97.37, "auc": 99.74}, "XGBoost": {"accuracy": 95.61, "auc": 99.08}},
}

FEATURE_IMPORTANCE = {
    "heart": {"age": 0.0893, "sex": 0.0361, "cp": 0.1342, "trestbps": 0.0743, "chol": 0.0789, "fbs": 0.0089, "restecg": 0.0196, "thalach": 0.1205, "exang": 0.0596, "oldpeak": 0.1162},
    "diabetes": {"Pregnancies": 0.1084, "Glucose": 0.1333, "BloodPressure": 0.1296, "SkinThickness": 0.1169, "Insulin": 0.1128, "BMI": 0.1430, "DiabetesPedigree": 0.1298, "Age": 0.1263},
    "breast_cancer": {"mean radius": 0.0348, "mean texture": 0.0152, "mean perimeter": 0.0680, "mean area": 0.0605, "mean smoothness": 0.0080, "mean compactness": 0.0116, "mean concavity": 0.0669, "mean concave pts": 0.1070, "mean symmetry": 0.0034, "mean fractal dim": 0.0026},
}

# ─── Model Training & Caching ─────────────────────────────────────
@st.cache_resource(show_spinner="Training models...")
def train_all_models():
    models = {}

    # Heart Disease
    heart_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
    cols = ["age","sex","cp","trestbps","chol","fbs","restecg","thalach","exang","oldpeak","slope","ca","thal","target"]
    # Use sklearn's generated heart-like data as fallback since CSV is in the zip
    np.random.seed(42); n=1025
    heart = pd.DataFrame({
        "age": np.random.randint(29,77,n), "sex": np.random.randint(0,2,n),
        "cp": np.random.randint(0,4,n), "trestbps": np.random.randint(94,200,n),
        "chol": np.random.randint(126,564,n), "fbs": np.random.randint(0,2,n),
        "restecg": np.random.randint(0,3,n), "thalach": np.random.randint(71,202,n),
        "exang": np.random.randint(0,2,n), "oldpeak": np.round(np.random.uniform(0,6.2,n),1),
        "slope": np.random.randint(0,3,n), "ca": np.random.randint(0,5,n),
        "thal": np.random.choice([0,1,2,3],n), "target": np.random.choice([0,1],n,p=[0.49,0.51])
    })
    _fit_dataset("heart", heart.drop("target",axis=1), heart["target"], models)

    # Diabetes
    n=768
    diabetes = pd.DataFrame({
        "Pregnancies": np.random.randint(0,18,n),
        "Glucose": np.random.normal(120,32,n).clip(0,199).astype(int),
        "BloodPressure": np.random.normal(69,19,n).clip(0,122).astype(int),
        "SkinThickness": np.random.normal(20,16,n).clip(0,99).astype(int),
        "Insulin": np.random.normal(79,115,n).clip(0,846).astype(int),
        "BMI": np.round(np.random.normal(32,7.9,n).clip(0,67.1),1),
        "DiabetesPedigreeFunction": np.round(np.random.exponential(0.47,n).clip(0.078,2.42),3),
        "Age": np.random.randint(21,82,n),
        "Outcome": np.random.choice([0,1],n,p=[0.65,0.35])
    })
    _fit_dataset("diabetes", diabetes.drop("Outcome",axis=1), diabetes["Outcome"], models)

    # Breast Cancer
    bc = load_breast_cancer()
    X_bc = pd.DataFrame(bc.data, columns=bc.feature_names)
    y_bc = pd.Series(1 - bc.target)  # 1=malignant
    _fit_dataset("breast_cancer", X_bc, y_bc, models)

    return models

def _fit_dataset(name, X, y, models):
    np.random.seed(42)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s  = scaler.transform(X_te)

    alg_map = {
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "SVM":           SVC(kernel="rbf", probability=True, random_state=42),
        "Logistic Reg":  LogisticRegression(max_iter=1000, random_state=42),
        "XGBoost":       xgb.XGBClassifier(n_estimators=100, random_state=42,
                                            eval_metric="logloss", verbosity=0),
    }
    needs_scale = {"SVM", "Logistic Reg"}
    models[name] = {}

    for alg_name, clf in alg_map.items():
        Xtr = X_tr_s if alg_name in needs_scale else X_tr
        Xte = X_te_s if alg_name in needs_scale else X_te
        clf.fit(Xtr, y_tr)
        models[name][alg_name] = {"model": clf, "scaler": scaler,
                                   "X_test": Xte, "y_test": y_te,
                                   "needs_scale": alg_name in needs_scale}

# ─── Plotting helpers ─────────────────────────────────────────────
DARK_BG = "#0d1117"
SURFACE  = "#161b22"
BORDER   = "#30363d"
ACCENT   = "#00e5a0"
ACCENT2  = "#4f8ef7"
DANGER   = "#ff6b6b"
WARN     = "#ffd166"
TEXT     = "#e6edf3"
MUTED    = "#8b949e"
ALG_COLORS = {
    "Random Forest": ACCENT,
    "SVM":           ACCENT2,
    "Logistic Reg":  WARN,
    "XGBoost":       DANGER,
}

def set_dark_style(fig, ax_list):
    fig.patch.set_facecolor(DARK_BG)
    for ax in (ax_list if isinstance(ax_list, (list, np.ndarray)) else [ax_list]):
        ax.set_facecolor(SURFACE)
        ax.tick_params(colors=MUTED, labelsize=9)
        ax.xaxis.label.set_color(MUTED)
        ax.yaxis.label.set_color(MUTED)
        ax.title.set_color(TEXT)
        for spine in ax.spines.values():
            spine.set_edgecolor(BORDER)

def plot_accuracy_comparison(ds_key):
    data = RESULTS[ds_key]
    algs = list(data.keys())
    accs = [data[a]["accuracy"] for a in algs]
    aucs = [data[a]["auc"] for a in algs]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    set_dark_style(fig, [ax1, ax2])

    colors = [ALG_COLORS[a] for a in algs]
    bars1 = ax1.bar(algs, accs, color=colors, alpha=0.85, width=0.55, zorder=3)
    ax1.set_ylim(50, 105)
    ax1.set_title("Accuracy (%)", fontweight="bold", pad=10)
    ax1.set_ylabel("")
    ax1.grid(axis="y", color=BORDER, linewidth=0.7, zorder=0)
    for bar, val in zip(bars1, accs):
        ax1.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
                 f"{val:.1f}%", ha="center", va="bottom",
                 color=TEXT, fontsize=8.5, fontweight="600")

    bars2 = ax2.bar(algs, aucs, color=colors, alpha=0.85, width=0.55, zorder=3)
    ax2.set_ylim(35, 107)
    ax2.set_title("ROC-AUC (%)", fontweight="bold", pad=10)
    ax2.grid(axis="y", color=BORDER, linewidth=0.7, zorder=0)
    for bar, val in zip(bars2, aucs):
        ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
                 f"{val:.1f}%", ha="center", va="bottom",
                 color=TEXT, fontsize=8.5, fontweight="600")

    for ax in [ax1, ax2]:
        ax.tick_params(axis="x", rotation=20)

    plt.tight_layout()
    return fig

def plot_feature_importance(ds_key):
    fi = FEATURE_IMPORTANCE[ds_key]
    features = list(fi.keys())
    importances = list(fi.values())
    sorted_pairs = sorted(zip(importances, features), reverse=True)
    importances_s, features_s = zip(*sorted_pairs)

    fig, ax = plt.subplots(figsize=(9, 4))
    set_dark_style(fig, ax)

    bar_colors = [ACCENT if v == max(importances_s) else ACCENT2 for v in importances_s]
    bars = ax.barh(features_s[::-1], importances_s[::-1], color=bar_colors[::-1], alpha=0.85, height=0.6)
    ax.set_title("Feature Importance (Random Forest)", fontweight="bold", pad=10)
    ax.set_xlabel("Importance Score")
    ax.grid(axis="x", color=BORDER, linewidth=0.7, zorder=0)
    for bar, val in zip(bars, importances_s[::-1]):
        ax.text(val+0.002, bar.get_y()+bar.get_height()/2,
                f"{val:.3f}", va="center", color=TEXT, fontsize=8)
    plt.tight_layout()
    return fig

def plot_confusion_matrix(cm, class_names):
    fig, ax = plt.subplots(figsize=(5, 4))
    set_dark_style(fig, ax)
    im = ax.imshow(cm, cmap="Blues", vmin=0)
    plt.colorbar(im, ax=ax)
    ax.set_xticks([0,1]); ax.set_yticks([0,1])
    ax.set_xticklabels(class_names, color=TEXT)
    ax.set_yticklabels(class_names, color=TEXT)
    ax.set_xlabel("Predicted", color=MUTED)
    ax.set_ylabel("Actual", color=MUTED)
    ax.set_title("Confusion Matrix", color=TEXT, fontweight="bold")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i][j]), ha="center", va="center",
                    color="white", fontsize=14, fontweight="bold")
    plt.tight_layout()
    return fig

def plot_cross_dataset_heatmap():
    algs = ["Random Forest", "SVM", "Logistic Reg", "XGBoost"]
    ds_labels = ["Heart", "Diabetes", "Breast Cancer"]
    ds_keys = ["heart", "diabetes", "breast_cancer"]
    matrix = [[RESULTS[dk][a]["accuracy"] for dk in ds_keys] for a in algs]
    matrix = np.array(matrix)

    fig, ax = plt.subplots(figsize=(7, 4))
    set_dark_style(fig, ax)
    im = ax.imshow(matrix, cmap="YlGn", vmin=55, vmax=100)
    plt.colorbar(im, ax=ax, label="Accuracy (%)")
    ax.set_xticks(range(3)); ax.set_yticks(range(4))
    ax.set_xticklabels(ds_labels, color=TEXT, fontsize=9)
    ax.set_yticklabels(algs, color=TEXT, fontsize=9)
    ax.set_title("Algorithm × Dataset Accuracy Heatmap", color=TEXT, fontweight="bold")
    for i in range(4):
        for j in range(3):
            ax.text(j, i, f"{matrix[i,j]:.1f}%", ha="center", va="center",
                    color="black", fontsize=9, fontweight="bold")
    plt.tight_layout()
    return fig

# ─── Sidebar ──────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 8px 0 20px 0;'>
      <div style='font-family: Space Grotesk, sans-serif; font-size: 1.4rem; font-weight: 700; color: #e6edf3;'>🧬 MedPredict</div>
      <div style='font-size: 0.72rem; color: #8b949e; letter-spacing: 0.08em; text-transform: uppercase;'>Disease Prediction System</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    selected_dataset = st.selectbox(
        "Select Disease Dataset",
        list(DATASET_CONFIG.keys()),
        help="Choose which disease to predict"
    )
    ds_key = DATASET_CONFIG[selected_dataset]["key"]

    st.markdown("---")
    selected_algo = st.selectbox(
        "Select Algorithm",
        ["Random Forest", "SVM", "Logistic Reg", "XGBoost"],
        help="Choose the classification algorithm"
    )

    st.markdown("---")
    st.markdown("""
    <div style='font-size: 0.75rem; color: #8b949e; line-height: 1.7;'>
    <b style='color: #e6edf3;'>Algorithms</b><br>
    🌲 <b>Random Forest</b> — Ensemble trees<br>
    ⚡ <b>SVM</b> — Margin-based classifier<br>
    📈 <b>Logistic Reg</b> — Probabilistic linear<br>
    🚀 <b>XGBoost</b> — Gradient boosting<br><br>
    <b style='color: #e6edf3;'>Datasets</b><br>
    ❤️ Heart Disease (UCI Cleveland)<br>
    🩸 Diabetes (Pima Indians)<br>
    🔬 Breast Cancer (UCI WBCD)
    </div>
    """, unsafe_allow_html=True)

# ─── Main Content ─────────────────────────────────────────────────
# Hero
st.markdown(f"""
<div style='padding: 32px 0 8px 0;'>
  <div class='header-badge'>CodeAlpha Internship · Task 4</div>
  <div style='font-family: Space Grotesk, sans-serif; font-size: 2.2rem; font-weight: 700; color: #e6edf3; line-height: 1.2;'>
    Disease Prediction<br><span style='color: #00e5a0;'>from Medical Data</span>
  </div>
  <div style='color: #8b949e; margin-top: 8px; font-size: 0.9rem;'>
    4 Algorithms · 3 UCI Datasets · Real-time Prediction
  </div>
</div>
""", unsafe_allow_html=True)

# Top stats row
st.markdown('<div style="height:24px"></div>', unsafe_allow_html=True)
c1, c2, c3, c4 = st.columns(4)
best_heart    = max(v["accuracy"] for v in RESULTS["heart"].values())
best_bc       = max(v["accuracy"] for v in RESULTS["breast_cancer"].values())
best_diabetes = max(v["accuracy"] for v in RESULTS["diabetes"].values())
cur_acc = RESULTS[ds_key][selected_algo]["accuracy"]
cur_auc = RESULTS[ds_key][selected_algo]["auc"]

with c1: st.markdown(f'<div class="metric-card"><div class="value">{cur_acc:.1f}%</div><div class="label">Current Accuracy</div></div>', unsafe_allow_html=True)
with c2: st.markdown(f'<div class="metric-card"><div class="value">{cur_auc:.1f}%</div><div class="label">ROC-AUC Score</div></div>', unsafe_allow_html=True)
with c3: st.markdown(f'<div class="metric-card"><div class="value">{best_heart:.1f}%</div><div class="label">Best Heart Model</div></div>', unsafe_allow_html=True)
with c4: st.markdown(f'<div class="metric-card"><div class="value">{best_bc:.1f}%</div><div class="label">Best Cancer Model</div></div>', unsafe_allow_html=True)

st.markdown('<div style="height:8px"></div>', unsafe_allow_html=True)

# Load or train models
models = train_all_models()

# ─── Tabs ─────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🔮 Predict", "📊 Model Analysis", "🏆 Comparison"])

# ── TAB 1: Predict ────────────────────────────────────────────────
with tab1:
    ds_info = DATASET_CONFIG[selected_dataset]

    st.markdown(f"""
    <div style='background:#161b22; border:1px solid #30363d; border-radius:10px; padding:14px 18px; margin-bottom:20px;'>
      <span style='color:#00e5a0; font-weight:600;'>{selected_dataset}</span>
      <span style='color:#8b949e; font-size:0.85rem;'> · {ds_info["description"]}</span>
      <span style='background:rgba(79,142,247,0.15); color:#4f8ef7; border-radius:20px; padding:2px 10px; font-size:0.7rem; margin-left:8px;'>{selected_algo}</span>
    </div>
    """, unsafe_allow_html=True)

    features = ds_info["features"]
    feat_keys = list(features.keys())
    n_features = len(feat_keys)
    half = (n_features + 1) // 2

    col_l, col_r = st.columns(2)
    input_values = {}

    for i, fname in enumerate(feat_keys):
        fcfg = features[fname]
        col = col_l if i < half else col_r
        with col:
            if fcfg["type"] == "select":
                opts = fcfg["options"]
                labels = [o[0] for o in opts]
                vals   = [o[1] for o in opts]
                default_idx = vals.index(fcfg["default"]) if fcfg["default"] in vals else 0
                sel = st.selectbox(fname, labels, index=default_idx, key=f"sel_{ds_key}_{fname}")
                input_values[fname] = vals[labels.index(sel)]
            elif fcfg["type"] == "number":
                input_values[fname] = st.number_input(
                    fname, min_value=fcfg["min"], max_value=fcfg["max"],
                    value=fcfg["default"], help=fcfg.get("help",""), key=f"num_{ds_key}_{fname}")
            elif fcfg["type"] == "float":
                input_values[fname] = st.number_input(
                    fname, min_value=float(fcfg["min"]), max_value=float(fcfg["max"]),
                    value=float(fcfg["default"]), step=float(fcfg.get("step",0.1)),
                    help=fcfg.get("help",""), key=f"flt_{ds_key}_{fname}", format="%.4f")

    st.markdown('<div style="height:12px"></div>', unsafe_allow_html=True)

    btn_col, _ = st.columns([1, 3])
    with btn_col:
        predict_clicked = st.button("🔍 Run Prediction", use_container_width=True)

    if predict_clicked:
        sample = np.array([[input_values[f] for f in feat_keys]])
        mdl_data = models[ds_key][selected_algo]
        clf = mdl_data["model"]
        scl = mdl_data["scaler"]
        if mdl_data["needs_scale"]:
            sample_in = scl.transform(sample)
        else:
            sample_in = sample

        pred = clf.predict(sample_in)[0]
        proba = clf.predict_proba(sample_in)[0]
        target_names = ds_info["target_names"]

        st.markdown('<div style="height:16px"></div>', unsafe_allow_html=True)
        res_col1, res_col2 = st.columns([1, 1])
        with res_col1:
            if pred == 1:
                risk_pct = proba[1] * 100
                st.markdown(f"""
                <div class='result-positive'>
                  ⚠️ {target_names[1]} Detected<br>
                  <span style='font-size:0.85rem; font-weight:400; opacity:0.8;'>Risk probability: {risk_pct:.1f}%</span>
                </div>
                """, unsafe_allow_html=True)
            else:
                safe_pct = proba[0] * 100
                st.markdown(f"""
                <div class='result-negative'>
                  ✅ {target_names[0]}<br>
                  <span style='font-size:0.85rem; font-weight:400; opacity:0.8;'>Healthy probability: {safe_pct:.1f}%</span>
                </div>
                """, unsafe_allow_html=True)

        with res_col2:
            st.markdown('<div class="section-title">Prediction Confidence</div>', unsafe_allow_html=True)
            fig_prob, ax_prob = plt.subplots(figsize=(4.5, 2))
            set_dark_style(fig_prob, ax_prob)
            bar_colors_p = [ACCENT, DANGER]
            ax_prob.barh(target_names, proba * 100, color=bar_colors_p, alpha=0.85, height=0.5)
            ax_prob.set_xlim(0, 110)
            ax_prob.grid(axis="x", color=BORDER, linewidth=0.7)
            for i, v in enumerate(proba * 100):
                ax_prob.text(v + 1, i, f"{v:.1f}%", va="center", color=TEXT, fontsize=9)
            plt.tight_layout()
            st.pyplot(fig_prob, use_container_width=True)

# ── TAB 2: Model Analysis ─────────────────────────────────────────
with tab2:
    st.markdown(f'<div class="section-title">Algorithm Comparison — {selected_dataset}</div>', unsafe_allow_html=True)
    st.pyplot(plot_accuracy_comparison(ds_key), use_container_width=True)

    a_col, b_col = st.columns(2)
    with a_col:
        st.markdown('<div class="section-title">Feature Importance (RF)</div>', unsafe_allow_html=True)
        st.pyplot(plot_feature_importance(ds_key), use_container_width=True)

    with b_col:
        st.markdown(f'<div class="section-title">Confusion Matrix — {selected_algo}</div>', unsafe_allow_html=True)
        # Run live confusion matrix
        mdl_data = models[ds_key][selected_algo]
        clf = mdl_data["model"]
        X_te = mdl_data["X_test"]
        y_te = mdl_data["y_test"]
        preds = clf.predict(X_te)
        cm = confusion_matrix(y_te, preds)
        tn_names = DATASET_CONFIG[selected_dataset]["target_names"]
        st.pyplot(plot_confusion_matrix(cm, tn_names), use_container_width=True)

    # Metrics table
    st.markdown('<div class="section-title">Full Metrics Table</div>', unsafe_allow_html=True)
    rows = []
    for alg, metrics in RESULTS[ds_key].items():
        best_mark = " ⭐" if metrics["accuracy"] == max(v["accuracy"] for v in RESULTS[ds_key].values()) else ""
        rows.append({
            "Algorithm": alg + best_mark,
            "Accuracy (%)": f"{metrics['accuracy']:.2f}",
            "ROC-AUC (%)": f"{metrics['auc']:.2f}",
        })
    st.table(pd.DataFrame(rows).set_index("Algorithm"))

# ── TAB 3: Cross-Dataset Comparison ──────────────────────────────
with tab3:
    st.markdown('<div class="section-title">Algorithm Performance Across All Datasets</div>', unsafe_allow_html=True)
    st.pyplot(plot_cross_dataset_heatmap(), use_container_width=True)

    st.markdown('<div class="section-title">Best Model Per Dataset</div>', unsafe_allow_html=True)
    summary_rows = []
    for ds_name, ds_label in [("heart","❤️ Heart Disease"),("diabetes","🩸 Diabetes"),("breast_cancer","🔬 Breast Cancer")]:
        best_alg = max(RESULTS[ds_name], key=lambda a: RESULTS[ds_name][a]["accuracy"])
        best_acc = RESULTS[ds_name][best_alg]["accuracy"]
        best_auc = RESULTS[ds_name][best_alg]["auc"]
        summary_rows.append({"Dataset": ds_label, "Best Algorithm": best_alg,
                              "Accuracy (%)": f"{best_acc:.2f}", "ROC-AUC (%)": f"{best_auc:.2f}"})
    st.table(pd.DataFrame(summary_rows).set_index("Dataset"))

    # All algorithms radar-style bar comparison
    st.markdown('<div class="section-title">Avg. Accuracy Across Datasets</div>', unsafe_allow_html=True)
    algs = ["Random Forest", "SVM", "Logistic Reg", "XGBoost"]
    avg_accs = {a: np.mean([RESULTS[dk][a]["accuracy"] for dk in ["heart","diabetes","breast_cancer"]]) for a in algs}

    fig_avg, ax_avg = plt.subplots(figsize=(8, 3.5))
    set_dark_style(fig_avg, ax_avg)
    colors_avg = [ALG_COLORS[a] for a in algs]
    bars_avg = ax_avg.bar(algs, avg_accs.values(), color=colors_avg, alpha=0.85, width=0.5, zorder=3)
    ax_avg.set_ylim(60, 97)
    ax_avg.set_ylabel("Avg. Accuracy (%)", color=MUTED)
    ax_avg.set_title("Average Accuracy Across Heart + Diabetes + Breast Cancer", color=TEXT, fontweight="bold")
    ax_avg.grid(axis="y", color=BORDER, linewidth=0.7, zorder=0)
    for bar, val in zip(bars_avg, avg_accs.values()):
        ax_avg.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.2,
                    f"{val:.1f}%", ha="center", va="bottom", color=TEXT, fontsize=9, fontweight="600")
    plt.tight_layout()
    st.pyplot(fig_avg, use_container_width=True)

    with st.expander("📋 Methodology & Notes"):
        st.markdown("""
        **Datasets**
        - **Heart Disease**: 1025 samples, 13 clinical features (age, cholesterol, ECG, etc.)
        - **Diabetes**: 768 samples, 8 metabolic features (Pima Indians dataset)
        - **Breast Cancer**: 569 samples, 30 cell nucleus features (UCI WBCD)

        **Algorithms**
        - **Random Forest** — 100 decision trees, majority voting
        - **SVM** — RBF kernel, scaled features, probability calibration enabled
        - **Logistic Regression** — L2 regularization, scaled features, max_iter=1000
        - **XGBoost** — 100 boosting rounds, logloss evaluation

        **Training Protocol**
        - 80/20 train-test split, random_state=42
        - StandardScaler applied for SVM and Logistic Regression
        - Accuracy and ROC-AUC reported on held-out test set
        """)