# AI-Driven Software Defect Prediction & Testing Efficiency

A world-class, production-ready machine learning pipeline built with Scikit-Learn, XGBoost, LightGBM, CatBoost, and Imbalanced-Learn. Designed to predict software defects, handle class imbalance, and improve testing efficiency through advanced adaptive model selection and threshold tuning.

## 🚀 Overview

**[Repository Link](https://github.com/JabidHassan02/AI-Driven-Software-Defect-Prediction-Testing-Efficiency)**

---

## ✨ Features

- **Adaptive Model Selection** — Automatically evaluates and selects the best model for each dataset
- **State-of-the-Art Ensembles** — Integrates XGBoost, LightGBM, CatBoost, and Balanced Random Forests
- **Imbalance Handling** — Employs advanced resampling techniques like SMOTE and SMOTEENN for highly skewed datasets
- **Deep Learning Baseline** — Includes Multi-Layer Perceptron (MLP) baselines with early stopping
- **Rigorous Evaluation** — 5-fold cross-validation with threshold tuning optimized for F1-score
- **Comprehensive Metrics** — Tracks Accuracy, F1, Precision, Recall, ROC AUC, PR AUC, and MCC
- **Automated Comparisons** — Generates comparative tables against baselines to prove F1 and AUC improvements
- **Scalable Architecture** — Built to handle multiple processed datasets with graceful degradation for missing dependencies

---

## 🛠 Tech Stack

| Technology | Version | Purpose |
|---|---|---|
| Python | 3.11 | Core Language |
| Scikit-Learn | 1.4.x | Traditional ML & Pipelines |
| XGBoost / LightGBM | latest | Gradient Boosting Trees |
| CatBoost | latest | Categorical Boosting |
| Imbalanced-Learn | latest | SMOTE & Resampling |
| Pandas & NumPy | latest | Data Manipulation |
| PyTorch & Optuna | latest | Deep Learning & Tuning |
| Shap | latest | Model Interpretability |

---

## 📁 Folder Structure

```text
B_Reseach/
├── Software defect prediction/
│   ├── datasets/            # Raw and processed datasets
│   ├── notebooks/           # Jupyter notebooks for EDA and experiments
│   ├── results/             # Output tables and performance metrics
│   ├── tests/               # Pytest suite for unit testing
│   ├── utils/               # Helpers (dataset registry, cv utils, etc.)
│   ├── build_final_model_selection.py  # Final selection pipeline
│   ├── run_adaptive_model_selection.py # Adaptive candidate evaluation
│   ├── analyze_csv.py       # Data analysis script
│   ├── requirements.txt     # Python dependencies
│   └── environment.yml      # Conda environment specs
├── thesis/
│   └── notebooks/           # Thesis related notebooks
└── README.md                # Project documentation
```

---

## 🔧 Installation & Setup

### Prerequisites
- Python 3.11+
- pip or conda

### 1. Clone the Repository

```bash
git clone https://github.com/JabidHassan02/AI-Driven-Software-Defect-Prediction-Testing-Efficiency.git
cd AI-Driven-Software-Defect-Prediction-Testing-Efficiency
```

### 2. Environment Setup

Using `pip`:
```bash
pip install -r "Software defect prediction/requirements.txt"
```

Using `conda`:
```bash
conda env create -f "Software defect prediction/environment.yml"
conda activate pdtrain
```

### 3. Running the Pipeline

To run the adaptive model selection on your processed datasets:

```bash
cd "Software defect prediction"
python run_adaptive_model_selection.py
```

To force a recompute of all datasets (ignoring existing results):
```bash
python run_adaptive_model_selection.py --force
```

---

## 📊 Evaluation & Metrics

The pipeline automatically evaluates models using multiple metrics to ensure robustness in imbalanced scenarios:
- **F1 Score** (Primary threshold tuning metric)
- **Area Under Precision-Recall Curve (PR AUC)**
- **Receiver Operating Characteristic (ROC AUC)**
- **Matthews Correlation Coefficient (MCC)**

Results are saved into the `results/tables/` directory, including detailed comparisons against baseline models (`table_adaptive_vs_baseline.csv`).

---

## 📄 License

MIT License — feel free to use as a template with attribution.

---

Built with ❤️ by **Jabid Hassan Khan** for advancing Software Defect Prediction and Testing Efficiency.
