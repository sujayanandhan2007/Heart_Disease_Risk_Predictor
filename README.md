# 🫀 Heart Disease Risk Predictor

> A machine learning pipeline that predicts the likelihood of heart disease in patients using clinical health indicators — from raw data ingestion to trained model deployment.

---

## 📌 Overview

Heart disease remains one of the leading causes of mortality worldwide. This project builds an end-to-end predictive system that analyzes patient clinical data and classifies individuals as at-risk or not at-risk for heart disease. The system trains and benchmarks **six machine learning models**, selects the best performer, and produces interpretable evaluation reports with visual diagnostics.

**Best Model:** Random Forest  
**Test Accuracy:** 87% | **ROC-AUC:** > 0.90 | **Sensitivity:** 89.3%

---

## 🗂️ Project Structure

```
Heart_Disease_Risk_Predictor/
│
├── main.py                          # Main pipeline entry point
│
├── src/
│   ├── utils.py                     # Logging, directory setup, data loading
│   ├── data_cleaning.py             # Missing values, duplicates, outlier handling
│   ├── feature_engineering.py       # Feature creation, encoding, scaling
│   ├── train_model.py               # Multi-model training & selection
│   └── evaluate_model.py            # Evaluation metrics & visual reports
│
├── data/
│   └── processed/
│       ├── heart_disease_cleaned.csv
│       ├── heart_disease_engineered.csv
│       ├── X_features.csv
│       └── y_target.csv
│
├── models/
│   ├── best_model.pkl               # Serialized best model (Random Forest)
│   └── best_model_name.txt
│
├── visuals/
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   ├── precision_recall_curve.png
│   ├── feature_importance.png
│   └── learning_curves.png
│
├── reports/
│   ├── final_report.md
│   └── classification_report.txt
│
├── requirements.txt
└── project.log
```

---

## ⚙️ Pipeline Steps

The project runs as a sequential, modular pipeline:

### Step 1 — Data Loading
Fetches the Cleveland Heart Disease dataset. Displays shape, columns, and descriptive statistics before processing begins.

### Step 2 — Data Cleaning (`data_cleaning.py`)
- Detects and imputes missing values (median for numeric, mode for categorical columns)
- Removes duplicate records
- Detects outliers via the IQR method
- Caps outliers rather than dropping them to preserve sample size
- Enforces correct data types across all columns

### Step 3 — Feature Engineering (`feature_engineering.py`)
Creates clinically meaningful derived features on top of the raw 13 attributes:

| New Feature | Description |
|---|---|
| `age_group` | Categorical bins: Young / Middle / Senior / Elderly |
| `bp_category` | Blood pressure classification (Normal → High Stage 2) |
| `chol_category` | Cholesterol risk tier (Desirable / Borderline / High) |
| `hr_zone` | Max heart rate fitness zone (Very Poor → Excellent) |
| `stress_risk_index` | Composite of ST depression + exercise-induced angina |
| `vessel_risk` | High/Low risk based on major vessels colored |
| `age_chol_interaction` | Age × normalized cholesterol interaction |
| `bp_hr_interaction` | Blood pressure × heart rate interaction |
| `cp_age_interaction` | Chest pain type × normalized age interaction |

All categorical features are label-encoded and numerical features are standardized via `StandardScaler`.

### Step 4 — Model Training (`train_model.py`)
Six classifiers are trained and compared using an 80/20 stratified split with 5-fold cross-validation:

| Model | Notes |
|---|---|
| Logistic Regression | Baseline linear model |
| Decision Tree | Interpretable, single-tree model |
| **Random Forest** ✅ | **Best performer — selected model** |
| Gradient Boosting | Sequential ensemble |
| XGBoost | Optimized gradient boosting |
| SVM | Kernel-based classifier with probability calibration |

Selection criterion: highest **ROC-AUC** score on the held-out test set.

### Step 5 — Evaluation (`evaluate_model.py`)
Comprehensive evaluation of the best model:
- Confusion matrix
- ROC curve with AUC
- Precision-Recall curve
- Feature importance ranking
- Learning curves (bias-variance diagnostics)
- Full classification report with sensitivity & specificity

---

## 📊 Model Performance (Best Model: Random Forest)

| Metric | Score |
|---|---|
| Accuracy | **0.87** |
| Precision (Disease) | 0.83 |
| Recall / Sensitivity | **0.89** |
| Specificity | 0.85 |
| F1-Score | 0.86 |
| Negative Predictive Value | 0.90 |
| ROC-AUC | **> 0.90** |

> The model is tuned to prioritize recall — minimizing false negatives is critical in a clinical screening context.

---

## 🔑 Key Insights

1. **Chest pain type (`cp`)** is the strongest single predictor of heart disease.
2. **Exercise-induced angina (`exang`)** significantly elevates risk.
3. **Thalassemia type (`thal`)** and **number of major vessels (`ca`)** are critical structural indicators.
4. **Age** and **cholesterol** show moderate predictive power individually but improve performance as interaction features.
5. The model achieves excellent discrimination with AUC > 0.90, suitable for clinical screening support.

---

## 💡 Clinical Recommendations

- Prioritize screening for patients presenting with **chest pain and exercise-induced angina**.
- Flag patients with **abnormal thalassemia results** for early intervention.
- Use the model as an **early warning triage tool** — not a replacement for clinical diagnosis.
- Recommend **regular check-ups for patients aged 50+**, especially with elevated cholesterol or blood pressure.

---

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- pip

### Installation

```bash
# Clone the repository
git clone https://github.com/sujayanandhan2007/heart-disease-risk-predictor.git
cd heart-disease-risk-predictor

# Install dependencies
pip install -r requirements.txt
```

### Run the Full Pipeline

```bash
python main.py
```

This will execute all five pipeline stages and save outputs to `data/processed/`, `models/`, `visuals/`, and `reports/`.

---

## 📦 Dependencies

```
pandas==2.0.3
numpy==1.24.3
matplotlib==3.7.2
seaborn==0.12.2
scikit-learn==1.3.0
imbalanced-learn==0.10.1
joblib==1.3.2
openpyxl==3.1.2
```

Install all at once:

```bash
pip install -r requirements.txt
```

---

## 📂 Output Files

After running the pipeline, the following files will be generated:

| Location | File | Description |
|---|---|---|
| `data/processed/` | `heart_disease_cleaned.csv` | Cleaned dataset |
| `data/processed/` | `heart_disease_engineered.csv` | Dataset with all engineered features |
| `data/processed/` | `X_features.csv` | Final feature matrix |
| `data/processed/` | `y_target.csv` | Target labels |
| `models/` | `best_model.pkl` | Serialized Random Forest model |
| `visuals/` | `*.png` | All evaluation plots |
| `reports/` | `classification_report.txt` | Per-class metrics |
| `reports/` | `final_report.md` | Full project summary |
| root | `project.log` | Execution log |

---

## 🧬 Dataset

The project uses the **Cleveland Heart Disease Dataset** from the UCI Machine Learning Repository.

**13 Clinical Features:**

| Feature | Description |
|---|---|
| `age` | Age in years |
| `sex` | Sex (1 = male, 0 = female) |
| `cp` | Chest pain type (0–3) |
| `trestbps` | Resting blood pressure (mm Hg) |
| `chol` | Serum cholesterol (mg/dl) |
| `fbs` | Fasting blood sugar > 120 mg/dl |
| `restecg` | Resting ECG results (0–2) |
| `thalach` | Maximum heart rate achieved |
| `exang` | Exercise-induced angina (1 = yes) |
| `oldpeak` | ST depression induced by exercise |
| `slope` | Slope of peak exercise ST segment |
| `ca` | Number of major vessels colored (0–3) |
| `thal` | Thalassemia type (0–3) |

**Target:** `1` = Heart Disease Present, `0` = No Heart Disease

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome!

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Commit your changes (`git commit -m 'Add your feature'`)
4. Push to the branch (`git push origin feature/your-feature`)
5. Open a Pull Request

---

## ⚠️ Disclaimer

This project is intended for **educational and research purposes only**. It is not a medical device and should not be used as a substitute for professional clinical diagnosis or medical advice. Always consult a qualified healthcare provider for medical decisions.

---

## 👤 Author

**Sujay Anandhan**

- 📧 Email: [sujayanandhan2007@gmail.com](mailto:sujayanandhan2007@gmail.com)
- 🐙 GitHub: [@sujayanandhan2007](https://github.com/sujayanandhan2007)

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---

<p align="center">Made with ❤️ for better healthcare outcomes</p>
