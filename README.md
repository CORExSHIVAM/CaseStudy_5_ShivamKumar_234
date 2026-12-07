# CaseStudy_5_ShivamKumar_234
# ⚖️ Bias Audit of a Hiring Algorithm

## 📌 Project Overview

This project focuses on identifying, measuring, and mitigating demographic bias in machine learning classification models used for hiring or loan approval decisions.

Using **IBM AI Fairness 360 (AIF360)**, the project evaluates whether an algorithm treats different demographic groups fairly. It applies bias mitigation techniques and uses **SHAP (SHapley Additive exPlanations)** to explain individual model predictions to stakeholders.

The main objective is to build a fair, transparent, and responsible AI decision-making system.

## 🎯 Objectives

- Analyze demographic disparities in hiring or loan classification.
- Measure fairness using Demographic Parity and Equalized Odds.
- Identify potential discrimination against protected groups.
- Apply bias mitigation techniques to reduce unfair outcomes.
- Explain individual predictions using SHAP.
- Compare model performance and fairness before and after mitigation.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical computations |
| Scikit-learn | Machine learning models |
| IBM AI Fairness 360 | Bias detection and mitigation |
| SHAP | Model explainability |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Jupyter Notebook | Development environment |

## 📂 Project Structure

```text
Bias-Audit-Hiring-Algorithm/
│
├── dataset/
│   └── hiring_data.csv
│
├── notebooks/
│   └── bias_audit.ipynb
│
├── src/
│   ├── data_preprocessing.py
│   ├── bias_detection.py
│   ├── bias_mitigation.py
│   └── model_explanation.py
│
├── results/
│   ├── fairness_metrics.png
│   └── shap_summary.png
│
├── requirements.txt
│
└── README.md
```

## 📊 Fairness Metrics

The project uses two important fairness metrics:

### 1. Demographic Parity

Measures whether different demographic groups receive positive predictions at similar rates.

**Formula:**

Demographic Parity Difference:

`P(Y_pred = 1 | Group A) - P(Y_pred = 1 | Group B)`

A value closer to **0** indicates a smaller difference in selection rates.

### 2. Equalized Odds

Measures whether different demographic groups have similar True Positive Rates (TPR) and False Positive Rates (FPR).

**Formula:**

- TPR Difference = TPR(Group A) - TPR(Group B)
- FPR Difference = FPR(Group A) - FPR(Group B)

Values closer to **0** indicate better equalized odds.

## 🔧 Bias Mitigation Techniques

### 1. Reweighing (Pre-processing)

- Assigns different weights to training samples.
- Reduces the influence of historical demographic imbalances.
- Encourages the model to learn fairer patterns without removing protected attributes from the audit.

### 2. Post-processing

- Adjusts model predictions after training.
- Uses fairness-aware optimization to reduce disparities between demographic groups.
- Evaluates the trade-off between fairness and predictive performance.

## 🔍 Model Explainability Using SHAP

SHAP is used to understand how individual features contribute to model predictions.

It helps stakeholders:

- Identify important decision-making features.
- Understand why a candidate was selected or rejected.
- Detect potentially problematic feature influences.
- Improve transparency and accountability.

SHAP explanations show model behavior, but do not independently prove that a decision is fair or free from discrimination.

## 🚀 Workflow

1. **Data Collection:** Load the hiring or loan approval dataset.
2. **Data Preprocessing:** Handle missing values, encode categorical variables, and prepare features.
3. **Model Training:** Train a classification model using Scikit-learn.
4. **Bias Detection:** Calculate Demographic Parity and Equalized Odds using AIF360.
5. **Bias Mitigation:** Apply Reweighing and Post-processing techniques.
6. **Fairness Evaluation:** Compare fairness metrics before and after mitigation.
7. **Explainability:** Use SHAP to explain individual predictions.
8. **Visualization:** Generate fairness comparison charts and SHAP plots.

## 📈 Expected Results

The project aims to:

- Identify demographic disparities in model predictions.
- Reduce selection-rate differences across protected groups.
- Improve fairness-related metrics.
- Provide understandable explanations for individual predictions.
- Highlight the trade-off between model accuracy and fairness.

Actual improvements should be verified experimentally rather than assumed.

## ⚙️ Installation and Setup

**Step 1: Clone the repository**

```bash
git clone https://github.com/your-username/Bias-Audit-Hiring-Algorithm.git
```

**Step 2: Navigate to the project directory**

```bash
cd Bias-Audit-Hiring-Algorithm
```

**Step 3: Install dependencies**

```bash
pip install -r requirements.txt
```

**Step 4: Launch Jupyter Notebook**

```bash
jupyter notebook
```

**Step 5:** Open `notebooks/bias_audit.ipynb` and run the cells.

## 📦 Requirements

```text
numpy
pandas
scikit-learn
aif360
shap
matplotlib
seaborn
jupyter
```

## 🌍 Real-World Applications

- Recruitment and employee selection systems.
- Loan approval and credit scoring.
- University admission systems.
- Insurance eligibility assessment.
- Automated decision-making systems.

## ⚠️ Ethical Considerations

Fairness
