# 🧪 Glucose Level Prediction using Machine Learning

## 📌 Overview

This project focuses on predicting **high glucose levels** using health-related features from the **Framingham dataset**. It implements a complete machine learning pipeline with a strong emphasis on handling **extreme class imbalance**, which is a common challenge in healthcare datasets.

The goal is not just high accuracy, but **reliable detection of rare high-risk cases**.

---

## 🎯 Objectives

* Build an end-to-end ML pipeline
* Handle missing values and preprocess medical data
* Address severe class imbalance (~1.4% positive class)
* Compare multiple models objectively
* Optimize evaluation using proper metrics (ROC-AUC, PR-AUC, Recall)
* Improve minority class detection using SMOTE and threshold tuning

---

## 📂 Dataset

* **Source:** Framingham Heart Study Dataset
* **Total Samples:** 4240
* **Target Variable:**

  * `glucose` → transformed into:

    * `0` → Normal
    * `1` → High Glucose (>140)

---

## ⚠️ Key Challenge: Class Imbalance

```
Class Distribution:
0 → 98.6%
1 → 1.4%
```

This makes:

* Accuracy misleading ❌
* Minority detection difficult ❌

---

## ⚙️ Tech Stack

* Python
* pandas, numpy
* matplotlib, seaborn
* scikit-learn
* imbalanced-learn (SMOTE)

---

## 🔄 Workflow

### 1. Data Preprocessing

* Handled missing values using median imputation
* Removed data leakage (`glucose` column)
* Created binary target variable

---

### 2. Train-Test Split

* Stratified split (80/20) to preserve class distribution

---

### 3. Feature Scaling

* Applied `StandardScaler`

---

### 4. Handling Imbalance

* Applied **SMOTE (Synthetic Minority Oversampling)**
* Used `class_weight='balanced'` in models

---

### 5. Models Trained

* Logistic Regression
* Random Forest

---

### 6. Evaluation Metrics

Due to imbalance, used:

* ROC-AUC
* Precision
* Recall
* F1-score
* PR-AUC (critical metric)

---

### 7. Threshold Tuning

* Adjusted decision threshold (0.5 → 0.3)
* Improved recall for minority class

---

## 📊 Results

### 🔹 Best Model: Logistic Regression

| Metric                | Value    |
| --------------------- | -------- |
| Accuracy              | ~0.98    |
| ROC-AUC               | ~0.89    |
| PR-AUC                | **0.56** |
| Recall (High Glucose) | **0.83** |
| Precision             | ~0.42    |
| F1 Score              | ~0.56    |

---

### 🔹 Confusion Matrix Insight

* True Positives: 10
* False Negatives: 2
* False Positives: 14

👉 Model successfully detects most high-risk cases.

---

## 🧠 Key Insights

* Initial models failed due to **class imbalance**
* Accuracy (~99%) was misleading
* SMOTE + threshold tuning improved recall from **~0.11 → ~0.83**
* Logistic Regression outperformed Random Forest due to **linear separability**
* PR-AUC is a more reliable metric than ROC-AUC in imbalanced settings

---

## 📈 Visualizations

* Glucose distribution
* Correlation heatmap
* Confusion matrix
* Precision-Recall vs Threshold curve

---

## 🚀 How to Run

### 1. Clone Repository

```bash
git clone https://github.com/your-username/glucose-prediction.git
cd glucose-prediction
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run Notebook

```bash
jupyter notebook
```

---

## 📄 Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
imbalanced-learn
```

---

## 🔬 Advanced Evaluation

* **Cross-Validation ROC-AUC:** ~0.99 *(inflated due to SMOTE)*
* **PR-AUC:** ~0.56 *(true performance indicator)*

---

## ⚠️ Limitations

* Extremely small minority class (only ~12 positives in test set)
* Evaluation may have variance
* Not production-ready without more data

---

## 🔮 Future Improvements

* Stratified cross-validation
* Hyperparameter tuning (GridSearchCV)
* Probability calibration
* Try advanced models (XGBoost, LightGBM)
* Deploy as a web app (Streamlit)

---

## 🧠 Learnings

* Importance of handling class imbalance
* Why accuracy is misleading in skewed datasets
* Difference between ROC-AUC and PR-AUC
* Threshold tuning for real-world impact
* Model interpretability in healthcare ML

---

## 🏁 Conclusion

This project demonstrates a **robust approach to imbalanced classification**. By moving beyond accuracy and focusing on recall and PR-AUC, the model becomes more aligned with real-world healthcare needs, where detecting high-risk cases is critical.

---
