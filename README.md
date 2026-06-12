# breast-cancer-prediction
Machine Learning project for breast cancer diagnosis using classification models, feature analysis, and medical data preprocessing.
# Breast Cancer Diagnostic using Machine Learning

## Project Overview

The Breast Cancer Diagnostic project uses machine learning to classify tumors as malignant or benign based on medical features extracted from cell nuclei images.

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-Learn

## Machine Learning Algorithm

* Random Forest Classifier

## Dataset

This project uses the Breast Cancer Wisconsin dataset, which includes features such as:

* Mean radius
* Mean texture
* Mean perimeter
* Mean area
* Mean smoothness
* Worst radius
* Worst texture
* Worst perimeter

## Target Variable

* 0 → Malignant (Cancer)
* 1 → Benign (No Cancer)

## Project Workflow

1. Load dataset
2. Preprocess data
3. Train-test split
4. Train Random Forest model
5. Evaluate model performance
6. Visualize results
7. Save predictions

## Evaluation Metrics

* Accuracy Score
* Classification Report
* Confusion Matrix

## Installation

pip install -r requirements.txt

## Run Project

python breast_cancer_diagnostic.py

## Results

* High accuracy classification model (~95%+)
* Confusion matrix visualization
* Prediction export to CSV

## Future Improvements

* Logistic Regression comparison
* Hyperparameter tuning
* XGBoost model
* Web app using Streamlit
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ==========================
# LOAD DATASET
# ==========================

data = load_breast_cancer()

X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target)

print("Dataset Shape:", X.shape)
print(X.head())

# Target meaning:
# 0 = malignant (cancer)
# 1 = benign (not cancer)

# ==========================
# TRAIN TEST SPLIT
# ==========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ==========================
# MODEL PIPELINE
# ==========================

model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", RandomForestClassifier(
        n_estimators=300,
        random_state=42
    ))
])

# ==========================
# TRAIN MODEL
# ==========================

model.fit(X_train, y_train)

# ==========================
# PREDICTIONS
# ==========================

y_pred = model.predict(X_test)

# ==========================
# EVALUATION
# ==========================

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", accuracy)
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# ==========================
# ACCURACY GRAPH
# ==========================

plt.figure(figsize=(6,4))

plt.bar(
    ["Random Forest"],
    [accuracy * 100],
    color="green"
)

plt.title("Breast Cancer Diagnosis Accuracy")
plt.ylabel("Accuracy (%)")

plt.text(0, accuracy * 100 + 1, f"{accuracy*100:.2f}%")

plt.show()

# ==========================
# CONFUSION MATRIX
# ==========================

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,5))

sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.show()

# ==========================
# SAVE RESULTS
# ==========================

results = pd.DataFrame({
    "Actual": y_test,
    "Predicted": y_pred
})

results.to_csv("predictions.csv", index=False)

print("\nPredictions saved successfully!")
