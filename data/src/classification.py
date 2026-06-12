import os
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

import seaborn as sns
import matplotlib.pyplot as plt
from data.src.preprocessing import basic_clean, prepare_features


def run_classification(df):
    print("\n===== CLASSIFICATION =====")

    if "Churn" not in df.columns:
        print("Churn column not found in dataset. Skipping classification.")
        return

    df = basic_clean(df.copy())
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

    if df['Churn'].nunique() < 2:
        print("Target 'Churn' contains a single class. Cannot train classifier.")
        print("Class distribution:\n", df['Churn'].value_counts())
        return

    X, y = prepare_features(df, target='Churn', drop_cols=['CustomerID'], scale=True)

    if X.empty:
        print("No features available after preprocessing. Skipping classification.")
        return

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = LogisticRegression(max_iter=5000)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print(f"Accuracy: {accuracy_score(y_test, predictions):.4f}")
    print(f"Precision: {precision_score(y_test, predictions):.4f}")
    print(f"Recall: {recall_score(y_test, predictions):.4f}")
    print(f"F1 Score: {f1_score(y_test, predictions):.4f}")

    print("\nClassification Report")
    print(classification_report(y_test, predictions, digits=4))

    cm = confusion_matrix(y_test, predictions)
    os.makedirs("outputs/plots", exist_ok=True)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap='Blues')
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig("outputs/plots/confusion_matrix.png")
    plt.close()
