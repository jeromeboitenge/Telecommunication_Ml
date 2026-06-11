import pandas as pd

from sklearn.model_selection import train_test_split

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

import seaborn as sns
import matplotlib.pyplot as plt
try:
    from data.src.preprocessing import basic_clean, prepare_features
except Exception:
    basic_clean = None
    prepare_features = None


def run_classification(df):

    print("\n===== CLASSIFICATION =====")

    if "Churn" not in df.columns:
        print("Churn column not found in dataset. Skipping classification.")
        return


    if basic_clean and prepare_features:
        df = basic_clean(df.copy())
        df["Churn"] = df["Churn"].map({"Yes":1, "No":0})
        if df["Churn"].nunique() < 2:
            print("Target 'Churn' contains a single class. Cannot train classifier.")
            print("Class distribution:\n", df["Churn"].value_counts())
            return
        X, y = prepare_features(df, target='Churn', drop_cols=['CustomerID'], scale=True)
    else:
        df = df.copy()
        df["Churn"] = df["Churn"].map({"Yes":1, "No":0})
        if df["Churn"].nunique() < 2:
            print("Target 'Churn' contains a single class. Cannot train classifier.")
            print("Class distribution:\n", df["Churn"].value_counts())
            return
        X = df.drop(columns=["Churn", "CustomerID"]) 
        X = pd.get_dummies(X, drop_first=True)
        y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    model = LogisticRegression(max_iter=5000)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    print(
        "Accuracy:",
        accuracy_score(y_test, predictions)
    )

    print(
        "Precision:",
        precision_score(y_test, predictions)
    )

    print(
        "Recall:",
        recall_score(y_test, predictions)
    )

    print(
        "F1 Score:",
        f1_score(y_test, predictions)
    )

    print(
        classification_report(
            y_test,
            predictions
        )
    )

    cm = confusion_matrix(
        y_test,
        predictions
    )

    plt.figure(figsize=(6,5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d"
    )

    plt.title("Confusion Matrix")

    plt.savefig(
        "outputs/plots/confusion_matrix.png"
    )

    plt.show()