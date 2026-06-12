import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

from data.src.preprocessing import basic_clean, prepare_features


def run_regression(df):
    print("\n===== REGRESSION =====")

    target = "MonthlyCharges"
    if target not in df.columns:
        print(f"Regression target '{target}' not found. Skipping regression.")
        return

    df = basic_clean(df.copy())
    X, y = prepare_features(df, target=target, drop_cols=['CustomerID'], scale=True)

    if X.empty:
        print("No features available after preprocessing. Skipping regression.")
        return

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, predictions)

    print(f"MAE: {mae:.2f}")
    print(f"MSE: {mse:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R²: {r2:.4f}")

    importance = pd.DataFrame({
        "Feature": X.columns,
        "Coefficient": model.coef_
    })
    importance = importance.reindex(importance.Coefficient.abs().sort_values(ascending=False).index)

    print("\nTop Predictors")
    print(importance.head(10).to_string(index=False))
