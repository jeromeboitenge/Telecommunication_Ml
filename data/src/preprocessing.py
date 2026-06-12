import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def basic_clean(df: pd.DataFrame) -> pd.DataFrame:
    # Remove duplicate customer records
    if 'CustomerID' in df.columns:
        df = df.drop_duplicates(subset='CustomerID')
    else:
        df = df.drop_duplicates()

    # Fill or convert missing/invalid TotalCharges values
    if 'TotalCharges' in df.columns:
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
        if df['TotalCharges'].isnull().any():
            df['TotalCharges'] = df['TotalCharges'].fillna(df['MonthlyCharges'] * df['Tenure'])

    # Standardize categorical nulls and strip whitespace
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = df[col].astype(str).str.strip()
        df[col] = df[col].replace({'nan': np.nan})

    # Encode boolean-like strings for known columns
    if 'Churn' in df.columns:
        df['Churn'] = df['Churn'].replace({'Yes': 1, 'No': 0})

    return df


def prepare_features(df: pd.DataFrame, target: str, drop_cols=None, scale=False):
    if drop_cols is None:
        drop_cols = []

    drop_cols = [c for c in drop_cols if c in df.columns]
    features = df.drop(columns=drop_cols + [target], errors='ignore')
    features = pd.get_dummies(features, drop_first=True)

    if scale:
        scaler = StandardScaler()
        features = pd.DataFrame(
            scaler.fit_transform(features),
            columns=features.columns,
            index=features.index
        )

    target_series = df[target]
    if target_series.dtype == 'object':
        target_series = target_series.astype(float)

    return features, target_series
