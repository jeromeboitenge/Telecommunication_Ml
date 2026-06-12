import pandas as pd


def load_data(filepath):
    df = pd.read_excel(filepath)
    print("Dataset Loaded Successfully")
    return df


def data_overview(df):
    print("\n===== DATASET OVERVIEW =====")
    print(f"Rows: {df.shape[0]}")
    print(f"Columns: {df.shape[1]}")

    print("\nData Types")
    print(df.dtypes)

    numerical_cols = df.select_dtypes(include=['number']).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()

    print("\nNumerical Variables")
    print(numerical_cols)

    print("\nCategorical Variables")
    print(categorical_cols)

    print("\nMissing Values")
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    missing_report = pd.DataFrame({'MissingCount': missing, 'MissingPercent': missing_pct})
    missing_report = missing_report[missing_report['MissingCount'] > 0]
    if missing_report.empty:
        print("No missing values found.")
    else:
        print(missing_report)

    print("\nDuplicate Records")
    duplicates = df.duplicated().sum()
    print(duplicates)
    if duplicates > 0:
        print("Duplicates were detected and should be removed during preprocessing.")
