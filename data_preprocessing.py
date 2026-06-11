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

    numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns

    categorical_cols = df.select_dtypes(include=['object']).columns

    print("\nNumerical Variables")
    print(list(numerical_cols))

    print("\nCategorical Variables")
    print(list(categorical_cols))

    print("\nMissing Values")
    print(df.isnull().sum())

    print("\nDuplicate Records")
    print(df.duplicated().sum())