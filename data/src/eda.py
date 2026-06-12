import os
import matplotlib.pyplot as plt
import seaborn as sns
from data.src.preprocessing import basic_clean


def run_eda(df):
    print("\n===== EDA =====")

    df = basic_clean(df.copy())
    os.makedirs("outputs/plots", exist_ok=True)

    print("\nDescriptive Statistics for MonthlyCharges and TotalCharges")
    if {'MonthlyCharges', 'TotalCharges'}.issubset(df.columns):
        print(df[['MonthlyCharges', 'TotalCharges']].describe())
    else:
        print("Required columns for EDA not found.")

    if 'MonthlyCharges' in df.columns:
        plt.figure(figsize=(8, 5))
        sns.histplot(df['MonthlyCharges'], bins=20, kde=True)
        plt.title("Monthly Charges Distribution")
        plt.tight_layout()
        plt.savefig("outputs/plots/monthlycharges_hist.png")
        plt.close()

    if 'TotalCharges' in df.columns:
        plt.figure(figsize=(8, 5))
        sns.histplot(df['TotalCharges'], bins=20, kde=True)
        plt.title("Total Charges Distribution")
        plt.tight_layout()
        plt.savefig("outputs/plots/totalcharges_hist.png")
        plt.close()

    if 'Tenure' in df.columns and 'MonthlyCharges' in df.columns:
        plt.figure(figsize=(8, 5))
        sns.scatterplot(x='Tenure', y='MonthlyCharges', data=df)
        plt.title("Tenure vs Monthly Charges")
        plt.tight_layout()
        plt.savefig("outputs/plots/tenure_monthlycharges.png")
        plt.close()

    if 'ContractType' in df.columns and 'MonthlyCharges' in df.columns:
        plt.figure(figsize=(8, 5))
        sns.boxplot(x='ContractType', y='MonthlyCharges', data=df)
        plt.title("Contract Type vs Monthly Charges")
        plt.tight_layout()
        plt.savefig("outputs/plots/contract_monthlycharges.png")
        plt.close()

    numeric_df = df.select_dtypes(include=['number'])
    if not numeric_df.empty:
        plt.figure(figsize=(10, 6))
        sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt='.2f')
        plt.title("Correlation Heatmap")
        plt.tight_layout()
        plt.savefig("outputs/plots/correlation_heatmap.png")
        plt.close()
