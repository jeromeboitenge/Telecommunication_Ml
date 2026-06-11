import matplotlib.pyplot as plt
import seaborn as sns

def run_eda(df):

    print("\n===== EDA =====")

    print(df[['MonthlyCharges',
              'TotalCharges']].describe())

    # Histogram MonthlyCharges

    plt.figure(figsize=(8,5))
    sns.histplot(df['MonthlyCharges'],
                 bins=20,
                 kde=True)

    plt.title("Monthly Charges Distribution")
    plt.savefig("outputs/plots/monthlycharges_hist.png")
    plt.show()

    # Histogram TotalCharges

    plt.figure(figsize=(8,5))
    sns.histplot(df['TotalCharges'],
                 bins=20,
                 kde=True)

    plt.title("Total Charges Distribution")
    plt.savefig("outputs/plots/totalcharges_hist.png")
    plt.show()

    # Tenure vs MonthlyCharges

    plt.figure(figsize=(8,5))

    sns.scatterplot(
        x='Tenure',
        y='MonthlyCharges',
        data=df
    )

    plt.title("Tenure vs Monthly Charges")

    plt.savefig(
        "outputs/plots/tenure_monthlycharges.png"
    )

    plt.show()

    # ContractType vs MonthlyCharges

    plt.figure(figsize=(8,5))

    sns.boxplot(
        x='ContractType',
        y='MonthlyCharges',
        data=df
    )

    plt.title("Contract Type vs Monthly Charges")

    plt.savefig(
        "outputs/plots/contract_monthlycharges.png"
    )

    plt.show()

    # Correlation Heatmap

    numeric_df = df.select_dtypes(
        include=['int64', 'float64']
    )

    plt.figure(figsize=(10,6))

    sns.heatmap(
        numeric_df.corr(),
        annot=True,
        cmap='coolwarm'
    )

    plt.title("Correlation Heatmap")

    plt.savefig(
        "outputs/plots/correlation_heatmap.png"
    )

    plt.show()