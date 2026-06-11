import matplotlib
matplotlib.use('Agg')

from data_preprocessing import load_data, data_overview
from data.src.eda import run_eda
from data.src.regression import run_regression
from data.src.classification import run_classification

FILE_PATH = "data/Dataset1_Telecommunications.xlsx"

df = load_data(FILE_PATH)

data_overview(df)

run_eda(df)

run_regression(df)

run_classification(df)
