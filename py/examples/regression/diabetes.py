import pandas as pd
from sklearn.datasets import load_diabetes

from examples.regression.models import TARGET

# The data set's columns, by the names its description gives them
NAMES = {
    'age': 'age', 'sex': 'sex', 'bmi': 'BMI', 'bp': 'blood pressure', 's1': 'cholesterol', 's2': 'LDL',
    's3': 'HDL', 's4': 'cholesterol/HDL', 's5': 'triglycerides (log)', 's6': 'blood sugar',
}


def handle() -> pd.DataFrame:
    '''
    The Diabetes data set: 442 patients' age, sex, body mass index, blood pressure and six blood
    serum measurements, and how far their diabetes progressed a year later, as scikit-learn
    ships it, so that it needs no download.

    Returns:
        A table with a row per patient and these columns, in their own units: "age" (years),
        "sex" (1 or 2), "BMI" (body mass index), "blood pressure" (average), "cholesterol"
        (total serum cholesterol), "LDL" and "HDL" (low- and high-density lipoproteins),
        "cholesterol/HDL", "triglycerides (log)" (possibly the log of the serum triglycerides),
        "blood sugar", then "progression", a measure of the disease's progression one year
        after these were taken, from 25 to 346.

    The data is that of Efron, Hastie, Johnstone and Tibshirani (2004), "Least Angle Regression",
    Annals of Statistics 32(2).
    '''
    data = load_diabetes(as_frame=True, scaled=False).frame
    return data.rename(columns={**NAMES, 'target': TARGET}).astype(float)


input_fixtures = dict()
