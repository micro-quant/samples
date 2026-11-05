import numpy as np
import pandas as pd

from examples.regression import regularised
from examples.regression.models import LASSO, MODELS, OLS, RIDGE, TARGET, columns


def handle(train: pd.DataFrame, target: str = TARGET, regressors: list[str] = None) -> pd.DataFrame:
    '''
    The coefficients of OLS, Ridge and Lasso side by side, on standardised regressors, so that
    they compare: each is the change in the target for a standard deviation's change in the
    regressor. Ridge shrinks them all towards 0; Lasso sets some to 0, dropping their regressors.

    Ridge's and Lasso's alphas are those 5-fold cross-validation finds best, as regression.fit's
    with an alpha of 0.

    Args:
        train: the rows to fit on, such as regression.split's training set.
        target: the column to explain; "progression" when left empty.
        regressors: the columns that explain it; every other column when left empty.

    Returns:
        A table with a row per regressor, in its order, indexed by "regressor", and a column per
        model, "OLS", "Ridge" and "Lasso", for a Heatmap.
    '''
    x, y = columns(train, target, regressors, 'compare_models')
    z, _, _ = regularised.standardise(x)
    design = np.column_stack([np.ones(len(z)), z])
    table = {OLS: np.linalg.lstsq(design, y.to_numpy(), rcond=None)[0][1:]}
    for model in (RIDGE, LASSO):
        table[model] = regularised.fit(x, y, model, 0, 'compare_models')[0]
    return pd.DataFrame(table, index=pd.Index(list(x.columns), name='regressor'))[MODELS]


input_fixtures = dict(
    train=pd.DataFrame({'BMI': [22.0, 31.5, 27.1, 25.0, 35.2, 24.3, 29.8, 26.6, 33.0, 21.5],
                        'blood pressure': [80.0, 101.0, 93.0, 84.0, 110.0, 96.0, 88.0, 90.0, 104.0, 79.0],
                        'progression': [80.0, 210.0, 150.0, 120.0, 260.0, 101.0, 172.0, 140.0, 230.0, 75.0]}),
)
