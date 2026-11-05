from typing import TypedDict

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from examples.regression.models import TARGET, coefficients_of, columns, points, predict


class Residuals(TypedDict):
    fitted: pd.Series
    residuals: pd.Series
    zero: pd.Series
    tests: pd.DataFrame


def handle(coefficients: pd.DataFrame, train: pd.DataFrame, target: str = TARGET) -> Residuals:
    '''
    A model's residuals on the rows it was fit on, against its fitted values, and tests of what
    OLS assumes of them: that their spread doesn't change with the regressors, and that they're
    normal.

    The Breusch-Pagan test regresses the squared residuals on the regressors: its LM statistic
    is the rows times that regression's R², and a small p-value says the spread changes, so
    that OLS's classic standard errors are off and HC3's robust ones are the ones to read. The
    Jarque-Bera test checks the residuals' skew and kurtosis against a normal distribution's.

    Args:
        coefficients: the model, as regression.fit's coefficients.
        train: the rows it was fit on, such as regression.split's training set.
        target: the column the model explains; "progression" when left empty.

    Returns:
        fitted: the fitted values, one a day from 1 January 2000 with the id "fitted", for a
            Regression Chart's X.
        residuals: each row's target less its fitted value, with the id "residual", its Y.
        zero: 0 for each row, with the id "zero", its Estimated Y, the line residuals scatter
            around.
        tests: the "test", its "statistic" and its "p-value": Breusch-Pagan's, as statsmodels'
            het_breuschpagan gives it, and Jarque-Bera's.
    '''
    actual, fitted = predict(coefficients, train, target, 'residuals')
    residuals = actual - fitted
    _, slopes = coefficients_of(coefficients, 'residuals')
    x, _ = columns(train, target, list(slopes.index), 'residuals')
    design = np.column_stack([np.ones(len(x)), x.to_numpy()])
    squared = residuals ** 2
    explained = design @ np.linalg.lstsq(design, squared, rcond=None)[0]
    total = ((squared - squared.mean()) ** 2).sum()
    lm = float(len(x) * (1 - ((squared - explained) ** 2).sum() / total)) if total > 0 else 0.0
    jarque_bera = scipy_stats.jarque_bera(residuals)
    tests = pd.DataFrame({
        'test': ['Breusch-Pagan (spread changes)', 'Jarque-Bera (not normal)'],
        'statistic': [lm, float(jarque_bera.statistic)],
        'p-value': [float(scipy_stats.chi2.sf(lm, x.shape[1])), float(jarque_bera.pvalue)]})
    return Residuals(fitted=points(fitted, 'fitted'), residuals=points(residuals, 'residual'),
                     zero=points(np.zeros(len(fitted)), 'zero'), tests=tests)


input_fixtures = dict(
    coefficients=pd.DataFrame({'term': ['intercept', 'BMI'], 'coefficient': [-120.0, 10.0]}),
    train=pd.DataFrame({'BMI': [22.0, 31.5, 27.1, 25.0, 35.2], 'progression': [80.0, 210.0, 150.0, 120.0, 260.0]}),
)
