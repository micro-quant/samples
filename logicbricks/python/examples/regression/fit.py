from typing import TypedDict

import numpy as np
import pandas as pd
import statsmodels.api as sm

from examples.regression import regularised
from examples.regression.models import COEFFICIENT, INTERCEPT, OLS, TARGET, TERM, check_model, columns, r_squared


class Fit(TypedDict):
    coefficients: pd.DataFrame
    summary: pd.DataFrame


def handle(train: pd.DataFrame, target: str = TARGET, regressors: list[str] = None, model: str = OLS,
           alpha: float = 0, robust: bool = True) -> Fit:
    '''
    A linear regression of a target on regressors: ordinary least squares (OLS) with statsmodels,
    or Ridge or Lasso with scikit-learn.

    OLS gives each coefficient its standard error, t statistic, p-value and 95% confidence
    interval; with robust errors, these come from HC3 standard errors, which stay right when the
    residuals' spread changes with the regressors. Ridge and Lasso shrink the coefficients, to
    predict better with many or correlated regressors, and give no standard errors.

    Args:
        train: the rows to fit on, such as regression.split's training set.
        target: the column to explain; "progression" when left empty.
        regressors: the columns that explain it; every other column when left empty.
        model: "OLS", the default, "Ridge" or "Lasso".
        alpha: Ridge's or Lasso's penalty, on standardised regressors; 0, the default, finds it
            by 5-fold cross-validation, which needs 5 rows or more. OLS has none.
        robust: OLS's standard errors are HC3's, the default, or the classic ones.

    Returns:
        coefficients: a row per term, "intercept" first, then each regressor, with its
            "coefficient" in the target's units per unit of the regressor, and with OLS its
            "std error", "t", "p-value", and the 95% interval's "low" and "high".
        summary: the fit's "statistic" and "value": the observations, R², adjusted R², and with
            OLS the F statistic and its p-value, the Wald test's with robust errors; with Ridge
            or Lasso, alpha and the regressors Lasso keeps.
    '''
    model = check_model(model, 'fit')
    x, y = columns(train, target, regressors, 'fit')
    n, k = x.shape
    if n <= k + 1:
        raise ValueError(f'fit: {n} rows can\'t fit {k} regressors and an intercept; it needs {k + 2} or more.')
    if model == OLS:
        result = sm.OLS(y.to_numpy(), sm.add_constant(x.to_numpy(), has_constant='add')) \
            .fit(cov_type='HC3' if robust else 'nonrobust')
        low, high = result.conf_int(0.05).T
        coefficients = pd.DataFrame({
            TERM: [INTERCEPT] + list(x.columns), COEFFICIENT: result.params, 'std error': result.bse,
            't': result.tvalues, 'p-value': result.pvalues, 'low': low, 'high': high})
        f = 'F (robust Wald test)' if robust else 'F'
        rows = [('observations', n), ('R²', result.rsquared), ('adjusted R²', result.rsquared_adj),
                (f, float(np.squeeze(result.fvalue))), (f'{f} p-value', float(np.squeeze(result.f_pvalue)))]
    else:
        standardised, alpha = regularised.fit(x, y, model, alpha, 'fit', ' Give an alpha above 0 to fit on fewer.')
        intercept, slopes = regularised.in_units(x, y, standardised)
        coefficients = pd.DataFrame({TERM: [INTERCEPT] + list(x.columns), COEFFICIENT: [intercept, *slopes]})
        fitted = intercept + x.to_numpy() @ slopes
        r2 = r_squared(y.to_numpy(), fitted)
        rows = [('observations', n), ('R²', r2), ('adjusted R²', 1 - (1 - r2) * (n - 1) / (n - k - 1)),
                ('alpha', alpha), ('regressors kept', int((np.abs(standardised) > 0).sum()))]
    summary = pd.DataFrame(rows, columns=['statistic', 'value'])
    summary['value'] = summary['value'].astype(float)
    return Fit(coefficients=coefficients.reset_index(drop=True), summary=summary)


input_fixtures = dict(
    train=pd.DataFrame({'BMI': [22.0, 31.5, 27.1, 25.0, 35.2, 24.3, 29.8],
                        'blood pressure': [80.0, 101.0, 93.0, 84.0, 110.0, 96.0, 88.0],
                        'progression': [80.0, 210.0, 150.0, 120.0, 260.0, 101.0, 172.0]}),
    regressors=['BMI', 'blood pressure'],
)
