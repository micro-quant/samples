import numpy as np
import pandas as pd

from examples.regression.models import TARGET, columns


def handle(train: pd.DataFrame, target: str = TARGET, regressors: list[str] = None) -> pd.DataFrame:
    '''
    Each regressor's variance inflation factor (VIF): how much its correlation with the other
    regressors inflates the variance of its coefficient. 1 means none; above 5 or 10, the
    regressor mostly repeats the others, and its coefficient is unreliable on its own.

    A regressor's VIF is 1 / (1 - R²) of its regression, with an intercept, on the other
    regressors, as statsmodels' variance_inflation_factor gives it on a table with a constant.

    Args:
        train: the rows the model is fit on, such as regression.split's training set.
        target: the column the model explains, which is left out; "progression" when left
            empty.
        regressors: the regressors; every other column when left empty.

    Returns:
        A table with a row per regressor, from the highest VIF: its "regressor" and "VIF". With
        one regressor, its VIF is 1. A regressor the others explain exactly has an infinite VIF,
        and one with the same value in every row has none (NaN), last: it has no variance to
        inflate.
    '''
    x, _ = columns(train, target, regressors, 'vif')
    values = x.to_numpy()
    factors = []
    for j in range(values.shape[1]):
        others = np.column_stack([np.ones(len(values)), np.delete(values, j, axis=1)])
        own = values[:, j]
        # Sums that should be 0 come out as rounding errors, such as 1e-30, so a constant regressor
        # is one whose values are all equal, and a perfect fit one that leaves a negligible share
        if own.max() == own.min():
            factors.append(float('nan'))
            continue
        fitted = others @ np.linalg.lstsq(others, own, rcond=None)[0]
        total = ((own - own.mean()) ** 2).sum()
        unexplained = ((own - fitted) ** 2).sum()
        factors.append(float(total / unexplained) if unexplained > total * 1e-12 else float('inf'))
    table = pd.DataFrame({'regressor': list(x.columns), 'VIF': factors})
    return table.sort_values('VIF', ascending=False, kind='stable').reset_index(drop=True)


input_fixtures = dict(
    train=pd.DataFrame({'cholesterol': [150.0, 210.0, 180.0, 240.0, 170.0, 200.0],
                        'LDL': [80.0, 140.0, 105.0, 160.0, 98.0, 121.0],
                        'BMI': [22.0, 31.5, 27.1, 25.0, 35.2, 24.3],
                        'progression': [80.0, 210.0, 150.0, 120.0, 260.0, 101.0]}),
)
