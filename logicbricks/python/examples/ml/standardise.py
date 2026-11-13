import pandas as pd

import examples.ml.models as models


def handle(data: pd.DataFrame, standardise: bool = True) -> pd.DataFrame:
    '''
    Puts columns of numbers on one scale, so that none counts more in a distance just for its
    units: each value becomes a z-score, its distance from its column's mean in the column's
    standard deviations (taken over the rows, dividing by their count, as scikit-learn's
    StandardScaler does).

    Args:
        data: columns of numbers, one row per item, such as ml.features gives.
        standardise: True gives the z-scores; False gives data unchanged, to compare.

    Returns:
        The same rows and columns, as floats with a fresh 0-based index. A column with the same
        value in every row has no spread, so its z-scores are all 0.
    '''
    values = models.numbers(data, 'ml.standardise')
    if not standardise:
        return values
    # A constant column's computed spread is often a rounding error, such as 1e-16, rather than 0,
    # so a column counts as constant when its values are all equal, not when its spread is 0
    constant = (values.max() == values.min()).to_numpy()
    z = (values - values.mean()) / values.std(ddof=0).where(~constant, 1.0)
    z.loc[:, constant] = 0.0
    return z


input_fixtures = dict(
    data=pd.DataFrame({'alcohol': [13.2, 12.4, 13.9], 'proline': [1050.0, 520.0, 680.0]}),
)
