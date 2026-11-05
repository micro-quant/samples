from typing import TypedDict

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from examples.regression.models import points


class Qq(TypedDict):
    theoretical: pd.Series
    ordered: pd.Series
    line: pd.Series


def handle(residuals: pd.Series) -> Qq:
    '''
    A Q-Q plot of residuals against a normal distribution: their standardised values, in order,
    against the normal quantiles at the same ranks. Normal residuals lie on the line y = x;
    heavy tails bend away from it at the ends.

    The quantiles are scipy.stats.probplot's, at Filliben's plotting positions.

    Args:
        residuals: a timeseries of residuals, such as regression.residuals', or any values.

    Returns:
        theoretical: the normal quantiles, one a day from 1 January 2000 with the id "normal
            quantile", a Regression Chart's X.
        ordered: the residuals' z-scores, in order, with the id "standardised residual", its Y.
        line: the normal quantiles again, with the id "normal", its Estimated Y: the line y = x.
    '''
    values = pd.Series(residuals).astype(float).to_numpy()
    values = values[np.isfinite(values)]
    if len(values) < 3:
        raise ValueError(f'qq: residuals has {len(values)} values; it needs 3 or more.')
    # Equal values' computed spread is often a rounding error rather than 0, so they're tested as equal
    constant = values.max() == values.min()
    z = np.zeros(len(values)) if constant else (values - values.mean()) / values.std(ddof=1)
    (quantiles, ordered), _ = scipy_stats.probplot(z, dist='norm')
    return Qq(theoretical=points(quantiles, 'normal quantile'), ordered=points(ordered, 'standardised residual'),
              line=points(quantiles, 'normal'))


input_fixtures = dict(residuals=pd.Series([-1.2, 0.4, 2.5, -0.3, 0.1, -0.8, 1.1]))
