import numpy as np
import pandas as pd
from typing import TypedDict

from scipy import stats as scipy_stats

from examples.stats.series_helpers import single_series, with_key


class OlsData(TypedDict):
    stats: pd.DataFrame
    x: pd.Series
    y: pd.Series
    estimated_y: pd.Series


def _prepare(ts: pd.Series, name: str, convert_to_returns: bool):
    '''(key, values by timestamp) of a one-series timeseries, as returns if asked, without NaN.'''
    key, series = single_series(ts, name)
    if convert_to_returns:
        series = series.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    return key, series


def _t_stat(estimate: float, stderr: float) -> float:
    with np.errstate(divide='ignore', invalid='ignore'):
        return float(np.float64(estimate) / np.float64(stderr))


def handle(dependent: pd.Series, regressors: pd.Series, convert_to_returns=True) -> OlsData:
    """
    Ordinary least squares fit of one series on another: y = alpha + beta * x.

    Each input must hold one series. With convert_to_returns, both are first turned into
    returns (0.01 is 1%): each value over the series' previous available value, minus 1.
    The fit uses the timestamps where both series have a value; timestamps where either is
    missing are dropped. It needs at least 3 such timestamps.

    Inputs:
        dependent: the series to explain (y), a timeseries indexed by (timestamp, id) or
            (timestamp, id, field) that holds one series. Use utils.series.filter_single to
            pick one from a timeseries with several.
        regressors: the explanatory series (x), in the same format. One series only.
        convert_to_returns: turn prices into returns before fitting (default True). Set it
            to False when the inputs already are returns, such as performance.pct_change
            output.

    Returns:
        stats: a DataFrame with one column, "stats", and these rows, in this order:
            alpha: the intercept, in units of y.
            beta: the slope.
            t_stat: alpha's t-statistic (alpha over its standard error).
            p_value: alpha's two-sided p-value, from a t distribution with n - 2 degrees of
                freedom.
            beta_t_stat: beta's t-statistic.
            beta_p_value: beta's two-sided p-value.
            r_squared: the share of y's variance the fit explains, from 0 to 1.
            These match scipy.stats.linregress.
        x: the regressors values used in the fit, with their original index.
        y: the dependent values used in the fit, with their original index.
        estimated_y: alpha + beta * x at the same timestamps, indexed by (timestamp, id)
            with id "ŷ".
    """
    y_key, y = _prepare(dependent, 'dependent', convert_to_returns)
    x_key, x = _prepare(regressors, 'regressors', convert_to_returns)
    pairs = pd.concat([x.rename('x'), y.rename('y')], axis=1, join='inner').dropna()
    n = len(pairs)
    if n < 3:
        raise ValueError(
            'ols needs at least 3 timestamps where both dependent and regressors have a '
            f'value, but found {n}')
    if pairs['x'].nunique() < 2:
        raise ValueError('regressors has the same value at every timestamp, so no line can be fitted')

    fit = scipy_stats.linregress(pairs['x'].to_numpy(), pairs['y'].to_numpy())
    alpha_t = _t_stat(fit.intercept, fit.intercept_stderr)
    alpha_p = float(2 * scipy_stats.t.sf(abs(alpha_t), n - 2))
    beta_t = _t_stat(fit.slope, fit.stderr)
    stats = pd.DataFrame(
        {'stats': [float(fit.intercept), float(fit.slope), alpha_t, alpha_p,
                   beta_t, float(fit.pvalue), float(fit.rvalue) ** 2]},
        index=['alpha', 'beta', 't_stat', 'p_value', 'beta_t_stat', 'beta_p_value', 'r_squared'])

    timestamps = pairs.index
    estimated_y = pd.Series(
        (fit.intercept + fit.slope * pairs['x']).to_numpy(),
        index=with_key(timestamps, ('ŷ',), ['timestamp', 'id']))
    return {
        "stats": stats,
        "x": pd.Series(pairs['x'].to_numpy(), index=with_key(timestamps, x_key, regressors.index.names)),
        "y": pd.Series(pairs['y'].to_numpy(), index=with_key(timestamps, y_key, dependent.index.names)),
        "estimated_y": estimated_y,
    }


input_fixtures = dict(
    dependent=pd.Series(
        [100.0, 101.2, 100.5, 102.3, 103.0, 102.1, 104.2, 105.0, 104.1, 106.3],
        index=pd.MultiIndex.from_product(
            [pd.bdate_range('2024-01-02', periods=10), ['AAA']], names=['timestamp', 'id'])),
    regressors=pd.Series(
        [50.0, 50.4, 50.1, 50.9, 51.2, 50.8, 51.6, 52.0, 51.7, 52.5],
        index=pd.MultiIndex.from_product(
            [pd.bdate_range('2024-01-02', periods=10), ['MKT']], names=['timestamp', 'id'])),
)
