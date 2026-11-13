from typing import TypedDict

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from examples.stats.series_helpers import column_key, to_wide

METHODS = ['pearson', 'spearman', 'kendall']


class CorrelationSignificance(TypedDict):
    correlation: pd.DataFrame
    p_values: pd.DataFrame


def handle(returns: pd.Series, method: str = 'pearson') -> CorrelationSignificance:
    '''
    The correlation of every pair of ids, such as stocks' daily returns, by Pearson's,
    Spearman's or Kendall's method, and how significant each is.

    Pearson's correlation measures how close the pair is to a straight line; Spearman's is
    Pearson's on their ranks, and Kendall's tau the share of pairs of days on which they move
    the same way, less the share on which they don't, so neither is swayed by a few large
    moves. A pair's p-value is the chance of a correlation at least as far from 0 if the two
    were unrelated, as scipy.stats' pearsonr, spearmanr and kendalltau give it: a small one,
    such as under 0.05, says the correlation is unlikely to be chance.

    Pass returns, such as performance.pct_change output, not prices: prices trend, so their
    correlations mostly measure the trend.

    Args:
        returns: a timeseries indexed by (timestamp, id), with two ids or more.
        method: "pearson", the default, "spearman" or "kendall", in any case.

    Returns:
        correlation: a square DataFrame with one row and one column per id, in the order of
            returns, holding correlations from -1 to 1. Each pair uses the timestamps where both
            have a value; with fewer than 3, or one that never changes, it has none (NaN).
        p_values: the same square of each pair's p-value, from 0 to 1, with 0 on the diagonal.
    '''
    method = str(method).strip().lower()
    if method not in METHODS:
        raise ValueError(f'correlation_significance: method is {method!r}; it must be one of {", ".join(METHODS)}.')
    wide = to_wide(returns, 'returns')
    wide.columns = ['.'.join(map(str, column_key(c))) for c in wide.columns]
    # In the order of returns, which unstacking sorted
    order = [str(i) for i in dict.fromkeys(returns.index.get_level_values(1))]
    wide = wide[[c for c in order if c in wide.columns] + [c for c in wide.columns if c not in order]]
    if wide.shape[1] < 2:
        raise ValueError('correlation_significance: returns must hold two ids or more.')
    ids = list(wide.columns)
    if method == 'kendall':
        values = wide.to_numpy()
        r, p = np.eye(len(ids)), np.zeros((len(ids), len(ids)))
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                both = ~np.isnan(values[:, i]) & ~np.isnan(values[:, j])
                first, second = values[both, i], values[both, j]
                tau = p_value = np.nan
                if len(first) >= 3 and np.ptp(first) > 0 and np.ptp(second) > 0:
                    tau, p_value = scipy_stats.kendalltau(first, second)
                r[i, j] = r[j, i] = tau
                p[i, j] = p[j, i] = p_value
    else:
        # Pearson's and Spearman's p-values are those of the t statistic r sqrt(n - 2) / sqrt(1 - r²),
        # with n - 2 degrees of freedom, as pearsonr and spearmanr give them, on each pair's days
        r = wide.corr(method=method, min_periods=3).to_numpy()
        present = wide.notna().to_numpy(dtype=float)
        n = present.T @ present
        with np.errstate(divide='ignore', invalid='ignore'):
            t = np.abs(r) * np.sqrt((n - 2) / (1 - r ** 2))
        p = np.where(np.isnan(r), np.nan, np.where(np.abs(r) >= 1, 0.0, 2 * scipy_stats.t.sf(t, n - 2)))
        np.fill_diagonal(p, 0.0)
    correlation = pd.DataFrame(r, index=ids, columns=ids)
    p_values = pd.DataFrame(p, index=ids, columns=ids)
    for frame in (correlation, p_values):
        frame.index.name = 'id'
    return CorrelationSignificance(correlation=correlation, p_values=p_values)


input_fixtures = dict(
    returns=pd.Series(
        [0.010, 0.012, -0.004, -0.006, 0.020, 0.018, -0.011, -0.009, 0.003, 0.001, 0.007, -0.002, -0.001, 0.004, 0.002],
        index=pd.MultiIndex.from_product(
            [pd.date_range('2025-01-06', periods=5, freq='B', tz='UTC'), ['BNK1', 'BNK2', 'GLD1']],
            names=['timestamp', 'id'])),
    method='spearman',
)
