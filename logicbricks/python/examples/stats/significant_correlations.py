from typing import TypedDict

import numpy as np
import pandas as pd


class SignificantCorrelations(TypedDict):
    correlation: pd.DataFrame
    share: float


def handle(correlation: pd.DataFrame, p_values: pd.DataFrame, level: float = 0.05) -> SignificantCorrelations:
    '''
    A correlation matrix with only its significant correlations: those whose p-value is under
    the significance level, so that a heatmap mutes the others.

    Each pair is tested on its own, so at a level of 0.05 about one pair in twenty of unrelated
    ids still looks significant by chance.

    Args:
        correlation: a square DataFrame of correlations, such as stats.correlation_significance's, in any
            order of its ids, such as stats.hierarchical_order's.
        p_values: the p-value of each pair, with the same ids, such as stats.correlation_significance's.
        level: the significance level, above 0 and below 1; 0.05 when left empty.

    Returns:
        correlation: the correlations in the same order, with no value (NaN) where the p-value is
            the level or more, or missing. The diagonal stays.
        share: the share of pairs, each counted once, whose correlation is significant, from 0
            to 1.
    '''
    if not 0 < level < 1:
        raise ValueError(f'significant_correlations: level is {level}; it must be above 0 and below 1.')
    ids = [str(c) for c in correlation.columns]
    if [str(i) for i in correlation.index] != ids:
        raise ValueError('significant_correlations: correlation must be square, with the same ids as its rows and columns.')
    p_values = p_values.copy()
    p_values.index = [str(i) for i in p_values.index]
    p_values.columns = [str(c) for c in p_values.columns]
    if set(p_values.index) != set(ids) or set(p_values.columns) != set(ids):
        raise ValueError('significant_correlations: p_values must have the same ids as correlation.')
    p = p_values.loc[ids, ids].to_numpy(dtype=float)
    keep = (p < level) | np.eye(len(ids), dtype=bool)
    pairs = np.triu_indices(len(ids), 1)
    share = float(keep[pairs].mean()) if len(ids) > 1 else 0.0
    return SignificantCorrelations(correlation=correlation.where(keep), share=share)


input_fixtures = dict(
    correlation=pd.DataFrame([[1.0, 0.9, 0.1], [0.9, 1.0, 0.2], [0.1, 0.2, 1.0]],
                             index=pd.Index(['BNK1', 'BNK2', 'GLD1'], name='id'), columns=['BNK1', 'BNK2', 'GLD1']),
    p_values=pd.DataFrame([[0.0, 0.001, 0.6], [0.001, 0.0, 0.4], [0.6, 0.4, 0.0]],
                          index=pd.Index(['BNK1', 'BNK2', 'GLD1'], name='id'), columns=['BNK1', 'BNK2', 'GLD1']),
    level=0.05,
)
