import numpy as np
import pandas as pd


def handle(correlation: pd.DataFrame, p_values: pd.DataFrame, count: int = 5) -> pd.DataFrame:
    '''
    The strongest and the weakest pairs of a correlation matrix, with their p-values: the pairs
    farthest from 0, either way, and the closest to it.

    Args:
        correlation: a square DataFrame of correlations, such as stats.correlation_significance's.
        p_values: the p-value of each pair, with the same ids, such as stats.correlation_significance's.
        count: how many pairs of each, from 1; 5 when left empty.

    Returns:
        A table with a row for each pair: "strength", "strongest" or "weakest"; "first" and
        "second", the pair's ids, in the order of correlation; its "correlation"; and its
        "p-value". The strongest come first, from the farthest from 0, then the weakest, from
        the closest. A pair with no correlation (NaN) is left out, and so is a pair among the
        strongest from the weakest, when there are few.
    '''
    if count < 1:
        raise ValueError(f'correlation_pairs: count is {count}; it must be 1 or more.')
    ids = [str(c) for c in correlation.columns]
    if [str(i) for i in correlation.index] != ids:
        raise ValueError('correlation_pairs: correlation must be square, with the same ids as its rows and columns.')
    p_values = p_values.copy()
    p_values.index = [str(i) for i in p_values.index]
    p_values.columns = [str(c) for c in p_values.columns]
    for name, have in (('rows', list(p_values.index)), ('columns', list(p_values.columns))):
        lacking = [i for i in ids if i not in have]
        if lacking:
            raise LookupError(f'correlation_pairs: p_values has no {name} for {lacking}; '
                              'it needs the same ids as correlation.')
    values = correlation.to_numpy(dtype=float)
    rows = [(ids[i], ids[j], values[i, j], float(p_values.loc[ids[i], ids[j]]))
            for i, j in zip(*np.triu_indices(len(ids), 1)) if not np.isnan(values[i, j])]
    pairs = pd.DataFrame(rows, columns=['first', 'second', 'correlation', 'p-value'])
    # The stable sort keeps a tie in the order of correlation
    by_strength = pairs.assign(size=pairs['correlation'].abs()).sort_values('size', ascending=False, kind='stable')
    strongest = by_strength.head(count)
    weakest = by_strength.drop(strongest.index).sort_values('size', kind='stable').head(count)
    table = pd.concat([strongest.assign(strength='strongest'), weakest.assign(strength='weakest')])
    return table[['strength', 'first', 'second', 'correlation', 'p-value']].reset_index(drop=True)


input_fixtures = dict(
    correlation=pd.DataFrame([[1.0, 0.9, 0.1], [0.9, 1.0, -0.2], [0.1, -0.2, 1.0]],
                             index=pd.Index(['BNK1', 'BNK2', 'GLD1'], name='id'), columns=['BNK1', 'BNK2', 'GLD1']),
    p_values=pd.DataFrame([[0.0, 0.001, 0.6], [0.001, 0.0, 0.4], [0.6, 0.4, 0.0]],
                          index=pd.Index(['BNK1', 'BNK2', 'GLD1'], name='id'), columns=['BNK1', 'BNK2', 'GLD1']),
    count=1,
)
