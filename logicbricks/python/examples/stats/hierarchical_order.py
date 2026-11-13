import numpy as np
import pandas as pd
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform


def handle(correlation: pd.DataFrame) -> pd.DataFrame:
    '''
    A correlation matrix with its ids reordered so that those that move together sit side by
    side, and its blocks, such as a sector's stocks, show in a heatmap.

    The order is that of a hierarchical clustering's tree: average linkage on the distance
    1 - ρ, 0 for a perfect correlation and 2 for a perfectly opposite one, with scipy's optimal
    leaf ordering, which flips the tree's branches so that neighbours are as alike as they can
    be. A pair with no correlation (NaN) counts as uncorrelated, at a distance of 1.

    Args:
        correlation: a square DataFrame of correlations, with the same ids as its rows and its
            columns, such as stats.correlation_significance's or stats.correlation_matrix's.

    Returns:
        The same correlations, with the rows and the columns in the new order.
    '''
    ids = [str(c) for c in correlation.columns]
    if [str(i) for i in correlation.index] != ids:
        raise ValueError('hierarchical_order: correlation must be square, with the same ids as its rows and columns.')
    if len(ids) < 3:
        return correlation.copy()
    distance = 1 - correlation.to_numpy(dtype=float)
    distance = np.clip(np.nan_to_num((distance + distance.T) / 2, nan=1.0), 0, 2)
    np.fill_diagonal(distance, 0)
    condensed = squareform(distance, checks=False)
    tree = hierarchy.optimal_leaf_ordering(hierarchy.linkage(condensed, method='average'), condensed)
    order = hierarchy.leaves_list(tree)
    return correlation.iloc[order, order]


input_fixtures = dict(
    correlation=pd.DataFrame(
        [[1.0, 0.1, 0.8, 0.0], [0.1, 1.0, 0.2, 0.7], [0.8, 0.2, 1.0, 0.1], [0.0, 0.7, 0.1, 1.0]],
        index=pd.Index(['BNK1', 'NRG1', 'BNK2', 'NRG2'], name='id'), columns=['BNK1', 'NRG1', 'BNK2', 'NRG2']),
)
