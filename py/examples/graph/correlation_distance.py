import numpy as np
import pandas as pd


def handle(correlation: pd.DataFrame) -> pd.DataFrame:
    '''
    The distance between each pair of a correlation matrix's ids, by Mantegna's metric,
    d = sqrt(2 (1 - ρ)): 0 for a perfect correlation, sqrt(2) for none and 2 for a perfectly
    opposite one. Unlike 1 - ρ, it's a true distance, so the minimum spanning tree of these
    distances links each id to those it moves with most (Mantegna, 1999).

    For that tree, the tree of the closest correlations, pass the distances to
    graph.weight_matrix_to_arcs with keep_zero set, so that a pair whose correlation is 1 keeps
    its arc, then to graph.minimum_spanning_tree with its default. It's the same tree as the
    maximum spanning tree of the correlations themselves (graph.minimum_spanning_tree with
    maximum set), since d falls as ρ rises, but graph.centrality reads its weights as distances.

    Args:
        correlation: a square DataFrame of correlations, with the same ids as its rows and its
            columns, such as stats.correlation_significance's.

    Returns:
        The distances, in the same square. A pair with no correlation (NaN) has no distance.
    '''
    ids = [str(c) for c in correlation.columns]
    if [str(i) for i in correlation.index] != ids:
        raise ValueError('correlation_distance: correlation must be square, with the same ids as its rows and columns.')
    values = np.clip(correlation.to_numpy(dtype=float), -1, 1)
    distance = pd.DataFrame(np.sqrt(2 * (1 - values)), index=pd.Index(ids, name=correlation.index.name), columns=ids)
    return distance


input_fixtures = dict(
    correlation=pd.DataFrame([[1.0, 0.5, -1.0], [0.5, 1.0, 0.0], [-1.0, 0.0, 1.0]],
                             index=pd.Index(['BNK1', 'BNK2', 'GLD1'], name='id'), columns=['BNK1', 'BNK2', 'GLD1']),
)
