import pandas as pd
from sklearn.metrics import silhouette_score

import examples.ml.models as models


def handle(data: pd.DataFrame, clusters: pd.DataFrame) -> float:
    '''
    How well separated clusters are: the mean silhouette of the rows. A row's silhouette is
    (b - a) / max(a, b), where a is its mean distance to the other rows of its cluster and b its
    mean distance to the rows of the nearest other cluster.

    Args:
        data: the columns of numbers the clusters were found in, one row per item, such as
            ml.standardise gives.
        clusters: each row's cluster, in the column cluster, such as ml.cluster gives.

    Returns:
        A number from -1 to 1: near 1 when the clusters are compact and far apart, near 0 when
        they overlap, below 0 when rows sit closer to another cluster than to their own.
    '''
    values = models.numbers(data, 'ml.silhouette')
    found = models.labels(clusters, len(values), 'ml.silhouette')
    count = len(set(found))
    if not 2 <= count < len(values):
        raise ValueError(f'ml.silhouette: it needs from 2 clusters to one less than the rows; there are {count}.')
    return float(silhouette_score(values.to_numpy(), found))


input_fixtures = dict(
    data=pd.DataFrame({'x': [0.0, 0.0, 4.0, 4.0], 'y': [0.0, 1.0, 0.0, 1.0]}),
    clusters=pd.DataFrame({'cluster': [1, 1, 2, 2]}),
)
