import pandas as pd
from typing import TypedDict
from sklearn.metrics import silhouette_score

import examples.ml.models as models


class Elbow(TypedDict):
    k: pd.Series
    within: pd.Series
    silhouette: pd.Series


def handle(data: pd.DataFrame, method: str = 'k-means', k_min: int = 2, k_max: int = 10) -> Elbow:
    '''
    How the clusters change with their number, to choose k: for each k from k_min to k_max, the
    rows are clustered as ml.cluster does, and measured. The within-cluster sum of squares falls
    as k grows, and the elbow where it stops falling fast suggests a k; the mean silhouette is
    highest where the clusters are best separated. For a Regression Chart each (X: k, Y: within,
    or Y: silhouette).

    Args:
        data: columns of numbers, one row per item, such as ml.standardise gives.
        method: "k-means" or "hierarchical (Ward)", as for ml.cluster.
        k_min: the smallest k, from 2.
        k_max: the largest k, less than the number of rows and no more than the number of
            distinct rows; 20 at most.

    Returns:
        k: each k, as a series indexed by (timestamp, id), with the id k and the i-th k on the
            i-th day from 2000-01-01, which only pairs it with the other outputs' values.
        within: each k's within-cluster sum of squares: each row's squared distance to its
            cluster's mean, added up, at the same timestamps with the id
            "within-cluster sum of squares".
        silhouette: each k's mean silhouette, from -1 to 1, as ml.silhouette gives, at the same
            timestamps with the id "mean silhouette".
    '''
    values = models.numbers(data, 'ml.elbow')
    k_min = models.check_k(k_min, len(values), 'ml.elbow')
    k_max = models.check_k(k_max, len(values), 'ml.elbow')
    if not k_min <= k_max <= 20:
        raise ValueError(f'ml.elbow: k_max ({k_max}) must be from k_min ({k_min}) to 20.')
    distinct = len(values.drop_duplicates())
    if distinct < 2:
        raise ValueError('ml.elbow: every row is the same point, so there are no clusters to find.')
    if distinct < k_max:
        raise ValueError(f'ml.elbow: the rows are {distinct} distinct points, too few for k_max ({k_max}) clusters; '
                         f'k_max must be {distinct} or less.')
    ks = list(range(k_min, k_max + 1))
    within, silhouette = [], []
    for k in ks:
        found = models.fit(values, k, method, 'ml.elbow')
        within.append(models.within(values, found))
        silhouette.append(silhouette_score(values.to_numpy(), found))
    return Elbow(
        k=models.points(ks, ['k'] * len(ks)),
        within=models.points(within, ['within-cluster sum of squares'] * len(ks)),
        silhouette=models.points(silhouette, ['mean silhouette'] * len(ks)),
    )


input_fixtures = dict(
    data=pd.DataFrame({'x': [0.0, 0.2, 5.0, 5.1, 9.8, 10.0], 'y': [0.0, 0.1, 5.2, 4.9, 0.1, 0.0]}),
    k_max=4,
)
