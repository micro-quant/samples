import pandas as pd

import examples.ml.models as models


def handle(data: pd.DataFrame, k: int = 3, method: str = 'k-means') -> pd.DataFrame:
    '''
    Groups rows into k clusters of rows close to each other, by straight-line distance over the
    columns, so standardise them first (ml.standardise) when their units differ.

    Args:
        data: columns of numbers, one row per item, such as ml.standardise gives.
        k: the number of clusters, from 2 to one less than the number of rows.
        method: "k-means", which moves k centres until each row is closest to its own cluster's
            (the best of 10 starts, from a fixed seed, so the same data gives the same clusters),
            or "hierarchical (Ward)", which starts with each row on its own and joins, step by
            step, the two clusters whose joining adds the least to the within-cluster variance.

    Returns:
        One row per row of data, in its order, with a 0-based index and the column cluster: the
        row's cluster, a number from 1 to k. The clusters are numbered in the order they first
        appear in data's rows.
    '''
    values = models.numbers(data, 'ml.cluster')
    k = models.check_k(k, len(values), 'ml.cluster')
    return pd.DataFrame({models.CLUSTER: models.fit(values, k, method, 'ml.cluster')})


input_fixtures = dict(
    data=pd.DataFrame({'x': [0.0, 0.2, 5.0, 5.1, 9.8, 10.0], 'y': [0.0, 0.1, 5.2, 4.9, 0.1, 0.0]}),
    k=3,
)
