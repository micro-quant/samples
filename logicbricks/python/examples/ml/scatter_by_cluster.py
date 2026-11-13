import pandas as pd
from typing import TypedDict

import examples.ml.models as models


class ScatterByCluster(TypedDict):
    x: pd.Series
    y: pd.Series


def handle(points: pd.DataFrame, clusters: pd.DataFrame) -> ScatterByCluster:
    '''
    Points coloured by their cluster, for a Regression Chart (X: x, Y: y), such as the rows'
    principal components by the clusters found: each cluster's points are a series of their own
    in x, so the chart draws each cluster in a color of its own, against the same y.

    Args:
        points: each row's coordinates, from the first column (the chart's horizontal axis) and
            the second (its vertical one), such as ml.pca's scores.
        clusters: each row's cluster, in the column cluster, such as ml.cluster gives, with the
            same rows in the same order.

    Returns:
        x: the first column's values, indexed by (timestamp, id): the i-th row on the i-th day
            from 2000-01-01, which only pairs it with y, and its cluster as the id, "Cluster 1"
            to "Cluster k".
        y: the second column's values, at the same timestamps, with the column's name as the id.
    '''
    values = models.numbers(points, 'ml.scatter_by_cluster')
    if values.shape[1] < 2:
        raise ValueError('ml.scatter_by_cluster: points needs two columns, the coordinates across and up.')
    found = models.labels(clusters, len(values), 'ml.scatter_by_cluster')
    across, up = values.columns[:2]
    return ScatterByCluster(
        x=models.points(values[across], [f'Cluster {number}' for number in found]),
        y=models.points(values[up], [str(up)] * len(values)),
    )


input_fixtures = dict(
    points=pd.DataFrame({'PC 1': [-2.1, -1.9, 2.0, 2.2], 'PC 2': [0.3, -0.2, 0.1, -0.4]}),
    clusters=pd.DataFrame({'cluster': [1, 1, 2, 2]}),
)
