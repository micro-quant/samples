import pandas as pd

import examples.ml.models as models


def handle(data: pd.DataFrame, clusters: pd.DataFrame) -> pd.DataFrame:
    '''
    What each cluster is like: the mean of each column over its rows, which is its centre. Pass
    the columns before standardising (ml.features) to read the means in their own units.

    Args:
        data: columns of numbers, one row per item, such as ml.features gives.
        clusters: each row's cluster, in the column cluster, such as ml.cluster gives, with the
            same rows in the same order.

    Returns:
        One row per cluster, in order, with a 0-based index and the columns cluster ("Cluster 1"
        to "Cluster k"), size (its number of rows), then data's columns, each the mean of the
        cluster's rows.
    '''
    values = models.numbers(data, 'ml.cluster_centres')
    found = models.labels(clusters, len(values), 'ml.cluster_centres')
    means = values.groupby(found).mean().sort_index()
    sizes = pd.Series(found).value_counts().reindex(means.index)
    table = pd.DataFrame({
        models.CLUSTER: [f'Cluster {number}' for number in means.index],
        'size': sizes.to_numpy().astype('int64'),
    })
    return pd.concat([table, means.reset_index(drop=True)], axis=1)


input_fixtures = dict(
    data=pd.DataFrame({'alcohol': [13.2, 13.6, 12.1, 12.3], 'proline': [1050.0, 1120.0, 500.0, 460.0]}),
    clusters=pd.DataFrame({'cluster': [1, 1, 2, 2]}),
)
