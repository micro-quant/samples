import pandas as pd
from typing import TypedDict
from sklearn.metrics import adjusted_rand_score

import examples.ml.models as models


class Agreement(TypedDict):
    adjusted_rand: float
    crosstab: pd.DataFrame


def handle(clusters: pd.DataFrame, data: pd.DataFrame, label: str = 'cultivar') -> Agreement:
    '''
    How far clusters found without the labels agree with labels known for the same rows, such as
    the Wine data's cultivars.

    Args:
        clusters: each row's cluster, in the column cluster, such as ml.cluster gives.
        data: the same rows in the same order, with the known labels in a column, such as
            ml.wine's wines.
        label: the name of data's column of known labels, cultivar by default.

    Returns:
        adjusted_rand: the adjusted Rand index of the clusters and the labels: the share of pairs
            of rows that both put together or both keep apart, adjusted for chance. 1 is the same
            grouping, whatever the clusters' numbers; around 0 is no better than chance.
        crosstab: how many rows of each label fall in each cluster: one row per label, sorted,
            with a 0-based index, the label's column, then a column per cluster, "Cluster 1" to
            "Cluster k".
    '''
    if not isinstance(data, pd.DataFrame) or label not in data.columns:
        raise ValueError(f'ml.agreement: data has no column {label!r} of known labels.')
    if data[label].isna().any():
        raise ValueError(f'ml.agreement: the column {label!r} has missing labels.')
    known = data[label].astype(str).to_numpy()
    found = models.labels(clusters, len(known), 'ml.agreement')
    counts = pd.crosstab(pd.Series(known, name=label), pd.Series(found, name=models.CLUSTER))
    counts.columns = [f'Cluster {number}' for number in counts.columns]
    return Agreement(
        adjusted_rand=float(adjusted_rand_score(known, found)),
        crosstab=counts.astype('int64').reset_index().rename_axis(columns=None),
    )


input_fixtures = dict(
    clusters=pd.DataFrame({'cluster': [1, 1, 2, 2, 2]}),
    data=pd.DataFrame({'cultivar': ['Cultivar 1', 'Cultivar 1', 'Cultivar 2', 'Cultivar 2', 'Cultivar 1']}),
)
