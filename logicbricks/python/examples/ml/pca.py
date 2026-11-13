import pandas as pd
from typing import TypedDict
from sklearn.decomposition import PCA

import examples.ml.models as models


class Pca(TypedDict):
    scores: pd.DataFrame
    explained: float


def handle(data: pd.DataFrame, components: int = 2) -> Pca:
    '''
    Principal component analysis: the directions along which the rows spread the most, so that a
    table of many columns can be drawn in two. It centres the columns but doesn't scale them, so
    standardise them first (ml.standardise) when their units differ.

    Args:
        data: columns of numbers, one row per item, such as ml.standardise gives; at least as
            many columns and rows as components.
        components: how many principal components to keep, 2 by default.

    Returns:
        scores: each row's coordinates along the components, in the columns PC 1, PC 2 and so on,
            with data's rows in its order and a 0-based index. Each component's sign is
            scikit-learn's, the same every run.
        explained: the share of the rows' variance that the components keep, from 0 to 1.
    '''
    values = models.numbers(data, 'ml.pca')
    if components is None or int(components) != components or components < 1:
        raise ValueError(f'ml.pca: components is a whole number from 1; it was {components}.')
    components = int(components)
    if components > min(values.shape):
        raise ValueError(f'ml.pca: {components} components need {components} columns and rows or more; '
                         f'data has {values.shape[1]} columns and {values.shape[0]} rows.')
    pca = PCA(n_components=components)
    scores = pca.fit_transform(values.to_numpy())
    return Pca(
        scores=pd.DataFrame(scores, columns=[f'PC {i + 1}' for i in range(components)]),
        explained=float(pca.explained_variance_ratio_.sum()),
    )


input_fixtures = dict(
    data=pd.DataFrame({'alcohol': [1.0, -0.4, 0.9, -1.5], 'hue': [0.6, 0.2, -1.4, 0.6],
                       'proline': [1.2, -0.7, -0.1, -0.4]}),
)
