import pandas as pd

import examples.ml.models as models


def handle(data: pd.DataFrame, features: list[str] = None) -> pd.DataFrame:
    '''
    The columns a model learns from: some of a table's columns of numbers, picked by name.

    Args:
        data: one row per item, such as ml.wine's wines.
        features: the names of the columns to keep, in the order to keep them. None or an empty
            list keeps every column of numbers.

    Returns:
        The columns, as floats, with data's rows in its order and a fresh 0-based index, so that
        the other ml bricks' results line up with data's rows. A name that isn't a column, a
        column that isn't numbers, or a missing value is an error.
    '''
    if not isinstance(data, pd.DataFrame):
        raise ValueError('ml.features: data must be a table.')
    if features is None or len(features) == 0:
        features = [col for col in data.columns if pd.api.types.is_numeric_dtype(data[col])]
    features = list(dict.fromkeys(features))
    unknown = [name for name in features if name not in data.columns]
    if unknown:
        raise ValueError(f'ml.features: data has no column {unknown}.')
    return models.numbers(data[features], 'ml.features')


input_fixtures = dict(
    data=pd.DataFrame({'alcohol': [13.2, 12.4, 13.9], 'hue': [1.04, 0.95, 0.57],
                       'cultivar': ['Cultivar 1', 'Cultivar 2', 'Cultivar 3']}),
    features=['alcohol', 'hue'],
)
