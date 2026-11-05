from typing import TypedDict

import numpy as np
import pandas as pd


class Split(TypedDict):
    train: pd.DataFrame
    test: pd.DataFrame


def handle(data: pd.DataFrame, test_share: float = 0.2, seed: int = 0) -> Split:
    '''
    Splits a table's rows at random into a training set, to fit a model on, and a test set, to
    see how well it predicts rows it hasn't seen.

    Args:
        data: any table, such as regression.diabetes'.
        test_share: the share of the rows in the test set, above 0 and below 1; 0.2 when left
            empty. Each set keeps one row or more.
        seed: the seed of the random draw, so the same seed gives the same sets; 0 when left
            empty.

    Returns:
        train: the training set's rows, in their order in data.
        test: the test set's rows, in their order in data.
    '''
    if not 0 < test_share < 1:
        raise ValueError(f'split: test_share is {test_share}; it must be above 0 and below 1.')
    if seed is not None and seed < 0:
        raise ValueError(f'split: seed is {seed}; give 0 or more.')
    if len(data) < 2:
        raise ValueError(f'split: data has {len(data)} rows; it needs 2 or more, one for each set.')
    count = min(max(int(round(len(data) * test_share)), 1), len(data) - 1)
    chosen = np.zeros(len(data), dtype=bool)
    chosen[np.random.default_rng(seed).permutation(len(data))[:count]] = True
    return Split(train=data[~chosen].reset_index(drop=True), test=data[chosen].reset_index(drop=True))


input_fixtures = dict(
    data=pd.DataFrame({'BMI': [22.0, 31.5, 27.1, 25.0, 35.2], 'progression': [80.0, 210.0, 150.0, 120.0, 260.0]}),
    test_share=0.4,
)
