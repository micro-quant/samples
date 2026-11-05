from typing import TypedDict

import numpy as np
import pandas as pd

import examples.inventory.stock as stock


class AbcCurve(TypedDict):
    x: pd.Series
    y: pd.Series


def handle(history: str = 'sample') -> AbcCurve:
    '''
    The ABC curve of a stock of products, for a Regression Chart (X: x, Y: y): the products
    ranked by annual value, each at its share of the products across and the cumulative share of
    the annual value up, coloured by its class. A steep start means a few products hold most of
    the value: class A, which inventory.policy describes.

    Args:
        history: "sample" for the made-up hardware store's 50 products in 2025, or the name or
            http(s) URL of a CSV file of daily demand, as inventory.policy reads.

    Returns:
        x: each product's rank as a share of the products, in % (2% for the first of 50), indexed
            by (timestamp, id): the i-th product on the i-th day from 2000-01-01, which only pairs
            it with y, and its class as the id, "Class A", "Class B" or "Class C".
        y: the cumulative share of the annual value up to and including it, in %, at the same
            timestamps, with the id "Cumulative value".
    '''
    # The class doesn't depend on the policy's inputs, so any will do
    table = stock.policies(stock.history(history), 95.0, 25.0, 50.0)
    rank = np.arange(1, len(table) + 1) / len(table) * 100
    return AbcCurve(
        x=stock.points(rank.round(2), 'Class ' + table['class']),
        y=stock.points(table['cumulative_share'].round(2), ['Cumulative value'] * len(table)),
    )


input_fixtures = dict(history='sample')
