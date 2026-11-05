import datetime
from typing import TypedDict

import pandas as pd

import examples.forecast.sales as sales_


class Split(TypedDict):
    history: pd.DataFrame
    holdout: pd.DataFrame


def handle(table: pd.DataFrame, holdout: int = 12, split_at: datetime.datetime = None) -> Split:
    '''
    Splits a monthly table into the history a model is fitted on and the holdout it's tested on:
    the `holdout` months after the month a viewer clicked on a chart, or the last `holdout` months.

    Args:
        table: a row a month, with a column of months and others, such as forecast.monthly_sales
            gives.
        holdout: how many months to hold out, 1 to 36; 12 when left empty.
        split_at: the last month of the history, such as a chart's Selected Timestamp; the
            history ends `holdout` months before the table's end when left empty.

    Returns:
        history: the table's months up to the split, as many as there are, 24 at least.
        holdout: the `holdout` months after it.
    '''
    if not 1 <= holdout <= 36:
        raise ValueError(f'split: holdout is {holdout}; it should be from 1 to 36 months.')
    times = [name for name in table.columns if pd.api.types.is_datetime64_any_dtype(table[name])]
    if not times:
        raise ValueError(f'split: the table has no column of months; its columns are {list(table.columns)}.')
    table = table.sort_values(times[0]).reset_index(drop=True)
    months = pd.DatetimeIndex(pd.to_datetime(table[times[0]], utc=True))
    end = len(table) - holdout
    if split_at is not None:
        when = pd.Timestamp(split_at)
        when = when.tz_localize('UTC') if when.tzinfo is None else when.tz_convert('UTC')
        end = int((months <= when).sum())
    if end < 24:
        raise ValueError(f'split: the history has {max(end, 0)} months; a seasonal model needs 24 or more. Pick a later month.')
    if end + holdout > len(table):
        last = months[len(table) - holdout - 1].strftime('%B %Y')
        raise ValueError(f'split: {holdout} months after {months[end - 1].strftime("%B %Y")} go past the table\'s end; pick {last} or earlier.')
    return Split(history=table.iloc[:end].reset_index(drop=True), holdout=table.iloc[end:end + holdout].reset_index(drop=True))


input_fixtures = dict(
    table=sales_.clean(sales_.export()),
    holdout=12,
)
