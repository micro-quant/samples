from typing import TypedDict

import numpy as np
import pandas as pd

import examples.forecast.sales as sales_


class MonthlySales(TypedDict):
    table: pd.DataFrame
    chart: pd.Series


def handle(log: bool = False) -> MonthlySales:
    '''
    A made-up garden centre's monthly sales from 2016 to 2024, loaded from its till's export and
    cleaned for a model: each month as a date, its first day at midnight UTC, rather than text,
    and March 2020, which the export lacks, filled by the line between February and April. As a
    table, which bricks in R take as a data.frame with its dates as dates, and as a line chart.

    Args:
        log: whether to give the sales' natural logarithm, for a model whose seasonal swings grow
            with the level; False when left empty.

    Returns:
        table: a row a month, with the columns month (a timestamp) and sales, in thousands of
            euros, or their logarithm with log.
        chart: the same as a timeseries indexed by (timestamp, id), with the id Sales, or Log
            sales.
    '''
    table = sales_.clean(sales_.export())
    if log:
        table['sales'] = np.log(table['sales'])
    index = pd.MultiIndex.from_arrays([table['month'], ['Log sales' if log else 'Sales'] * len(table)], names=['timestamp', 'id'])
    return MonthlySales(table=table, chart=pd.Series(table['sales'].to_numpy(), index=index))


input_fixtures = dict(log=False)
