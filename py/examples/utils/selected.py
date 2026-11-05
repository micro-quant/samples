'''What a dagboard's visualization sends back when its viewer selects something, read the same way
by every brick that takes a selection. This module has no handle, so the worker doesn't list it.

A brick input wired to a widget's selection output, such as a table's Selected Values or a time
chart's Selected Range, gets None until the viewer selects something, when the dagboard's default
value for that output is none, and an empty value once they clear it. Each function here gives
None for both, so the brick shows everything until something is selected.
'''
import math

import numpy as np
import pandas as pd


def row(selected):
    '''The first row of a table's Selected Values, as {column: value}, with the index levels that
    have names first; None when nothing is selected.

    A drill-down table's group row sends every column, with the groups above and at the clicked
    level set and the others empty ('' for text, 0 for numbers).
    '''
    if not isinstance(selected, pd.DataFrame) or selected.empty or len(selected.columns) == 0:
        return None
    named = [name for name in selected.index.names if name is not None]
    frame = selected.reset_index(named) if named else selected
    return {str(column): _plain(value) for column, value in frame.iloc[0].items()}


def span(selected):
    '''The first and last timestamps of a time chart's Selected Range, or of any timeseries indexed
    by (timestamp, ...), as UTC Timestamps; None when nothing is selected.'''
    if not isinstance(selected, pd.Series) or selected.empty:
        return None
    index = selected.index
    level = 'timestamp' if 'timestamp' in index.names else 0
    times = pd.to_datetime(pd.Index(index.get_level_values(level)), utc=True)
    return times.min(), times.max()


def ids(selected):
    '''The ids of a time chart's selected points, its index level id (or its second level), each
    once in order; [] when nothing is selected.'''
    if not isinstance(selected, pd.Series) or selected.empty or selected.index.nlevels < 2:
        return []
    level = 'id' if 'id' in selected.index.names else 1
    return [str(value) for value in dict.fromkeys(selected.index.get_level_values(level))]


def _plain(value):
    '''A cell as a plain Python value: numpy scalars unwrapped, and missing values None.'''
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or value is pd.NaT or value is pd.NA:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    return value
