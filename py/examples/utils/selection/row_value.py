import pandas as pd

import examples.utils.selected as selected_


def handle(selected: pd.DataFrame = None, column: str = '', default: str = '') -> str:
    '''The value in one column of the row a viewer selected in a table, as text, to drive other
    bricks with a selection link.

    Wire a Table's, Ag Grid's or Drill Down Table's Selected Values output to `selected`. Until the
    viewer selects a row, or after they clear the selection, the brick returns `default`, so the
    bricks after it show their default view.

    Args:
        selected: the selected row, one row with the table's columns; None or empty when nothing
            is selected.
        column: the column to read, such as team or symbol. Its index levels count as columns.
        default: what to return when nothing is selected, or the column is empty in the selected
            row, as in a drill-down table's group row; '' when left empty.

    Returns:
        The value as text: numbers as they print, such as 3 or 2.5.
    '''
    row = selected_.row(selected)
    if row is None:
        return default
    if column not in row:
        raise KeyError(f"row_value: the selected row has no column {column!r}; its columns are {sorted(row)}.")
    value = row[column]
    if value is None or value == '':
        return default
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value)


input_fixtures = dict(
    selected=pd.DataFrame({'team': ['Arsenal FC'], 'points': [89]}),
    column='team',
)
