import pandas as pd
from typing import TypedDict

import examples.utils.selected as selected_

LEVELS = ['manager', 'strategy', 'substrategy', 'symbol']


class Selection(TypedDict):
    fund: str
    manager: str
    strategy: str
    substrategy: str
    symbol: str
    label: str


def handle(selected: pd.DataFrame = None) -> Selection:
    '''
    The fund, manager, strategy, substrategy and symbol of the row a viewer selected in a table
    of positions, such as a Drill Down Table of positions.book, to filter other bricks by them.

    Wire the table's Selected Values output to `selected`, and each output to the input of the
    same name of pms.get_daily_pnl, pms.risk or positions.filter. A group row selects its group:
    the levels below it come back empty, which those bricks read as every value.

    Args:
        selected: the selected row, with any of the columns or index levels fund, manager,
            strategy, substrategy and symbol; None or empty when nothing is selected. fund is
            the first level when the row has it, as positions.book gives it for a book of more
            than one fund.

    Returns:
        fund, manager, strategy, substrategy, symbol: the selected row's values, '' for a level
            it doesn't set (fund is '' when the row has no fund), and all '' when nothing is
            selected.
        label: the selection as a title, its levels joined with " › ", such as
            "Smith › Equities" or "BetaFund › Smith", or "All positions".
    '''
    row = selected_.row(selected) or {}
    levels = (['fund'] if 'fund' in row else []) + LEVELS
    values = {level: _text(row.get(level)) for level in ['fund'] + LEVELS}
    # A level below an empty one is the table's filler, not a selection
    for i, level in enumerate(levels):
        if values[level] == '':
            for below in levels[i + 1:]:
                values[below] = ''
            break
    chosen = [values[level] for level in levels if values[level]]
    return Selection(**values, label=' › '.join(chosen) if chosen else 'All positions')


def _text(value):
    return '' if value is None else str(value)


input_fixtures = dict(
    selected=pd.DataFrame({'manager': ['Smith'], 'strategy': ['Equities'], 'substrategy': [''], 'symbol': [''],
                           'market_value': [0.0]}),
)
