import pandas as pd

GROUPS = ['fund', 'manager', 'strategy', 'substrategy', 'symbol']
PNL = ['unrealized_pnl', 'realized_pnl']


def handle(df: pd.DataFrame) -> pd.DataFrame:
    '''
    The positions as a book for a drill-down table: one row per position, its market value, its
    weight in the book and its PnL, all of which add up per group.

    Args:
        df: positions with PnL, such as pms.get_pnl, or positions.filter of it: the columns
            market_value, unrealized_pnl and realized_pnl, and any of fund, manager, strategy,
            substrategy and symbol as index levels or columns.

    Returns:
        A DataFrame with a 0-based index and one row per position, sorted by the grouping
        columns df has, in the order fund, manager, strategy, substrategy, symbol (fund only
        when df holds more than one), then the columns market_value, weight (the market value
        over the book's gross market value, the sum of the absolute values; 0.01 is 1%), pnl
        (unrealized plus realized), unrealized_pnl and realized_pnl. A Drill Down Table grouped
        by manager, strategy and substrategy, with sum as each column's aggregation, shows each
        group's totals. `df` is not changed.
    '''
    missing = [col for col in ['market_value', *PNL] if col not in df.columns]
    if missing:
        raise KeyError(f"positions.book: df has no column {missing}; it needs market_value, unrealized_pnl and "
                       "realized_pnl, as pms.get_pnl returns.")
    named = [name for name in df.index.names if name is not None]
    flat = df.reset_index(named) if named else df.reset_index(drop=True)
    levels = [name for name in GROUPS if name in flat.columns]
    if 'fund' in levels and flat['fund'].nunique() <= 1:
        levels.remove('fund')
    if not levels:
        raise KeyError(f"positions.book: df has none of the grouping columns {GROUPS}.")
    gross = flat['market_value'].abs().sum()
    book = pd.DataFrame({
        **{name: flat[name].astype(str) for name in levels},
        'market_value': flat['market_value'].astype(float),
        'weight': flat['market_value'].astype(float) / gross if gross else 0.0,
        'pnl': flat['unrealized_pnl'].astype(float) + flat['realized_pnl'].astype(float),
        'unrealized_pnl': flat['unrealized_pnl'].astype(float),
        'realized_pnl': flat['realized_pnl'].astype(float),
    })
    return book.sort_values(levels, kind='stable').reset_index(drop=True)


input_fixtures = dict(
    df=pd.DataFrame({
        'manager': ['Smith', 'Smith', 'Johnson'],
        'strategy': ['Equities', 'TechGrowth', 'Equities'],
        'substrategy': ['Momentum', 'Value', 'Momentum'],
        'symbol': ['AAPL', 'MSFT', 'AAPL'],
        'market_value': [1000.0, 3000.0, 1000.0],
        'unrealized_pnl': [50.0, -20.0, 10.0],
        'realized_pnl': [0.0, 5.0, 0.0],
    }),
)
