import numpy as np
import pandas as pd
import examples.pms.client as pms
from examples.utils.frames import empty_timeseries
from datetime import datetime, timedelta, timezone
from typing import TypedDict

LEVELS = ['fund', 'manager', 'strategy', 'substrategy', 'symbol']


class Risk(TypedDict):
    contributions: pd.DataFrame
    drawdown: pd.Series


def handle(
    start_date: datetime,
    end_date: datetime,
    fund: str = None,
    manager: str = None,
    strategy: str = None,
    substrategy: str = None,
    symbol: str = None,
) -> Risk:
    '''
    Where the risk of a selection of the sample portfolio system's positions comes from: each
    position's contribution to the volatility of the selection's daily PnL, and the selection's
    drawdown. The system is synthetic and made up, meant for demos (see pms.get_pnl).

    Each business day's PnL is the running total pms.get_daily_pnl gives, realized plus
    unrealized, per position; its daily change is the day's PnL. A position's contribution is the
    covariance of its daily PnL with the selection's, over the selection's standard deviation, so
    the contributions add up to the selection's volatility, and a hedge contributes less than
    nothing.

    Args:
        start_date: The first day, and the time of day at which each day is measured.
        end_date: The last day.
        fund, manager, strategy, substrategy, symbol: Keep only the positions with these values;
            leave one empty for every value, as positions.from_selection gives them for a
            selected group.

    Returns:
        contributions: one row per position in the selection, largest contribution first, with
            a 0-based index and the columns manager, strategy, substrategy and symbol (and fund
            first when the selection spans both), pnl (the PnL on the last day), volatility (the
            standard deviation of its daily PnL), contribution (to the selection's volatility,
            in the same units), share (its contribution over the selection's volatility; 0.01
            is 1%) and max_drawdown (the largest fall of its PnL from a previous high, 0 or
            less). No rows when no position matches, or the range has fewer than two business
            days.
        drawdown: the selection's drawdown on each day, its total PnL minus its highest total
            so far (0 or less), indexed by (timestamp, id) with the id "drawdown" and each day
            at midnight New York time.
    '''
    days = [start_date + timedelta(days=i) for i in range((end_date.date() - start_date.date()).days + 1)
            if (start_date + timedelta(days=i)).weekday() < 5]
    wanted = {name: value for name, value in zip(LEVELS, (fund, manager, strategy, substrategy, symbol))
              if value is not None and value != ''}
    tz = pms._tz_for_name()
    totals = {}
    for day in days:
        pnl = pms.instance().get_pnl(day)
        for name, value in wanted.items():
            pnl = pnl[pnl.index.get_level_values(name) == value]
        stamp = pd.Timestamp(day.date()).tz_localize(tz)
        totals[stamp] = pnl['realized_pnl'] + pnl['unrealized_pnl']
    history = pd.DataFrame(totals).T if totals else pd.DataFrame()
    return Risk(contributions=_contributions(history), drawdown=_drawdown(history))


def _contributions(history):
    funds = {key[0] for key in history.columns}
    shown = LEVELS if len(funds) > 1 else LEVELS[1:]
    columns = ['pnl', 'volatility', 'contribution', 'share', 'max_drawdown']
    if history.empty or len(history) < 2 or history.shape[1] == 0:
        return pd.DataFrame({**{name: pd.Series(dtype=str) for name in shown},
                             **{col: pd.Series(dtype=float) for col in columns}})
    daily = history.diff().iloc[1:]
    total = daily.sum(axis=1)
    sigma = float(total.std(ddof=1))
    contribution = daily.apply(lambda col: col.cov(total)) / sigma if sigma > 0 else daily.iloc[0] * 0.0
    drawdowns = history - history.cummax()
    keys = pd.MultiIndex.from_tuples(history.columns, names=LEVELS)
    frame = pd.DataFrame({
        'pnl': history.iloc[-1].to_numpy(dtype=float),
        'volatility': daily.std(ddof=1).to_numpy(dtype=float),
        'contribution': contribution.to_numpy(dtype=float),
        'share': (contribution / sigma).to_numpy(dtype=float) if sigma > 0 else np.zeros(history.shape[1]),
        'max_drawdown': drawdowns.min().to_numpy(dtype=float),
    }, index=keys)
    frame = frame.droplevel([name for name in LEVELS if name not in shown])
    return frame.sort_values('contribution', ascending=False, kind='stable').reset_index()


def _drawdown(history):
    if history.empty:
        return empty_timeseries()
    total = history.sum(axis=1)
    drawdown = total - total.cummax()
    index = pd.MultiIndex.from_arrays([drawdown.index, ['drawdown'] * len(drawdown)], names=['timestamp', 'id'])
    return pd.Series(drawdown.to_numpy(dtype=float), index=index)


input_fixtures = dict(
    start_date=datetime(2025, 3, 3, 21, tzinfo=timezone.utc),
    end_date=datetime(2025, 3, 14, 21, tzinfo=timezone.utc),
    fund='AlphaFund',
    manager='Smith',
)
