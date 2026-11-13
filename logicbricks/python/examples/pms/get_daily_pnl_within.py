import pandas as pd
import examples.pms.client as pms
from datetime import datetime, date, timedelta, time, timezone
try:
    from zoneinfo import ZoneInfo  # Python 3.9+
except ImportError:
    ZoneInfo = None

def handle(
    start_date: datetime,
    end_date: datetime,
    fund: str = None,
    manager: str = None,
    strategy: str = None,
    substrategy: str = None,
) -> pd.Series:
    """
    Returns the realised PnL of the sample portfolio system on each business day (Monday to
    Friday) from start_date to end_date, broken down one level below the selection. The
    system is synthetic and made up, meant for demos (see pms.get_pnl).

    The filters drill down in order: with no fund the PnL is split by fund; with a fund, by
    manager; with a fund and a manager, by strategy; then by substrategy, then by symbol.
    A filter is used only when the ones before it are set.

    The values are running totals, not daily changes: each day's value is the realised PnL
    since 2025-01-01, as of that day at start_date's time of day.

    :param start_date: The first day, and the time of day at which each day is measured.
    :param end_date: The last day.
    :param fund: Keep only this fund; leave it empty for every fund.
    :param manager: Keep only this manager of the fund.
    :param strategy: Keep only this strategy of the manager.
    :param substrategy: Keep only this substrategy of the strategy.
    :return: A Series of realised PnL indexed by (timestamp, id): timestamp is midnight New
        York time of each day, and id is the fund, manager, strategy, substrategy or symbol
        one level below the selection. It is empty when the range holds no business day.
    """
    # Generate all business days in the range
    days = [
        start_date + timedelta(days=i)
        for i in range((end_date.date() - start_date.date()).days + 1)
        if _is_business_day(start_date.date() + timedelta(days=i))
    ]

    daily_totals = []
    tz = _tz_for_name()  # use your default timezone

    for d in days:
        pnl_df = pms.instance().get_pnl(d)
        group_field = "fund"

        # Apply optional filters
        if fund is not None and fund != "":
            pnl_df = pnl_df[pnl_df.index.get_level_values("fund") == fund]
            group_field = "manager"
            if manager is not None and manager != "":
                pnl_df = pnl_df[pnl_df.index.get_level_values("manager") == manager]
                group_field = "strategy"
                if strategy is not None and strategy != "":
                    pnl_df = pnl_df[pnl_df.index.get_level_values("strategy") == strategy]
                    group_field = "substrategy"
                    if substrategy is not None and substrategy != "":
                        pnl_df = pnl_df[pnl_df.index.get_level_values("substrategy") == substrategy]
                        group_field = "symbol"

        # Group by the chosen child field and sum realized PnL
        grouped = pnl_df.groupby(level=group_field)["realized_pnl"].sum()

        sod = datetime.combine(d.date(), time.min, tzinfo=tz)
        for child, pnl in grouped.items():
            daily_totals.append(((sod, child), pnl))

    if not daily_totals:
        # Object levels: the worker can't encode an empty tz-aware DatetimeIndex
        index = pd.MultiIndex.from_arrays(
            [pd.Index([], dtype=object), pd.Index([], dtype=object)], names=["timestamp", "id"])
        return pd.Series([], index=index, dtype=float)

    index = pd.MultiIndex.from_tuples([r[0] for r in daily_totals], names=["timestamp", "id"])
    values = [r[1] for r in daily_totals]

    return pd.Series(values, index=index)

def _is_business_day(d: date) -> bool:
    """Return True if weekday is Mon–Fri."""
    return d.weekday() < 5

def _tz_for_name(tz_name: str = "America/New_York"):
    """Safely get timezone object, fallback if zoneinfo missing."""
    if ZoneInfo is not None:
        try:
            return ZoneInfo(tz_name)
        except Exception:
            pass
    from datetime import timezone
    return timezone(timedelta(hours=-4))  # fallback EST/EDT offset

input_fixtures = dict(
    start_date=datetime(2025, 3, 3, tzinfo=timezone.utc),
    end_date=datetime(2025, 3, 14, tzinfo=timezone.utc),
    fund='AlphaFund',
)
