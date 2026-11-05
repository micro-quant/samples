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
    symbol: str = None,
) -> pd.DataFrame:
    """
    Returns the total PnL of the sample portfolio system on each business day (Monday to
    Friday) from start_date to end_date. The system is synthetic and made up, meant for
    demos (see pms.get_pnl).

    The values are running totals, not daily changes: each day's row is the PnL as of that
    day at start_date's time of day, summed over the positions that pass the filters.

    :param start_date: The first day, and the time of day at which each day is measured.
    :param end_date: The last day.
    :param fund: Keep only this fund; leave it empty for every fund.
    :param manager: Keep only this manager; leave it empty for every manager.
    :param strategy: Keep only this strategy; leave it empty for every strategy.
    :param substrategy: Keep only this substrategy; leave it empty for every substrategy.
    :param symbol: Keep only this symbol; leave it empty for every symbol.
    :return: A DataFrame indexed by date (midnight New York time), with the columns
        realized_pnl and unrealized_pnl; it has no rows when the range holds no business day.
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

        # Apply optional filters
        if fund is not None and fund != "":
            pnl_df = pnl_df[pnl_df.index.get_level_values("fund") == fund]
        if manager is not None and manager != "":
            pnl_df = pnl_df[pnl_df.index.get_level_values("manager") == manager]
        if strategy is not None and strategy != "":
            pnl_df = pnl_df[pnl_df.index.get_level_values("strategy") == strategy]
        if substrategy is not None and substrategy != "":
            pnl_df = pnl_df[pnl_df.index.get_level_values("substrategy") == substrategy]
        if symbol is not None and symbol != "":
            pnl_df = pnl_df[pnl_df.index.get_level_values("symbol") == symbol]

        realized_sum = pnl_df["realized_pnl"].sum()
        unrealized_sum = pnl_df["unrealized_pnl"].sum()

        # Convert to datetime at start-of-day with tz
        sod = datetime.combine(d.date(), time.min, tzinfo=tz)

        daily_totals.append({
            "date": sod,
            "realized_pnl": realized_sum,
            "unrealized_pnl": unrealized_sum
        })

    if not daily_totals:
        # An object index: the worker can't encode an empty tz-aware DatetimeIndex
        return pd.DataFrame(
            {"realized_pnl": pd.Series(dtype=float), "unrealized_pnl": pd.Series(dtype=float)},
            index=pd.Index([], dtype=object, name="date"))
    return pd.DataFrame(daily_totals).set_index("date")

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
)
