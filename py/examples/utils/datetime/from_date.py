from datetime import date, datetime, time, timezone as dt_timezone, tzinfo
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


def to_tzinfo(timezone: str) -> tzinfo:
    '''The tzinfo for an IANA time zone name such as UTC or America/New_York; empty means UTC.'''
    if not timezone or timezone.upper() == "UTC":
        return dt_timezone.utc
    try:
        return ZoneInfo(timezone)
    except (ZoneInfoNotFoundError, ValueError):
        raise ValueError("unknown time zone %r: use an IANA name such as UTC or America/New_York" % timezone) from None


def handle(d: date, timezone: str = "UTC") -> datetime:
    """
    Converts a date to a tz-aware datetime at midnight (00:00:00) of that day in a time zone.

    Args:
        d (date): The day.
        timezone (str, optional): An IANA time zone name, such as UTC or America/New_York.
            Defaults to UTC.

    Returns:
        datetime: Midnight at the start of d in that time zone, with its time zone set.
    """
    return datetime.combine(d, time.min, tzinfo=to_tzinfo(timezone))


input_fixtures = dict(d=date(2024, 1, 2), timezone="UTC")
