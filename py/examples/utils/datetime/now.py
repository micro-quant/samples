from datetime import datetime
from examples.utils.datetime.from_date import to_tzinfo


def handle(timezone: str = "UTC") -> datetime:
    """
    Returns the current date and time as a tz-aware datetime in a time zone.

    Args:
        timezone (str, optional): An IANA time zone name, such as UTC or America/New_York.
            Defaults to UTC.

    Returns:
        datetime: The current time in that time zone, with its time zone set.
    """
    return datetime.now(to_tzinfo(timezone))


input_fixtures = dict(timezone="UTC")
