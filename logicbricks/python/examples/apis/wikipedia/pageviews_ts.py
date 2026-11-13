import pandas as pd
import examples.apis.wikipedia.client as wikipedia
from datetime import date
from typing import List

def handle(articles: List[str], start_date: date, end_date: date, project: str = 'en.wikipedia',
           granularity: str = 'daily', agent: str = 'user') -> pd.Series:
    '''Returns a timeseries of the views of Wikipedia articles, from July 2015.

    Editions: multi-user and single-user. In single-user the browser asks Wikimedia, which
    answers any site.

    Args:
        articles: the articles' titles, as in their addresses, with spaces or underscores, such
            as Python (programming language).
        start_date, end_date: the first and last day, in UTC, both included.
        project: the wiki, such as en.wikipedia, de.wikipedia or en.wiktionary; a language
            code alone, such as fr, means that language's Wikipedia.
        granularity: daily, or monthly for each whole month's views.
        agent: user for people's views, spider for search engines', automated for other bots',
            or all-agents.

    Returns:
        The views indexed by (timestamp, id), with the title as given as the id and each day,
        or each month's first day, at 00:00 UTC as the timestamp. A title gets NaN where it has
        no views. Data from the Wikimedia Analytics API, which needs no key; answers are kept for
        an hour. Raises an error when none of the titles has views in the range.
    '''
    return wikipedia.pageviews_ts(articles, start_date, end_date, project, granularity, agent)


brick_kind = 'link'
input_fixtures = dict(articles=['Python (programming language)', 'JavaScript'], start_date=date(2024, 1, 1),
                      end_date=date(2024, 3, 31))
