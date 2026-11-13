import pandas as pd
import examples.apis.wikipedia.client as wikipedia
from datetime import date

def handle(day: date = None, project: str = 'en.wikipedia', count: int = 100) -> pd.DataFrame:
    '''Lists the most read articles of a wiki on a day.

    Editions: multi-user and single-user. In single-user the browser asks Wikimedia, which
    answers any site.

    Args:
        day: the day, in UTC. Default: yesterday, the latest day with the views counted.
        project: the wiki, such as en.wikipedia or de.wikipedia; a language code alone, such as
            fr, means that language's Wikipedia.
        count: the most articles to return, up to 1000.

    Returns:
        One row per article, indexed by its rank, with its title and views. The list includes
        pages such as Main Page and Special:Search. Data from the Wikimedia Analytics API, which
        needs no key; answers are kept for an hour.
    '''
    return wikipedia.top_articles(day or wikipedia.yesterday(), project, count)


brick_kind = 'link'
input_fixtures = dict(day=date(2024, 6, 30), count=25)
