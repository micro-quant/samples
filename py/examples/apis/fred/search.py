import pandas as pd
import examples.apis.fred.client as fred

def handle(text: str, count: int = 20) -> pd.DataFrame:
    '''Finds FRED series by words in their title or notes, the most popular first.

    Editions: multi-user. The single-user app leaves the FRED bricks out: they need a secret,
    and FRED doesn't answer a browser's cross-origin requests.

    The bricks use your own key, in the FRED_API_KEY secret; a free one is at
    fred.stlouisfed.org/docs/api/api_key.html.

    Args:
        text: the words to search for, such as unemployment rate.
        count: the most series to return, up to 1000.

    Returns:
        One row per series, indexed by its id, which series_ts takes, with its title,
        frequency, units, seasonal adjustment, the dates of its first and last observations,
        when it was last updated, and its popularity. Answers are kept for an hour.
    '''
    return fred.search(text, count)


brick_kind = 'link'
brick_secrets = ['FRED_API_KEY']
input_fixtures = dict(text='unemployment rate')
