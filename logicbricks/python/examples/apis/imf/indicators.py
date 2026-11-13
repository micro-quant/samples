import pandas as pd
import examples.apis.imf.client as imf

def handle(search: str = '') -> pd.DataFrame:
    '''Finds the IMF DataMapper's indicators by their code or name.

    Editions: multi-user. The single-user app leaves the IMF bricks out until its host is checked
    for the cross-origin reads a browser needs.

    Args:
        search: words that the indicator's code or name must all hold, such as gdp growth;
            empty for all of them.

    Returns:
        One row per indicator, indexed by its code, which indicator_ts takes, with its name,
        unit, dataset, source and description. The list is kept for an hour.
    '''
    return imf.indicators(search)


brick_kind = 'link'
input_fixtures = dict(search='gdp')
