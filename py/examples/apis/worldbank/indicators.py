import pandas as pd
import examples.apis.worldbank.client as worldbank

def handle(search: str = '') -> pd.DataFrame:
    '''Finds World Development Indicators by their code or name.

    Editions: multi-user and single-user. In single-user the browser reads the World Bank's API,
    which answers any site.

    Args:
        search: words that the indicator's code or name must all hold, such as gdp per capita;
            empty for all of them, about 1,500.

    Returns:
        One row per indicator, indexed by its code, which indicator_ts takes, with its name, unit,
        topics and the start of its source note. The list is kept for an hour.
    '''
    return worldbank.indicators(search)


brick_kind = 'link'
input_fixtures = dict(search='gdp per capita')
