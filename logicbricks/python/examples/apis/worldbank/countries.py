import pandas as pd
import examples.apis.worldbank.client as worldbank

def handle(include_aggregates: bool = False) -> pd.DataFrame:
    '''Lists the countries the World Bank has indicators for.

    Editions: multi-user and single-user. In single-user the browser reads the World Bank's API,
    which answers any site.

    Args:
        include_aggregates: whether to list the regions and groups too, such as EUU (the
            European Union) and WLD (the world).

    Returns:
        One row per country, indexed by its 3-letter code, which indicator_ts takes, with its
        2-letter code, name, region, income level, capital and the capital's latitude and
        longitude. The list is kept for an hour.
    '''
    return worldbank.countries(include_aggregates)


brick_kind = 'link'
input_fixtures = {}
