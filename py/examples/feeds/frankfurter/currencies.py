import pandas as pd
import examples.feeds.frankfurter.client as fxclient

def handle() -> pd.DataFrame:
    '''Returns the currencies that fx_ts has rates for

    Returns one row per currency, indexed by its code (such as USD, the code fx_ts takes in a
    pair), with its name (US Dollar). These are the currencies the European Central Bank sets
    reference rates for, from the Frankfurter API, which needs no key. The list is kept for the
    rest of the hour.
    '''
    return fxclient.instance().get_currencies()


input_fixtures = {}

brick_kind = 'link'
