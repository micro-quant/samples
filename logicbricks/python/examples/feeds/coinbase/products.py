import pandas as pd
import examples.feeds.coinbase.client as cbclient

def handle(quote_currency: str = 'USD') -> pd.DataFrame:
    '''Returns the crypto currency products that Coinbase trades

    quote_currency: the currency prices are quoted in, such as USD, EUR or BTC; every product
        when empty.

    Returns one row per product that trades now, indexed by its id (such as BTC-USD, the id the
    other coinbase bricks take), with its base_currency (BTC), quote_currency (USD) and
    display_name (BTC/USD). Data from the Coinbase Exchange's public API, which needs no key.
    The list is kept for the rest of the hour.
    '''
    return cbclient.instance().get_products(quote_currency)


input_fixtures = {}

brick_kind = 'link'
