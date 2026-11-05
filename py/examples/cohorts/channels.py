import pandas as pd

import examples.cohorts.subscribers as subscribers


def handle(customers: str = 'sample', margin: float = 60.0, discount: float = 10.0) -> pd.DataFrame:
    '''
    Subscribers by the channel that brought them, for a table to select a channel from: their
    retention, their customer lifetime value (CLV), and what each cost to acquire. CLV is the
    gross margin on what a subscriber is expected to pay over five years, each month's price
    times the chance they still pay it, discounted; above three times the cost of acquiring
    them is the usual rule of thumb for a channel that pays. cohorts.retention describes the
    retention.

    Args:
        customers: "sample" for the sample subscribers of a made-up app, or a CSV file of them,
            as cohorts.retention reads. The sample's costs of acquisition are made up; another
            file's channels get none.
        margin: the gross margin on a subscription, in %; 60 when left empty.
        discount: the yearly discount rate for future months, in %; 10 when left empty.

    Returns:
        A DataFrame with one row for all channels then one per channel, by CLV, with the
        columns channel, subscribers, month_1, month_3 and month_12 (the % still subscribed
        that many months after signing up), lifetime (expected months paid, within five
        years), arpu (the average monthly price), clv, cac (the cost of acquiring a
        subscriber) and clv_to_cac.
    '''
    subscribers.check(margin, discount, 'cohorts.channels')
    table = subscribers.subscribers(customers)
    groups = [(subscribers.ALL, table)] + sorted(table.groupby('channel'), key=lambda item: item[0])
    sample = (customers or subscribers.SAMPLE).strip() == subscribers.SAMPLE
    rows = []
    for name, group in groups:
        kept = subscribers.retention(group, 12)
        worth = subscribers.value(group, margin / 100, discount / 100)
        if sample:
            costs = group['channel'].map({channel: cost for channel, (_, _, cost) in subscribers.CHANNELS.items()})
            cac = float(costs.mean())
        else:
            cac = float('nan')
        rows.append((name, float(len(group)), kept[1], kept[3], kept[12], worth['lifetime'], worth['arpu'], worth['clv'],
                     cac, worth['clv'] / cac if cac else float('nan')))
    out = pd.DataFrame(rows, columns=['channel', 'subscribers', 'month_1', 'month_3', 'month_12', 'lifetime', 'arpu',
                                      'clv', 'cac', 'clv_to_cac'])
    out = pd.concat([out.head(1), out.iloc[1:].sort_values('clv', ascending=False, kind='stable')], ignore_index=True)
    return out.round({'month_1': 1, 'month_3': 1, 'month_12': 1, 'lifetime': 1, 'arpu': 2, 'clv': 2, 'cac': 2,
                      'clv_to_cac': 2})


input_fixtures = dict(customers='sample', margin=70.0)
