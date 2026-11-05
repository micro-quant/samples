import math

import pandas as pd

import examples.cohorts.subscribers as subscribers


def handle(customers: str = 'sample', channel: str = '', margin: float = 60.0, discount: float = 10.0) -> pd.DataFrame:
    '''
    One channel's subscribers in detail, for a table, such as the channel selected in
    cohorts.channels' table: their retention, how long they stay, their customer lifetime value
    (CLV), and how many months of margin pay back what each cost to acquire. cohorts.channels
    describes the CLV.

    Args:
        customers: "sample" for the sample subscribers of a made-up app, or a CSV file of them,
            as cohorts.retention reads.
        channel: the channel, such as Search; every channel when left empty or All channels.
        margin: the gross margin on a subscription, in %; 60 when left empty.
        discount: the yearly discount rate for future months, in %; 10 when left empty.

    Returns:
        A DataFrame with the columns measure and value, as text: the channel, its subscribers,
        the share still subscribed after 1, 3, 6 and 12 months, the monthly churn after the
        first year, the expected months paid, the average monthly price, the CLV, the cost of
        acquiring a subscriber, CLV to cost, and the months to pay that cost back.
    '''
    subscribers.check(margin, discount, 'cohorts.channel_value')
    table = subscribers.subscribers(customers)
    group = subscribers.pick(table, channel)
    name = (channel or '').strip() or subscribers.ALL
    worth = subscribers.value(group, margin / 100, discount / 100)
    chances = worth['survival']
    sample = (customers or subscribers.SAMPLE).strip() == subscribers.SAMPLE
    costs = {channel: cost for channel, (_, _, cost) in subscribers.CHANNELS.items()}
    cac = float(group['channel'].map(costs).mean()) if sample else math.nan
    earned, payback = 0.0, None
    for month, chance in enumerate(chances):
        earned += margin / 100 * worth['arpu'] * chance
        if payback is None and earned >= cac:
            payback = month + 1
    churn = 1 - (chances[24] / chances[12]) ** (1 / 12)
    rows = [
        ('Channel', name),
        ('Subscribers', f'{len(group):,}'),
        *[(f'Still subscribed after {k} month{"s" if k > 1 else ""}', f'{chances[k] * 100:.1f}%') for k in (1, 3, 6, 12)],
        ('Monthly churn in the second year', f'{churn * 100:.1f}%'),
        ('Expected months paid, within five years', f"{worth['lifetime']:.1f}"),
        ('Average monthly price', f"€{worth['arpu']:.2f}"),
        (f'CLV at {margin:g}% margin, discounted at {discount:g}% a year', f"€{worth['clv']:.2f}"),
        ('Cost of acquiring a subscriber', f'€{cac:.2f}' if math.isfinite(cac) else 'not known'),
        ('CLV to cost', f"{worth['clv'] / cac:.1f}" if math.isfinite(cac) and cac else ''),
        ('Months to pay the cost back', str(payback) if payback else ('over five years' if math.isfinite(cac) else '')),
    ]
    return pd.DataFrame(rows, columns=['measure', 'value'])


input_fixtures = dict(customers='sample', channel='Referral')
