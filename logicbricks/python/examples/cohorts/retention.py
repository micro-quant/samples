import pandas as pd

import examples.cohorts.subscribers as subscribers


def handle(customers: str = 'sample', channel: str = '', months: int = 12) -> pd.DataFrame:
    '''
    Retention by signup cohort, for a heatmap: the share of each month's signups still
    subscribed 0, 1, 2, ... months later, such as for the channel selected in
    cohorts.channels' table. Read across a row to follow a cohort, and down a column to compare
    cohorts at the same age; the cells below the diagonal are months to come.

    Args:
        customers: "sample" for the sample subscribers of a made-up app, or the name or http(s)
            URL of a CSV file, as utils.df.read_csv reads, with one row per subscriber and the
            columns signup (a date in the month they signed up), channel, months (months paid,
            the first included) and active (1 when still subscribed), and optionally plan and
            price (a month).
        channel: the channel, such as Search; every channel when left empty or All channels.
        months: how many months after signup to show, 1 to 36; 12 when left empty.

    Returns:
        A DataFrame indexed by cohort, the signup month with its signups, such as 2024-01 (778),
        with the columns month_0 to month_<months>, each the % still subscribed that many months
        after signing up, to one decimal place, empty where it's still to come.
    '''
    if not 1 <= months <= 36:
        raise ValueError(f'cohorts.retention: months is {months}; give 1 to 36.')
    table = subscribers.pick(subscribers.subscribers(customers), channel)
    rows = {}
    for signup, cohort in table.groupby('signup', sort=True):
        rows[f"{signup.strftime('%Y-%m')} ({len(cohort):,})"] = subscribers.retention(cohort, months)
    out = pd.DataFrame.from_dict(rows, orient='index', columns=[f'month_{k}' for k in range(months + 1)])
    out.index.name = 'cohort'
    return out.round(1)


input_fixtures = dict(customers='sample', channel='Referral', months=6)
