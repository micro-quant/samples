import datetime
import math

import pandas as pd

import examples.abtest.experiment as experiment_


def handle(experiment: pd.DataFrame, until: datetime.datetime = None, confidence: float = 95.0) -> pd.DataFrame:
    '''
    An A/B test's result, for a table: each variant's visitors, orders, conversion rate, revenue
    per visitor and average order, and the second variant against the first, the uplift in
    conversion with its confidence interval, the two-proportion z-test's p-value, the chance it's
    better, and the verdict at the confidence picked. With `until`, the result had the test
    stopped that day, such as one selected on a chart of the test: looking every day and
    stopping at the first significant result finds more winners than there are.

    Args:
        experiment: one row per day and variant with the columns date, variant, visitors and
            orders, and revenue for the revenue, such as abtest.sample_experiment gives, with
            two variants; the second in alphabetical order, such as B, is compared to the first.
        until: the last day to count, such as a chart's Selected Timestamp; every day when left
            empty, as when nothing is selected.
        confidence: the confidence level, in %; 95 when left empty.

    Returns:
        A DataFrame with one row per measure, as text, with the columns measure and one per
        variant: Days, Visitors, Orders, Conversion rate, Revenue per visitor and Average order,
        then, in the second variant's column, the Uplift in conversion (with its interval), the
        p-value, the Chance it's better, and the Verdict. While a variant has no visitors, its
        rates and revenue are "—", and so are the tests, with the verdict "Not enough visitors
        yet".
    '''
    experiment_.check(confidence, 'abtest.results')
    table = experiment_.days(experiment, until)
    # From every day, as a variant that starts later has no rows up to an early `until`
    names = sorted(experiment['variant'].astype(str).unique())
    totals = table.groupby('variant')[['visitors', 'orders', 'revenue']].sum(min_count=1).reindex(names)
    totals[['visitors', 'orders']] = totals[['visitors', 'orders']].fillna(0.0)
    first, second = totals.iloc[0], totals.iloc[1]
    result = experiment_.compare(first['visitors'], first['orders'], second['visitors'], second['orders'], confidence)
    alpha = 1 - confidence / 100
    seen = first['visitors'] > 0 and second['visitors'] > 0
    if not seen:
        verdict = 'Not enough visitors yet'
    elif result['p_value'] >= alpha:
        verdict = f'No difference at {confidence:g}% yet'
    else:
        # By the rates' difference, which holds when the first has no orders and the uplift is nan
        better = names[1] if result['rate_b'] > result['rate_a'] else names[0]
        verdict = f'{better} converts better, at {confidence:g}%'
    columns = {}
    for name, row in totals.iterrows():
        counts = [str(table['date'].nunique()), f"{row['visitors']:,.0f}", f"{row['orders']:,.0f}"]
        if not row['visitors'] > 0:
            columns[name] = counts + ['—'] * 3
            continue
        columns[name] = counts + [
            f"{row['orders'] / row['visitors'] * 100:.2f}%",
            f"€{row['revenue'] / row['visitors']:.2f}" if math.isfinite(row['revenue']) else '',
            f"€{row['revenue'] / row['orders']:.2f}" if math.isfinite(row['revenue']) and row['orders'] else '',
        ]
    if not seen:
        tests = ['—'] * 3 + [verdict]
    else:
        if math.isnan(result['uplift']):
            uplift = f'— ({names[0]} has no orders)'
        else:
            uplift = f"{result['uplift'] * 100:+.1f}% ({result['uplift_from'] * 100:+.1f}% to {result['uplift_to'] * 100:+.1f}%)"
        tests = [uplift,
                 f"{result['p_value']:.4f}" if result['p_value'] >= 0.0001 else '< 0.0001',
                 f"{result['chance'] * 100:.1f}%", verdict]
    return pd.DataFrame({
        'measure': ['Days', 'Visitors', 'Orders', 'Conversion rate', 'Revenue per visitor', 'Average order',
                    f'Uplift in conversion ({confidence:g}% CI)', 'p-value', "Chance it's better", 'Verdict'],
        names[0]: columns[names[0]] + [''] * 4,
        names[1]: columns[names[1]] + tests,
    })


input_fixtures = dict(experiment=experiment_.sample().head(14), until=datetime.datetime(2025, 5, 9))
