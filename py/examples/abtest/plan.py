import math
from statistics import NormalDist

import pandas as pd

import examples.abtest.experiment as experiment_


def handle(experiment: pd.DataFrame, uplift: float = 10.0, confidence: float = 95.0, power: float = 80.0) -> pd.DataFrame:
    '''
    How long an A/B test must run, for a table: the visitors each variant needs to detect a given
    uplift in conversion at the confidence and power picked, and the days that takes at the
    test's traffic, by the usual formula for two proportions. Power is the chance of detecting
    the uplift if it's real; a test stopped sooner misses real effects more often.

    Args:
        experiment: one row per day and variant with the columns date, variant, visitors and
            orders, such as abtest.sample_experiment gives, with two variants. The first
            variant's conversion rate is the baseline, and its traffic sets the days.
        uplift: the smallest relative uplift worth detecting, in %; 10 when left empty.
        confidence: the confidence level, in %; 95 when left empty.
        power: the power, in %; 80 when left empty.

    Returns:
        A DataFrame with the columns measure and value, as text: the Baseline conversion rate,
        the Uplift to detect, the Visitors needed per variant, the Days needed at the test's
        traffic, the Days the test ran, and the Power it had for that uplift.
    '''
    experiment_.check(confidence, 'abtest.plan')
    if not 0 < uplift <= 500:
        raise ValueError(f'abtest.plan: uplift is {uplift}; give a % above 0 and up to 500, such as 10.')
    if not 50 <= power < 100:
        raise ValueError(f'abtest.plan: power is {power}; give a % from 50 to under 100, such as 80.')
    table = experiment_.days(experiment)
    names = sorted(table['variant'].unique())
    first = table[table['variant'] == names[0]]
    days = table['date'].nunique()
    base = first['orders'].sum() / first['visitors'].sum()
    target = base * (1 + uplift / 100)
    if not 0 < base < 1 or target >= 1:
        raise ValueError(f'abtest.plan: the baseline conversion rate is {base:.2%}; it must leave room for the uplift.')
    normal = NormalDist()
    z_alpha, z_beta = normal.inv_cdf(0.5 + confidence / 200), normal.inv_cdf(power / 100)
    mean = (base + target) / 2
    needed = math.ceil((z_alpha * math.sqrt(2 * mean * (1 - mean))
                        + z_beta * math.sqrt(base * (1 - base) + target * (1 - target))) ** 2 / (target - base) ** 2)
    per_day = table.groupby('variant')['visitors'].sum().min() / days
    ran = table.groupby('variant')['visitors'].sum().min()
    spread = math.sqrt(base * (1 - base) / ran + target * (1 - target) / ran)
    had = normal.cdf((target - base) / spread - z_alpha)
    return pd.DataFrame({
        'measure': ['Baseline conversion rate', 'Uplift to detect', 'Visitors needed per variant',
                    "Days needed at the test's traffic", 'Days the test ran', 'Power the test had for that uplift'],
        'value': [f'{base * 100:.2f}%', f'{uplift:g}%, to {target * 100:.2f}%', f'{needed:,}', str(math.ceil(needed / per_day)),
                  str(days), f'{had * 100:.0f}%'],
    })


input_fixtures = dict(experiment=experiment_.sample().head(14), uplift=20.0)
