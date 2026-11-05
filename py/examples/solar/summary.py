import math
from typing import TypedDict

import pandas as pd

import examples.solar.house as house


class Summary(TypedDict):
    table: pd.DataFrame
    saving: float
    payback_years: float


def handle(kwp: float = 4.0, battery_kwh: float = 5.0, import_price: float = 0.28, export_price: float = 0.08,
           cost_per_kwp: float = 1400.0, cost_per_kwh: float = 500.0) -> Summary:
    '''
    What solar panels and a battery would do for a home over a year: how much of its power they
    make, how much of theirs it uses, its bill, and how many years the saving takes to repay
    them. The home is a made-up family house near London through 2025, hour by hour: the panels
    face south at 35°, under the sun of each day and hour and a random day's cloud. Their power
    goes to the house first, then charges the battery, then is sold; the house's use beyond them
    comes from the battery, then the grid. The battery keeps 90% over a round trip.

    Args:
        kwp: the panels' peak power, in kWp, 0 to 30; 4 when left empty.
        battery_kwh: the battery's capacity, in kWh, 0 to 50 (0 for none); 5 when left empty.
        import_price: what a kWh bought from the grid costs; 0.28 when left empty.
        export_price: what a kWh sold to the grid earns; 0.08 when left empty.
        cost_per_kwp: what a kWp of panels costs to buy and fit; 1,400 when left empty.
        cost_per_kwh: what a kWh of battery costs to buy and fit; 500 when left empty.

    Returns:
        table: a DataFrame with the columns measure and value, as text: the panels' kWh, the
            house's, the share of the panels' power it uses (self-consumption), the share of
            its use they cover (self-sufficiency), the kWh bought and sold, the bill without
            and with them, the saving a year, the cost, and the payback.
        saving: the saving a year.
        payback_years: the years the saving takes to repay the cost; empty when it never does.
    '''
    house.check(kwp, battery_kwh, 'solar.summary')
    house.check_prices(import_price, export_price, 'solar.summary')
    run = house.simulate(kwp, battery_kwh)
    bills = house.money(run, import_price, export_price)
    cost = house.costs(kwp, battery_kwh, cost_per_kwp, cost_per_kwh)
    years = house.payback(bills['saving'], cost)
    solar, use = float(run['solar'].sum()), float(run['use'].sum())
    used = float(run['to_house'].sum() + run['discharged'].sum())
    rows = [
        ('The panels make', f'{solar:,.0f} kWh'),
        ('The house uses', f'{use:,.0f} kWh'),
        ("Self-consumption: the panels' power the house uses", f'{used / solar * 100:.0f}%' if solar else ''),
        ("Self-sufficiency: the house's use the panels cover", f'{used / use * 100:.0f}%'),
        ('Bought from the grid', f"{run['imported'].sum():,.0f} kWh"),
        ('Sold to the grid', f"{run['exported'].sum():,.0f} kWh"),
        ('The bill without panels', f"€{bills['before']:,.0f}"),
        ('The bill with them', f"€{bills['after']:,.0f}"),
        ('Saving a year', f"€{bills['saving']:,.0f}"),
        ('Cost of the panels and battery', f'€{cost:,.0f}'),
        ('Payback', f'{years:.1f} years' if math.isfinite(years) else 'never'),
    ]
    return Summary(table=pd.DataFrame(rows, columns=['measure', 'value']), saving=round(bills['saving'], 2),
                   payback_years=round(years, 1) if math.isfinite(years) else float('nan'))


input_fixtures = dict(kwp=3.0, battery_kwh=0.0)
