import math

import pandas as pd

import examples.solar.house as house

PANELS = [2, 3, 4, 5, 6, 8, 10]
BATTERIES = [0, 2.5, 5, 7.5, 10, 13.5]


def handle(import_price: float = 0.28, export_price: float = 0.08, cost_per_kwp: float = 1400.0,
           cost_per_kwh: float = 500.0) -> pd.DataFrame:
    '''
    The payback of panels and batteries of each size for a home, for a heatmap: the years each
    pair's saving takes to repay what it costs, to pick the sizes that pay back soonest. Bigger
    panels sell more at the export price; a battery keeps more for the evening, at the import
    price, but costs more. solar.summary describes the home and the simulation.

    Args:
        import_price: what a kWh bought from the grid costs; 0.28 when left empty.
        export_price: what a kWh sold to the grid earns; 0.08 when left empty.
        cost_per_kwp: what a kWp of panels costs to buy and fit; 1,400 when left empty.
        cost_per_kwh: what a kWh of battery costs to buy and fit; 500 when left empty.

    Returns:
        A DataFrame indexed by panels (2 kWp to 10 kWp), with a column per battery, from none to
        13.5 kWh: the payback in years, to one decimal place, empty when it never pays back.
    '''
    house.check_prices(import_price, export_price, 'solar.sizes')
    rows = {}
    for kwp in PANELS:
        row = {}
        for battery in BATTERIES:
            saving = house.money(house.simulate(kwp, battery), import_price, export_price)['saving']
            years = house.payback(saving, house.costs(kwp, battery, cost_per_kwp, cost_per_kwh))
            row['no_battery' if battery == 0 else f'battery_{battery:g}_kwh'] = round(years, 1) if math.isfinite(years) \
                else float('nan')
        rows[f'{kwp} kWp'] = row
    out = pd.DataFrame.from_dict(rows, orient='index')
    out.index.name = 'panels'
    return out


input_fixtures = dict(export_price=0.15)
