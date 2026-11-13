import pandas as pd

import examples.solar.house as house


def handle(kwp: float = 4.0, battery_kwh: float = 5.0) -> pd.Series:
    '''
    A year of a home's electricity with solar panels and a battery, day by day, for a line chart:
    what the panels made, what the house used, and what it bought from the grid and sold to it.
    The sample house's made-up year, 2025, simulated hour by hour (solar.summary describes it).

    Args:
        kwp: the panels' peak power, in kWp, 0 to 30; 4 when left empty.
        battery_kwh: the battery's capacity, in kWh, 0 to 50 (0 for none); 5 when left empty.

    Returns:
        A timeseries indexed by (timestamp, id), each day at midnight UTC, with the ids Solar,
        Used, Imported and Exported, in kWh.
    '''
    house.check(kwp, battery_kwh, 'solar.daily')
    run = house.simulate(kwp, battery_kwh)
    hours = pd.DatetimeIndex(run['hours'])
    frame = pd.DataFrame({'Solar': run['solar'], 'Used': run['use'], 'Imported': run['imported'],
                          'Exported': run['exported']}, index=hours).resample('D').sum().round(2)
    frame.index.name = 'timestamp'
    return frame.rename_axis(columns='id').stack().astype(float)


input_fixtures = dict(kwp=3.0, battery_kwh=0.0)
