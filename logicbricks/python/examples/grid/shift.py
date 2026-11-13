from typing import TypedDict

import pandas as pd

import examples.grid.half_hours as half_hours


class Shift(TypedDict):
    days: pd.DataFrame
    summary: pd.DataFrame


def handle(intensity: pd.Series, hours: float = 3.0, power_kw: float = 7.0, usual_start: float = 18.0) -> Shift:
    '''
    A load that can wait, such as an electric car charging, run each day at its usual time or
    shifted to the hours that are cleanest: the start a day-ahead forecast of the grid's carbon
    intensity picks, as a smart charger would, and the start that turned out cleanest. Each
    run's CO2 is counted on the actual intensity, so the forecast's errors cost what they cost.

    Args:
        intensity: the half hours' carbon intensity indexed by (timestamp, id), with the ids
            Forecast and Actual, such as apis.carbon_intensity.intensity_ts gives. The actual,
            or the forecast where there's none; only the days with all 48 half hours.
        hours: how long the load runs, in half hours from 0.5 to 12; 3 when left empty.
        power_kw: the load's power in kW; 7, a home charger's, when left empty.
        usual_start: the hour it usually starts, in UTC, such as 18 or 17.5; 18 when left empty.
            Every run starts and ends within its day.

    Returns:
        days: a DataFrame with one row per day and a 0-based index, with the columns day (such
            as Mon 6 Jan), usual_kg, planned (the start the forecast picks, such as 02:30),
            planned_kg, saved_kg (usual_kg less planned_kg), best (the start that was cleanest)
            and best_kg, in kg of CO2.
        summary: a table of measures and their values: the days, the CO2 at the usual time, as
            planned and at best, the share the plan saves and the share hindsight would have,
            the days the plan picked the best start, and the forecast's mean absolute error.
    '''
    name = 'grid.shift'
    df = half_hours.table(intensity, name)
    runs = half_hours.plan(df, hours, power_kw, usual_start, name)
    days = pd.DataFrame({
        'day': [f'{day:%a} {day.day} {day:%b}' for day in runs['day']],
        'usual_kg': runs['usual_kg'].round(2),
        'planned': runs['planned'].map(half_hours.clock),
        'planned_kg': runs['planned_kg'].round(2),
        'saved_kg': (runs['usual_kg'] - runs['planned_kg']).round(2),
        'best': runs['best'].map(half_hours.clock),
        'best_kg': runs['best_kg'].round(2),
    })
    usual, planned, best = runs['usual_kg'].sum(), runs['planned_kg'].sum(), runs['best_kg'].sum()
    start = half_hours.clock(round(float(usual_start) * 2))
    rows = [
        ('Days', float(len(runs))),
        (f'kg of CO2 run at {start} every day', round(usual, 1)),
        ('kg of CO2 run when the forecast is lowest', round(planned, 1)),
        ('kg of CO2 run when it was lowest, in hindsight', round(best, 1)),
        ('% the forecast saves', round(100 * (1 - planned / usual), 1) if usual else 0.0),
        ('% hindsight would save', round(100 * (1 - best / usual), 1) if usual else 0.0),
        ('Days the forecast picked the cleanest start', float((runs['planned'] == runs['best']).sum())),
        ("Forecast's mean absolute error, g/kWh", round(half_hours.mean_absolute_error(df), 1)),
    ]
    return Shift(days=days, summary=pd.DataFrame(rows, columns=['measure', 'value']))


input_fixtures = dict(intensity=half_hours.sample(), hours=3.0, power_kw=7.0, usual_start=18.0)
