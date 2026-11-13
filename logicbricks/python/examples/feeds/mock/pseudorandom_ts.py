import pandas
import datetime
from examples.feeds.mock.pseudorandom import prts
from examples.utils.array.schedule import handle as schedule


def handle(ids:[str], start_date:datetime.date, end_date:datetime.date, frequency:str='D') -> pandas.Series:
    '''
    Returns a series with pseudo random numbers, simulating a random walk with drift

    ids: the ids to simulate, one random walk each.
    start_date, end_date: the first and last timestamp, both included.
    frequency: the step between timestamps, as a pandas unit such as 'D' (day) or 'h' (hour).

    Returns a timeseries indexed by (timestamp, id) with prices in arbitrary units. The numbers
    depend only on the id and the timestamp, so the same inputs give the same output in every
    run and every process.
    '''
    timestamps = schedule(start_timestamp=start_date, end_timestamp=end_date, frequency_unit=frequency)
    values = {}
    for id in ids:
        values[id] = prts(timestamps, id)
    flattened_values = [values[id][i] for i in range(len(timestamps)) for id in ids]
    index = pandas.MultiIndex.from_product((timestamps, ids), names=("timestamp", "id"))
    series = pandas.Series(flattened_values, index=index)
    return series


input_fixtures = {
    "ids": ["a", "b", "c"],
    "start_date": datetime.date(2016,1,1),
    "end_date": datetime.date(2016,2,1)
}


if __name__ == "__main__":
    print(handle(**input_fixtures))
