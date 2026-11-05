import pandas
import datetime
from examples.feeds.mock.pseudorandom import prhloc
from examples.utils.array.schedule import handle as schedule


def handle(id:str, start_date:datetime.date, end_date:datetime.date, frequency:str='D') -> pandas.Series:
    '''
    Returns a timeseries with high/low/open/close ids with pseudo random numbers, simulating a random walk with drift

    id: the name of the simulated instrument; the output ids are '<id>.high', '<id>.low',
        '<id>.open' and '<id>.close', or just 'high', 'low', 'open' and 'close' when id is empty.
    start_date, end_date: the first and last timestamp, both included.
    frequency: the step between timestamps, as a pandas unit such as 'D' (day) or 'h' (hour).

    Returns a timeseries indexed by (timestamp, id) with prices in arbitrary units. The numbers
    depend only on the id and the timestamp, so the same inputs give the same output in every
    run and every process.
    '''
    timestamps = schedule(start_timestamp=start_date, end_timestamp=end_date, frequency_unit=frequency)
    ids = ["high", "low", "open", "close"]
    if id:
        ids = [id + "." + suffix for suffix in ids]
    values = prhloc(timestamps, id)
    flattened_values = [values[i][j] for i in range(len(timestamps)) for j in range(4)]
    index = pandas.MultiIndex.from_product((timestamps, ids), names=("timestamp", "id"))
    series = pandas.Series(flattened_values, index=index)
    return series


input_fixtures = {
    "id": "",
    "start_date": datetime.date(2016,1,1),
    "end_date": datetime.date(2016,2,1)
}


if __name__ == "__main__":
    print(handle(**input_fixtures))
