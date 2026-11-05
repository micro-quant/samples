import pandas as pd
import examples.db.sqlite.client as sqlite
from typing import Dict

def handle(sql: str, params: Dict[str, str] = None, allow_writes: bool = False, database: str = 'samples',
           file: bytes = None) -> pd.DataFrame:
    '''Runs a SQL query on a SQLite database and returns its rows.

    Editions: multi-user and single-user, with Python's own sqlite3. In single-user the database
    stays in the browser.

    Args:
        sql: one SELECT or WITH query, in SQLite's SQL, with :name placeholders for values,
            such as SELECT * FROM orders WHERE region = :region.
        params: the placeholders' values, by name, as text.
        allow_writes: whether the query may change the database, and hold several statements.
            Off, any other statement is refused, and the database is opened read-only.
            Writes change a picked file's copy, or the run's copy of a workspace file, which the
            workspace doesn't keep; the samples database is a copy for each run.
        database: the SQLite database when no file is given: a path in the workspace's data folder,
            such as data/sales.sqlite, where the edition gives bricks the workspace's files
            (single-user), or samples, an in-memory database of the examples package's sample
            files: the tables positions, position_timeseries, ecb_euro_rates_monthly and
            co2_mauna_loa_monthly, and the view co2_yearly.
        file: a SQLite database the user picks in a File input. The brick reads a copy of it.

    Returns:
        The query's rows, with its column names and a row index from 0. A statement that returns
        no rows gives one row with rows_changed, the number of rows it changed.
    '''
    return sqlite.query(sql, params, allow_writes, database, file)


brick_kind = 'link'
input_fixtures = dict(sql='SELECT substr(date, 1, 4) AS year, AVG(USD) AS usd_per_euro FROM ecb_euro_rates_monthly '
                          'GROUP BY year ORDER BY year')
