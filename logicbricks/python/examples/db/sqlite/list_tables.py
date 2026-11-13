import pandas as pd
import examples.db.sqlite.client as sqlite

def handle(schema: str = '', database: str = 'samples', file: bytes = None) -> pd.DataFrame:
    '''Lists the tables and views of a SQLite database.

    Editions: multi-user and single-user, with Python's own sqlite3. In single-user the database
    stays in the browser.

    Args:
        schema: main, temp or an attached database's name; empty for main.
        database: the SQLite database when no file is given: a path in the workspace's data folder,
            such as data/sales.sqlite, where the edition gives bricks the workspace's files
            (single-user), or samples, an in-memory database of the examples package's sample
            files: the tables positions, position_timeseries, ecb_euro_rates_monthly and
            co2_mauna_loa_monthly, and the view co2_yearly.
        file: a SQLite database the user picks in a File input. The brick reads a copy of it.

    Returns:
        One row per table or view, by name, with the columns schema, name and type (table or
        view).
    '''
    return sqlite.list_tables(schema, database, file)


brick_kind = 'link'
input_fixtures = {}
