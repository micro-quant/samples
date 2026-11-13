import logging
import os
import sqlite3
import tempfile
import threading

import pandas as pd

import examples.files.sources as sources
from examples.db import sql

log = logging.getLogger(__name__)

# The database the bricks open when database is samples: the examples package's sample files, each
# a table named after it, in memory
SAMPLES = 'samples'
SAMPLE_TABLES = {
    'positions': 'positions.csv',
    'position_timeseries': 'position_timeseries.csv',
    'ecb_euro_rates_monthly': 'ecb_euro_rates_monthly.csv',
    'co2_mauna_loa_monthly': 'co2_mauna_loa_monthly.csv',
}
# And a view of them
SAMPLE_VIEWS = {
    'co2_yearly': 'SELECT substr(month, 1, 4) AS year, AVG(average) AS average, COUNT(*) AS months '
                  'FROM co2_mauna_loa_monthly GROUP BY year ORDER BY year',
}

_samples = None
_lock = threading.Lock()


def _sample_database():
    '''The samples database, built once a process: each call gets its own copy of it.'''
    global _samples
    with _lock:
        if _samples is None:
            db = sqlite3.connect(':memory:', check_same_thread=False)
            for table, name in SAMPLE_TABLES.items():
                pd.read_csv(os.path.join(sources.DATA_DIR, name)).to_sql(table, db, index=False)
            for view, select in SAMPLE_VIEWS.items():
                db.execute(f'CREATE VIEW {view} AS {select}')
            db.commit()
            _samples = db
        return _samples


class Connection:
    '''A connection to the database the inputs name, closed, and its temporary copy removed, on exit.'''

    def __init__(self, database=SAMPLES, file=None, allow_writes=False):
        self.temporary = None
        data, _ = sources.file_bytes(file)
        mode = 'rw' if allow_writes else 'ro'
        if data is not None:
            # A picked file: a temporary copy, which writes change, not the file
            handle, self.temporary = tempfile.mkstemp(suffix='.sqlite')
            with os.fdopen(handle, 'wb') as f:
                f.write(data)
            self.db = sqlite3.connect(f'file:{self.temporary}?mode={mode}', uri=True)
        elif (database or '').strip() in ('', SAMPLES):
            self.db = sqlite3.connect(':memory:')
            source = _sample_database()
            with _lock:
                source.backup(self.db)
        else:
            path = sources.local_path(database)
            self.db = sqlite3.connect(f'file:{os.path.abspath(path)}?mode={mode}', uri=True)
        if not allow_writes:
            self.db.execute('PRAGMA query_only = ON')

    def __enter__(self):
        return self.db

    def __exit__(self, *exc):
        self.db.close()
        if self.temporary:
            try:
                os.remove(self.temporary)
            except OSError:
                pass


def _run(db, statement, params=None):
    before = db.total_changes
    try:
        cursor = db.execute(statement, params or {})
    except sqlite3.DatabaseError as err:
        if 'no such table' in str(err):
            raise LookupError(f"SQLite: {err}. The database's tables and views are {_names(db)}.") from err
        if 'not a database' in str(err) or 'file is not a database' in str(err):
            raise ValueError("SQLite can't open the file: it isn't a SQLite database.") from err
        raise RuntimeError(f'SQLite: {err}') from err
    if cursor.description is None:
        # sqlite3 counts only the statements that start with INSERT, UPDATE, DELETE or REPLACE, and
        # gives -1 for others, such as a write that starts with WITH: the connection's count of
        # changes says what those changed
        changed = cursor.rowcount if cursor.rowcount >= 0 else db.total_changes - before
        return pd.DataFrame({'rows_changed': [max(changed, 0)]})
    return sql.frame([d[0] for d in cursor.description], cursor.fetchall())


def _names(db):
    rows = db.execute("SELECT name FROM sqlite_master WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%' "
                      'ORDER BY name').fetchall()
    return ', '.join(r[0] for r in rows) or 'none'


def list_tables(schema='', database=SAMPLES, file=None) -> pd.DataFrame:
    schema = (schema or '').strip() or 'main'
    with Connection(database, file) as db:
        master = 'sqlite_temp_master' if schema == 'temp' else f'{sql.quote(schema)}.sqlite_master'
        df = _run(db, f"SELECT '{schema.replace(chr(39), chr(39) * 2)}' AS schema, name, type FROM {master} "
                      "WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%' ORDER BY name")
    return sql.table_kinds(df)


def read(schema, table, columns, where, params, limit, database=SAMPLES, file=None) -> pd.DataFrame:
    statement, values = sql.bind(sql.select(schema, table, columns, where, limit), params, 'named')
    with Connection(database, file) as db:
        return _run(db, statement, values)


def query(statement, params=None, allow_writes=False, database=SAMPLES, file=None) -> pd.DataFrame:
    sql.check_read_only(statement, allow_writes)
    with Connection(database, file, allow_writes) as db:
        if allow_writes and sql.statements(statement) > 1:
            if params:
                raise ValueError('params work with one statement: send the statements one at a time.')
            try:
                db.executescript(statement)
            except sqlite3.DatabaseError as err:
                raise RuntimeError(f'SQLite: {err}') from err
            db.commit()
            return pd.DataFrame({'rows_changed': [db.total_changes]})
        statement, values = sql.bind(statement, params, 'named')
        df = _run(db, statement, values)
        if allow_writes:
            db.commit()
        return df
