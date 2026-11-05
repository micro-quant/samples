import logging
import os
import re
import tempfile

import duckdb
import pandas as pd

import examples.files.sources as sources
from examples.db import sql
from examples.db.sqlite.client import SAMPLE_TABLES, SAMPLES, SAMPLE_VIEWS

log = logging.getLogger(__name__)

# The statements that DuckDB answers with a Count column, which the bricks give as rows_changed
WRITE_COUNTS = ('INSERT', 'UPDATE', 'DELETE', 'MERGE')


class Connection:
    '''A DuckDB connection to the database the inputs name, closed, and its temporary copy removed,
    on exit.'''

    def __init__(self, database=SAMPLES, file=None, allow_writes=False):
        self.temporary = None
        data, _ = sources.file_bytes(file)
        if data is not None:
            # A picked file: a temporary copy, which writes change, not the file
            handle, self.temporary = tempfile.mkstemp(suffix='.duckdb')
            with os.fdopen(handle, 'wb') as f:
                f.write(data)
            self.db = _connect(self.temporary, read_only=not allow_writes)
        elif (database or '').strip() in ('', SAMPLES):
            self.db = duckdb.connect(':memory:')
            for table, name in SAMPLE_TABLES.items():
                path = os.path.join(sources.DATA_DIR, name).replace("'", "''")
                # Tables, not views of the files, so that a query with allow_writes can change them
                self.db.execute(f"CREATE TABLE {table} AS SELECT * FROM read_csv('{path}')")
            for view, select in SAMPLE_VIEWS.items():
                self.db.execute(f'CREATE VIEW {view} AS {select}')
        else:
            self.db = _connect(os.path.abspath(sources.local_path(database)), read_only=not allow_writes)

    def __enter__(self):
        return self.db

    def __exit__(self, *exc):
        self.db.close()
        if self.temporary:
            for path in (self.temporary, self.temporary + '.wal'):
                try:
                    os.remove(path)
                except OSError:
                    pass


def _connect(path, read_only):
    try:
        return duckdb.connect(path, read_only=read_only)
    except duckdb.Error as err:
        raise ValueError(f"DuckDB can't open the database: {err}") from err


def _run(db, statement, params=None):
    try:
        result = db.execute(statement, params or None)
        if result.description is None:
            return pd.DataFrame({'rows_changed': [0]})
        names = [d[0] for d in result.description]
        rows = result.fetchall()
        if _is_count(statement, names):
            return pd.DataFrame({'rows_changed': [sum(int(r[0] or 0) for r in rows)]})
        return sql.frame(names, rows)
    except duckdb.CatalogException as err:
        raise LookupError(f"DuckDB: {err}. The database's tables and views are {_names(db)}.") from err
    except duckdb.Error as err:
        raise RuntimeError(f'DuckDB: {err}') from err


def _is_count(statement, names):
    '''Whether a result is DuckDB's answer to a write: the one Count column that INSERT, UPDATE,
    DELETE and MERGE give, also when a WITH comes first.'''
    if names != ['Count']:
        return False
    code = ' '.join(text for kind, text in sql.tokens(statement) if kind == 'code')
    words = {w.upper() for w in re.findall(r'[A-Za-z_][A-Za-z0-9_$]*', code)}
    return bool(words & set(WRITE_COUNTS))


def _split(statement):
    '''The statements of statement, split at its semicolons outside strings, names and comments.'''
    parts, current = [], []
    for kind, text in sql.tokens(statement):
        pieces = text.split(';') if kind == 'code' else [text]
        current.append((kind, pieces[0]))
        for piece in pieces[1:]:
            parts.append(current)
            current = [(kind, piece)]
    parts.append(current)
    return [''.join(text for _, text in part) for part in parts
            if any(kind not in ('code', 'comment') or text.strip() for kind, text in part if kind != 'comment')]


def _names(db):
    rows = db.execute("SELECT table_name FROM information_schema.tables WHERE table_schema NOT IN "
                      "('information_schema', 'pg_catalog') ORDER BY 1").fetchall()
    return ', '.join(r[0] for r in rows) or 'none'


def list_tables(schema='', database=SAMPLES, file=None) -> pd.DataFrame:
    with Connection(database, file) as db:
        df = _run(db, "SELECT table_schema AS schema, table_name AS name, table_type AS type FROM information_schema.tables "
                      "WHERE table_schema NOT IN ('information_schema', 'pg_catalog') AND ($schema = '' OR table_schema = $schema) "
                      'ORDER BY 1, 2', {'schema': (schema or '').strip()})
    return sql.table_kinds(df)


def read(schema, table, columns, where, params, limit, database=SAMPLES, file=None) -> pd.DataFrame:
    statement, values = sql.bind(sql.select(schema, table, columns, where, limit), params, 'dollar')
    with Connection(database, file) as db:
        return _run(db, statement, values)


def query(statement, params=None, allow_writes=False, database=SAMPLES, file=None) -> pd.DataFrame:
    sql.check_read_only(statement, allow_writes)
    with Connection(database, file, allow_writes) as db:
        statement, values = sql.bind(statement, params, 'dollar')
        if allow_writes and sql.statements(statement) > 1:
            if values:
                raise ValueError('params work with one statement: send the statements one at a time.')
            # One at a time, so that each write's count adds up, as SQLite's total_changes does
            changed = 0
            for one in _split(statement):
                df = _run(db, one)
                if list(df.columns) == ['rows_changed']:
                    changed += int(df['rows_changed'].iloc[0])
            return pd.DataFrame({'rows_changed': [changed]})
        return _run(db, statement, values)
