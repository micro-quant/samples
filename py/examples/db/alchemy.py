import hashlib
import logging
import threading

import pandas as pd
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.exc import InterfaceError, OperationalError, SQLAlchemyError

from examples.db import sql

log = logging.getLogger(__name__)

# What the database bricks over a driver share, through SQLAlchemy: a pool of connections for each
# database, each transaction read-only unless allow_writes, and the answers as DataFrames. The
# Postgres bricks use it, and so would MySQL's, SQL Server's or Oracle's.

_engines = {}
_lock = threading.Lock()


def engine(url, connect_args=None):
    '''The engine of url, made once a process. Its key is a hash of url, so the password in it
    isn't kept as a key.'''
    key = hashlib.sha256(str(url).encode()).hexdigest()
    with _lock:
        if key not in _engines:
            _engines[key] = create_engine(url, connect_args=connect_args or {}, pool_pre_ping=True, pool_size=2,
                                          max_overflow=3, pool_recycle=1800)
        return _engines[key]


def _fail(err, what, redact):
    '''The error for a failure of the database, with its own message, and secrets redacted.'''
    message = redact(str(getattr(err, 'orig', None) or err).strip().splitlines()[0][:300])
    if isinstance(err, (InterfaceError, OperationalError)) and 'connect' in message.lower():
        return ConnectionError(f'{what} could not be reached: {message}')
    return RuntimeError(f'{what}: {message}')


def _read_only(conn):
    if conn.dialect.name == 'postgresql':
        conn.exec_driver_sql('SET TRANSACTION READ ONLY')


def escaped(statement, placeholders=True):
    '''statement as SQLAlchemy's text() should get it: each colon that isn't a :name placeholder's
    written \\:, which text() sends as a plain colon. text() reads :word anywhere as a placeholder,
    inside strings too, as in '{"a":1}', and leaves :name unbound when a cast follows it, as in
    :name::integer. placeholders: whether statement has any; without, every colon is plain.'''
    if not placeholders:
        return statement.replace(':', '\\:')
    return ''.join(':' + part if kind == 'param' else part.replace(':', '\\:') for kind, part in sql.tokens(statement))


def run(eng, statement, params=None, allow_writes=False, name='The database', redact=lambda s: s) -> pd.DataFrame:
    '''The rows of statement, with :name placeholders for params, as a DataFrame. A statement
    that returns no rows gives rows_changed. The transaction is read-only, and rolled back, unless
    allow_writes.'''
    statement, values = sql.bind(statement, params, 'named')
    try:
        with eng.connect() as conn:
            if not allow_writes:
                _read_only(conn)
            result = conn.execute(text(escaped(statement, bool(values))), values)
            if result.returns_rows:
                df = sql.frame(list(result.keys()), result.fetchall())
            else:
                df = pd.DataFrame({'rows_changed': [max(result.rowcount or 0, 0)]})
            if allow_writes:
                conn.commit()
            else:
                conn.rollback()
            return df
    except SQLAlchemyError as err:
        raise _fail(err, name, redact) from err


def list_tables(eng, schema='', name='The database', redact=lambda s: s) -> pd.DataFrame:
    '''The tables and views of schema, or of the default schema, with the columns schema, name and
    type.'''
    try:
        found = inspect(eng)
        schema = (schema or '').strip() or found.default_schema_name
        rows = [(schema, t, 'table') for t in found.get_table_names(schema=schema)]
        rows += [(schema, t, 'table') for t in _names(found, 'get_foreign_table_names', schema)]
        rows += [(schema, v, 'view') for v in found.get_view_names(schema=schema)]
        rows += [(schema, v, 'view') for v in _names(found, 'get_materialized_view_names', schema)]
    except SQLAlchemyError as err:
        raise _fail(err, name, redact) from err
    return sql.frame(['schema', 'name', 'type'], sorted(set(rows), key=lambda r: (r[1], r[2])))


def _names(found, method, schema):
    '''The names that one of the inspector's methods gives, such as Postgres' materialized views and
    foreign tables, or none where the dialect hasn't the method.'''
    try:
        return getattr(found, method)(schema=schema)
    except (AttributeError, NotImplementedError):
        return []


def _folds(eng):
    '''Whether the database folds unquoted names to lower case, so that a name with capitals, such
    as Orders, must be quoted to be found: Postgres does.'''
    return eng.dialect.name == 'postgresql'


def read(eng, schema, table, columns, where, params, limit, name='The database', redact=lambda s: s) -> pd.DataFrame:
    try:
        statement = sql.select(schema, table, columns, where, limit, keep_case=_folds(eng))
        return run(eng, statement, params, name=name, redact=redact)
    except RuntimeError as err:
        if 'does not exist' in str(err) or 'no such table' in str(err):
            raise LookupError(f'{err}. list_tables lists the tables and views.') from err
        raise


def call_procedure(eng, procedure, params=None, name='The database', redact=lambda s: s) -> pd.DataFrame:
    '''CALL procedure with params, in their order, as its arguments, committed: a procedure may
    write, and it is named explicitly.'''
    args = ', '.join(f':{key}' for key in (params or {}))
    return run(eng, f'CALL {sql.procedure(procedure, keep_case=_folds(eng))}({args})', params, allow_writes=True, name=name, redact=redact)
