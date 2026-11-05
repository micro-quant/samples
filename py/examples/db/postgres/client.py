import os
import ssl
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import examples.db.alchemy as alchemy
from examples.db import sql

# The Postgres database's URL, a declared secret: postgresql://user:password@host:5432/dbname
URL_VARIABLE = 'POSTGRES_URL'
NAME = 'Postgres'
TIMEOUT_SECONDS = 60
# libpq's URL options that pg8000 has no use for, dropped so that a URL copied from a provider, such
# as Neon's with channel_binding=require, works. pg8000 has one timeout for connecting and reading,
# the bricks' own, so connect_timeout is dropped too.
IGNORED_OPTIONS = {'channel_binding', 'connect_timeout', 'gssencmode', 'gsslib', 'gssdelegation', 'krbsrvname',
                   'target_session_attrs', 'load_balance_hosts', 'keepalives', 'keepalives_idle', 'keepalives_interval',
                   'keepalives_count', 'tcp_user_timeout', 'sslcompression', 'sslnegotiation', 'sslsni',
                   'fallback_application_name'}


def _url():
    return os.getenv(URL_VARIABLE, '')


def redact(text):
    url = _url()
    password = urlparse(url).password if url else None
    for secret in (url, password):
        if secret:
            text = text.replace(secret, '***')
    return text


def engine():
    '''The engine for POSTGRES_URL, through pg8000, a driver in pure Python.'''
    url = _url()
    if not url:
        raise ConnectionError(f'Postgres needs the {URL_VARIABLE} secret: set it to your database\'s URL, such as '
                              'postgresql://user:password@host:5432/dbname. A user that may only read is safest.')
    parsed = urlparse(url)
    if parsed.scheme not in ('postgres', 'postgresql', 'postgresql+pg8000'):
        raise ValueError(f'{URL_VARIABLE} should be a postgresql:// URL, not a {parsed.scheme}:// one.')
    # libpq's sslmode isn't pg8000's: require, verify-ca and verify-full ask for TLS
    query = dict(parse_qsl(parsed.query))
    mode = query.pop('sslmode', '')
    # A socket timeout for each read, so an unreachable host fails rather than hangs; well under the
    # 150 s that a dagboard's call is given
    connect_args = {'timeout': TIMEOUT_SECONDS}
    # options, such as -csearch_path=sales, goes to the server as libpq sends it
    options = query.pop('options', '')
    if options:
        connect_args['startup_params'] = {'options': options}
    for option in list(query):
        if option in IGNORED_OPTIONS:
            query.pop(option)
        elif option != 'application_name':
            raise ValueError(f"{URL_VARIABLE} has the option {option}, which the Postgres bricks don't support: remove "
                             f'?{option}=... from the URL. They take sslmode, options and application_name.')
    if mode in ('require', 'verify-ca', 'verify-full'):
        context = ssl.create_default_context()
        if mode == 'require':
            context.check_hostname = False
            context.verify_mode = ssl.CERT_NONE
        elif mode == 'verify-ca':
            context.check_hostname = False
        connect_args['ssl_context'] = context
    return alchemy.engine(urlunparse(parsed._replace(scheme='postgresql+pg8000', query=urlencode(query))), connect_args)


def run(statement, params=None, allow_writes=False):
    sql.check_read_only(statement, allow_writes)
    return alchemy.run(engine(), statement, params, allow_writes, NAME, redact)


def list_tables(schema=''):
    return alchemy.list_tables(engine(), schema, NAME, redact)


def read(schema, table, columns, where, params, limit):
    return alchemy.read(engine(), schema, table, columns, where, params, limit, NAME, redact)


def call_procedure(procedure, params=None):
    return alchemy.call_procedure(engine(), procedure, params, NAME, redact)
