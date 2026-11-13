import re
from typing import List

import pandas as pd

from examples.utils.frames import encodable

# What the database bricks share: the read-only check, named parameters, quoting, and the SELECT
# that read_table and read_view send.

DEFAULT_LIMIT = 10000  # rows that read_table and read_view return unless limit says otherwise
READS = ('SELECT', 'WITH')
# The words that make one SELECT or WITH statement write: Postgres runs INSERT, UPDATE, DELETE and
# MERGE inside WITH, SELECT ... INTO creates a table, and SELECT ... FOR UPDATE locks rows. A query
# that holds one outside its strings and quoted names needs allow_writes, even when the word is a
# column's name: quote the name then, such as "update". Other statements, such as DROP, are refused
# by their first word.
WRITES = {'INSERT', 'UPDATE', 'DELETE', 'MERGE', 'UPSERT', 'INTO'}
SIMPLE_NAME = re.compile(r'^[A-Za-z_][A-Za-z0-9_$]*$')
PARAM_NAME = re.compile(r'[A-Za-z_][A-Za-z0-9_]*')


def tokens(sql, backslash=False):
    '''The parts of sql, each a (kind, text) pair: 'string' for a quoted string, 'name' for a
    quoted name, 'comment', 'param' for a :name placeholder, and 'code' for the rest. backslash:
    whether a backslash escapes a quote in a string, as in BigQuery and Snowflake.'''
    out = []
    i, n = 0, len(sql)
    start = 0

    def flush(end):
        if end > start:
            out.append(('code', sql[start:end]))

    while i < n:
        c = sql[i]
        if c in ("'", '"', '`'):
            flush(i)
            j = _closing_quote(sql, i, backslash)
            out.append(('string' if c == "'" else 'name', sql[i:j + 1]))
            i = start = j + 1
        elif sql.startswith('--', i):
            flush(i)
            j = sql.find('\n', i)
            j = n if j < 0 else j
            out.append(('comment', sql[i:j]))
            i = start = j
        elif sql.startswith('/*', i):
            flush(i)
            j = sql.find('*/', i + 2)
            if j < 0:
                raise ValueError("The query has a /* comment that isn't closed.")
            out.append(('comment', sql[i:j + 2]))
            i = start = j + 2
        elif sql.startswith('$$', i):
            flush(i)
            j = sql.find('$$', i + 2)
            if j < 0:
                raise ValueError("The query has a $$ string that isn't closed.")
            out.append(('string', sql[i:j + 2]))
            i = start = j + 2
        elif c == ':' and i + 1 < n and sql[i + 1] == ':':  # a cast, ::type
            i += 2
        elif c == ':' and (i == 0 or sql[i - 1] != ':'):
            match = PARAM_NAME.match(sql, i + 1)
            if match:
                flush(i)
                out.append(('param', match.group(0)))
                i = start = match.end()
            else:
                i += 1
        else:
            i += 1
    flush(n)
    return out


def _closing_quote(sql, i, backslash):
    '''Where the quote that opens at sql[i] closes: a doubled quote inside doesn't close it, nor,
    when backslash, an escaped one in a string.'''
    c, n = sql[i], len(sql)
    j = i + 1
    while j < n:
        if sql[j] == c:
            if j + 1 < n and sql[j + 1] == c:  # a doubled quote inside
                j += 2
                continue
            break
        if backslash and sql[j] == '\\' and c == "'" and j + 1 < n:
            j += 2
            continue
        j += 1
    if j >= n:
        raise ValueError(f"The query has a {c} that isn't closed.")
    return j


def statements(sql, backslash=False):
    '''How many statements sql holds, by its semicolons outside strings, names and comments.'''
    parts = [(kind, text) for kind, text in tokens(sql, backslash) if kind != 'comment']
    return len([s for s in ' '.join(text if kind == 'code' else 'x' for kind, text in parts).split(';') if s.strip()])


def check_read_only(sql, allow_writes=False, backslash=False):
    '''Raises PermissionError when sql isn't one SELECT or WITH statement that only reads, unless
    allow_writes. It's a guard against mistakes: a database user that may only read is the
    protection that holds.'''
    parts = [(kind, text) for kind, text in tokens(sql, backslash) if kind != 'comment']
    code = ' '.join(text for kind, text in parts if kind == 'code')
    statements = [s for s in re.split(r';', ' '.join(text if kind == 'code' else 'x' for kind, text in parts)) if s.strip()]
    if not statements:
        raise ValueError('The query is empty.')
    if allow_writes:
        return
    if len(statements) > 1:
        raise PermissionError('The query has more than one statement. Send one SELECT, or set allow_writes to send several.')
    words = [w.upper() for w in re.findall(r'[A-Za-z_][A-Za-z0-9_$]*', code)]
    first = words[0] if words else ''
    if first not in READS:
        raise PermissionError(f"The query starts with {first or 'no keyword'}: only SELECT and WITH queries run unless "
                              'allow_writes is set.')
    written = sorted(set(words) & WRITES)
    if written:
        raise PermissionError(f"The query holds {', '.join(written)}, which can change the database: only queries that "
                              'read run unless allow_writes is set. If it is a name, quote it.')


def bind(sql, params, style, backslash=False):
    '''sql with its :name placeholders in the database's style, and the values in the order or
    by the names that style needs.

    style: 'named' (:name, for sqlite3 and SQLAlchemy), 'dollar' ($name, DuckDB), 'at' (@name,
    BigQuery) or 'qmark' (?, Snowflake, with the values as a list).
    Without params, sql is sent as it is, so a colon that isn't a placeholder, such as Snowflake's
    col:field, stays. Raises KeyError naming a placeholder that params lacks, or a param the query
    doesn't use.
    '''
    params = dict(params or {})
    if not params:
        return sql, [] if style == 'qmark' else {}
    parts = tokens(sql, backslash)
    used = [text for kind, text in parts if kind == 'param']
    missing = sorted(set(used) - set(params))
    if missing:
        raise KeyError(f"params has no value for {', '.join(':' + m for m in missing)}.")
    unused = sorted(set(params) - set(used))
    if unused:
        raise KeyError(f"The query has no placeholder for {', '.join(unused)}: write :{unused[0]} where its value goes.")
    pieces, ordered = [], []
    for kind, text in parts:
        if kind != 'param':
            pieces.append(text)
        elif style == 'named':
            pieces.append(':' + text)
        elif style == 'dollar':
            pieces.append('$' + text)
        elif style == 'at':
            pieces.append('@' + text)
        elif style == 'qmark':
            pieces.append('?')
            ordered.append(params[text])
        else:
            raise ValueError(f'Unknown style {style}')
    values = ordered if style == 'qmark' else {k: params[k] for k in dict.fromkeys(used)}
    return ''.join(pieces), values


def quote(name, mark='"', keep_case=False):
    '''A name as SQL writes it: as given when it's already quoted or simple, such as orders or
    ORDERS, which the database then reads as it reads unquoted names, else quoted with mark.
    keep_case: whether a simple name with capitals, such as Orders, is quoted too, for a database
    that folds unquoted names to lower case, as Postgres does.'''
    name = str(name).strip()
    if not name:
        raise ValueError('A name is empty.')
    if len(name) >= 2 and name[0] == name[-1] == mark:
        inner = name[1:-1]
        if mark in inner.replace(mark * 2, ''):
            raise ValueError(f'The name {name} has a {mark} inside that isn\'t doubled.')
        return name
    if SIMPLE_NAME.match(name) and not (keep_case and name != name.lower()):
        return name
    return mark + name.replace(mark, mark * 2) + mark


def qualified(parts, mark='"', keep_case=False):
    '''schema.table, or table, with each part quoted as quote() does. A part with a dot, such as a
    BigQuery project.dataset or a Snowflake database.schema, is split at its dots unless quoted.'''
    names = []
    for part in parts:
        part = (part or '').strip()
        if not part:
            continue
        if part[0] == mark:
            names.append(quote(part, mark))
        else:
            names.extend(quote(p, mark, keep_case) for p in part.split('.'))
    return '.'.join(names)


def select(schema, table, columns: List[str] = None, where: str = '', limit: int = DEFAULT_LIMIT, mark='"',
           limit_clause='LIMIT {n}', backslash=False, keep_case=False):
    '''The SELECT that read_table and read_view send. where is checked as a query is. keep_case:
    as quote() takes it.'''
    if not table:
        raise ValueError('Give the table or view to read.')
    if limit is None:
        limit = DEFAULT_LIMIT
    if int(limit) != limit or limit < 0:
        raise ValueError(f'limit should be the most rows to return, or 0 for all, not {limit}.')
    cols = ', '.join(quote(c, mark, keep_case) for c in columns) if columns else '*'
    sql = f'SELECT {cols} FROM {qualified([schema, table], mark, keep_case)}'
    if where and where.strip():
        if ';' in ' '.join(text for kind, text in tokens(where, backslash) if kind == 'code'):
            raise PermissionError('where should be a condition, with no ; in it.')
        check_read_only(f'SELECT 1 WHERE {where}', backslash=backslash)
        sql += f' WHERE {where}'
    if limit:
        # On a line of its own, so that a line comment that ends where, such as -- or BigQuery's #,
        # doesn't comment the limit out
        sql += ('\n' if where and where.strip() else ' ') + limit_clause.format(n=int(limit))
    return sql


def frame(names, rows) -> pd.DataFrame:
    '''A DataFrame of rows with the column names, as the dagboard's encoder can send it.'''
    return encodable(pd.DataFrame.from_records(list(rows), columns=list(names)))


def procedure(name, mark='"', keep_case=False):
    '''A procedure's name, possibly schema-qualified, checked and quoted.'''
    if not name or not str(name).strip():
        raise ValueError('Give the name of the procedure to call.')
    if any(c in str(name) for c in ';()') and not str(name).strip().startswith(mark):
        raise ValueError(f"'{name}' isn't a procedure's name: give the name alone, such as reports.refresh, and its "
                         'arguments in params.')
    return qualified([name], mark, keep_case)


def table_kinds(df: pd.DataFrame, kind_column='type') -> pd.DataFrame:
    '''list_tables' answer with the kinds named as the bricks name them: table or view.'''
    if kind_column in df.columns:
        df[kind_column] = df[kind_column].map(
            lambda k: 'view' if 'VIEW' in str(k).upper() else 'table' if k is not None else None)
    return df

