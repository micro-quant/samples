import base64
import csv
import datetime
import gzip
import io
import json
import logging
import os
import re
import warnings
import zipfile
from typing import Dict, List
from urllib.parse import parse_qsl, quote, urlencode, urlparse, urlunparse

import numpy as np
import pandas as pd

from examples.files.sources import DATA_DIR, MAX_BYTES, WORKSPACE_DATA, file_bytes, local_bytes, local_path, sample_files  # noqa: F401
from examples.utils.frames import encodable
from examples.utils.web import Client

log = logging.getLogger(__name__)

CACHE_BYTES = 20 * 2 ** 20  # downloads up to this size are kept for 10 minutes

FORMATS = ('csv', 'tsv', 'excel', 'parquet', 'json')
EXTENSIONS = {
    '.csv': 'csv', '.txt': 'csv', '.tsv': 'tsv', '.tab': 'tsv',
    '.xlsx': 'excel', '.xlsm': 'excel', '.xlsb': 'excel', '.xls': 'excel', '.ods': 'excel',
    '.parquet': 'parquet', '.pq': 'parquet',
    '.json': 'json', '.jsonl': 'json', '.ndjson': 'json',
}
MIME_TYPES = {
    'text/csv': 'csv', 'application/csv': 'csv', 'text/tab-separated-values': 'tsv',
    'application/vnd.ms-excel': 'excel',
    'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet': 'excel',
    'application/vnd.ms-excel.sheet.macroenabled.12': 'excel',
    'application/vnd.ms-excel.sheet.binary.macroenabled.12': 'excel',
    'application/vnd.oasis.opendocument.spreadsheet': 'excel',
    'application/vnd.apache.parquet': 'parquet', 'application/x-parquet': 'parquet',
    'application/json': 'json', 'application/x-ndjson': 'json', 'application/jsonl': 'json',
}
TYPES = ('text', 'int', 'float', 'bool', 'date', 'datetime', 'date_dmy', 'datetime_dmy')
# a date written with its day and month as numbers, such as 31/01/2024, 31.01.24 or 01-31-2024
NUMERIC_DATE = re.compile(r'^\s*(\d{1,2})([/.-])(\d{1,2})\2(\d{4}|\d{2})(?=$|[\sT])(.*)$', re.S)
DELIMITERS = ',;\t|'
# a number written with a decimal comma, as Excel writes CSV in most European locales, such as 1,5,
# -0,25, 1.234,5 or 1 234,5, or a whole number among them
DECIMAL_COMMA = re.compile(r'^[+-]?(?:\d{1,3}([. \u00a0\u202f])\d{3}(?:\1\d{3})*|\d+)(?:,\d+)?$')
TRUE, FALSE = {'true', 't', 'yes', 'y', '1'}, {'false', 'f', 'no', 'n', '0'}
# the text that pandas reads as a missing value by default, and R and Excel write for one, as NA,
# #N/A or null: missing in a column of numbers or dates, and text in a column of text
MISSING = frozenset(('#N/A', '#N/A N/A', '#NA', '-1.#IND', '-1.#QNAN', '-NaN', '-nan', '1.#IND', '1.#QNAN', '<NA>', 'N/A',
                     'NA', 'NULL', 'NaN', 'None', 'n/a', 'nan', 'null'))
# the text that pandas reads as true or false by default
BOOLS = {'True': True, 'TRUE': True, 'true': True, 'False': False, 'FALSE': False, 'false': False}
KINDS = {'str': 'text', 'string': 'text', 'integer': 'int', 'number': 'float', 'boolean': 'bool', 'timestamp': 'datetime'}

_web = Client('The file host', ttl=600, maxsize=16)
# How a Git LFS pointer starts: the text a repository holds in place of a file it keeps in Git LFS
LFS_POINTER = b'version https://git-lfs.github.com/spec/v1\n'


def download(url):
    '''The bytes at url, after direct_url, and the MIME type the host gives. Raises ValueError when
    the host answers with a web page, as a sign-in page for a file that isn't shared, or with a Git
    LFS pointer that isn't GitHub's.'''
    direct = direct_url(url)
    content, mime = _web.request('GET', direct, f'the file at {url}', headers={'Accept': '*/*'}, parse=_body, cache=False)
    if content.startswith(LFS_POINTER):
        # raw.githubusercontent.com serves a file kept in Git LFS as its pointer; GitHub serves the file itself from
        # media.githubusercontent.com, with the same owner, repository, ref and path
        parsed = urlparse(direct)
        if parsed.netloc.lower() != 'raw.githubusercontent.com':
            raise ValueError(f"{url} gives a Git LFS pointer, not the file: give the link that downloads the file itself.")
        media = urlunparse(parsed._replace(netloc='media.githubusercontent.com', path='/media' + parsed.path))
        content, mime = _web.request('GET', media, f'the file at {url}', headers={'Accept': '*/*'}, parse=_body, cache=False)
    if mime == 'text/html' or content.lstrip()[:15].lower().startswith((b'<!doctype html', b'<html')):
        raise ValueError(f"{url} gives a web page, not a file: share the file with anyone who has the link, or give the "
                         "link that downloads it.")
    return content, mime


def _body(response):
    content = response.content
    if len(content) > MAX_BYTES:
        raise ValueError(too_large())
    headers = getattr(response, 'headers', None) or {}
    mime = next((v for k, v in headers.items() if k.lower() == 'content-type'), '') or ''
    return content, mime.split(';')[0].strip().lower()


def cached_download(url):
    '''download(url), kept for 10 minutes when it's at most CACHE_BYTES.'''
    key = direct_url(url)
    if key in _web.cache:
        return _web.cache[key]
    found = download(url)
    if len(found[0]) <= CACHE_BYTES:
        _web.cache[key] = found
    return found


def direct_url(url):
    '''The link that downloads the file a shared or console link shows.

    - Google Sheets: a sheet's link, or a published one, becomes its CSV export, of the tab its
      gid names, unless it already downloads: an export, gviz/tq, or a published output=;
    - Dropbox: dl=1;
    - OneDrive: the share link through OneDrive's shares API; SharePoint: download=1;
    - GitHub: a file's page becomes its raw file;
    - s3://bucket/key and gs://bucket/object become the public object's HTTPS URL, and a Cloud
      Console link to an object becomes storage.googleapis.com's.
    '''
    url = (url or '').strip()
    parsed = urlparse(url)
    scheme, host, path = parsed.scheme.lower(), parsed.netloc.lower(), parsed.path
    if scheme in ('s3', 'gs'):
        bucket, key = _bucket_and_key(url, 'key' if scheme == 's3' else 'object')
        if scheme == 'gs':
            return f'https://storage.googleapis.com/{bucket}/{key}'
        # AWS's certificate *.s3.amazonaws.com covers one label only, so a bucket with a dot in
        # its name needs the path-style URL over HTTPS
        return f'https://s3.amazonaws.com/{bucket}/{key}' if '.' in bucket else f'https://{bucket}.s3.amazonaws.com/{key}'
    if scheme not in ('http', 'https'):
        raise ValueError(f"'{url}' isn't a link: give an https:// link, or an s3:// or gs:// object.")
    query = dict(parse_qsl(parsed.query, keep_blank_values=True))
    if host == 'docs.google.com' and path.startswith('/spreadsheets/'):
        gid = query.get('gid') or dict(parse_qsl(parsed.fragment)).get('gid')
        return _sheet_csv_url(url, path, gid)
    if host in ('www.dropbox.com', 'dropbox.com'):
        query['dl'] = '1'
        return urlunparse(parsed._replace(query=urlencode(query)))
    if host in ('1drv.ms', 'onedrive.live.com'):
        token = base64.urlsafe_b64encode(url.encode()).decode().rstrip('=')
        return f'https://api.onedrive.com/v1.0/shares/u!{token}/root/content'
    if host.endswith('.sharepoint.com') and 'download' not in query:
        query['download'] = '1'
        return urlunparse(parsed._replace(query=urlencode(query)))
    if host in ('github.com', 'www.github.com'):
        blob = re.match(r'^/([^/]+)/([^/]+)/(?:blob|raw)/(.+)$', path)
        if blob:
            return f'https://raw.githubusercontent.com/{blob[1]}/{blob[2]}/{blob[3]}'
    if host == 'storage.cloud.google.com':
        return urlunparse(parsed._replace(netloc='storage.googleapis.com'))
    if host == 'console.cloud.google.com':
        obj = re.match(r'^/storage/browser/_details/([^/]+)/(.+)$', path)
        if obj:
            return f'https://storage.googleapis.com/{obj[1]}/{obj[2]}'
    return url


def _sheet_csv_url(url, path, gid):
    '''The CSV export of the Google sheet at path, of the tab gid names, or url when the link
    already downloads: an export, a query's output (gviz/tq, which can name its tab by name), or
    a published sheet's output in a format it names, such as xlsx.'''
    # a browser signed in to several Google accounts puts the account's number first
    path = re.sub(r'^/spreadsheets/u/\d+/', '/spreadsheets/', path)
    if '/gviz/' in path:
        return url
    published = re.match(r'^/spreadsheets/d/e/([^/]+)', path)
    if published:
        if path.rstrip('/').endswith('/pub') and dict(parse_qsl(urlparse(url).query)).get('output'):
            return url
        params = {'output': 'csv', **({'gid': gid} if gid else {})}
        return f'https://docs.google.com/spreadsheets/d/e/{published[1]}/pub?{urlencode(params)}'
    sheet = re.match(r'^/spreadsheets/d/([^/]+)', path)
    if sheet and not path.rstrip('/').endswith('/export'):
        params = {'format': 'csv', **({'gid': gid} if gid else {})}
        return f'https://docs.google.com/spreadsheets/d/{sheet[1]}/export?{urlencode(params)}'
    return url


def _bucket_and_key(url, part):
    '''The bucket of an s3:// or gs:// link, and the rest, its object's name, percent-encoded but
    for /: an object's name may hold # and ?, which a URL would read as its fragment and query.'''
    scheme, _, rest = url.partition('://')
    bucket, _, key = rest.partition('/')
    if not re.fullmatch(r'[\w.-]+', bucket, re.A) or not key.strip('/'):
        raise ValueError(f"'{url}' should be {scheme.lower()}://bucket/{part}.")
    return bucket, quote(key, safe='/')


def detect_format(data, fmt='', name='', mime=''):
    '''The format to read data as: fmt when given, else from the MIME type, the name's ending, or
    the first bytes, and CSV when none says. An Excel MIME type counts only for bytes that start as
    a workbook does: Windows types every .csv application/vnd.ms-excel when Office is installed.'''
    fmt = (fmt or '').strip().lower()
    if fmt:
        fmt = {'xlsx': 'excel', 'xls': 'excel', 'xlsm': 'excel', 'ods': 'excel', 'jsonl': 'json',
               'txt': 'csv', 'pq': 'parquet'}.get(fmt, fmt)
        if fmt not in FORMATS:
            raise ValueError(f"format should be one of {', '.join(FORMATS)}, or empty to tell from the file, not '{fmt}'.")
        return fmt
    if mime in MIME_TYPES and (MIME_TYPES[mime] != 'excel' or data[:4] in (b'\xd0\xcf\x11\xe0', b'PK\x03\x04')):
        return MIME_TYPES[mime]
    stem, ext = os.path.splitext(urlparse(name).path if '://' in name else name)
    if ext.lower() in ('.gz', '.zip'):
        ext = os.path.splitext(stem)[1]
    ext = ext.lower()
    if ext in EXTENSIONS:
        return EXTENSIONS[ext]
    head = data[:8]
    if head.startswith(b'\x1f\x8b'):
        return 'csv'  # gzip, which unpack() opens
    if head.startswith(b'PAR1'):
        return 'parquet'
    if head.startswith(b'\xd0\xcf\x11\xe0'):
        return 'excel'
    if head.startswith(b'PK\x03\x04'):
        try:
            names = zipfile.ZipFile(io.BytesIO(data)).namelist()
        except zipfile.BadZipFile:
            return 'csv'
        if any(n.startswith('xl/') for n in names) or 'content.xml' in names:
            return 'excel'
        return 'csv'  # a zipped CSV, which unpack() opens
    wide = bom_encoding(data)
    # past a byte order mark: UTF-8's, as Windows tools write it, or a wider encoding's
    if wide:
        first = data[:64].decode(wide, errors='ignore').lstrip()[:1].encode()
    else:
        first = data.removeprefix(b'\xef\xbb\xbf').lstrip()[:1]
    if first in (b'{', b'['):
        return 'json'
    return 'csv'


def unpack(data, name=''):
    '''data with gzip, or a zip of one file, opened, and the name of what it held: None when it was
    neither.'''
    if data[:2] == b'\x1f\x8b':
        stem, ext = os.path.splitext(urlparse(name).path if '://' in name else name)
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as held:
            return read_limited(held), stem if ext.lower() == '.gz' else ''
    if data[:4] == b'PK\x03\x04':
        try:
            archive = zipfile.ZipFile(io.BytesIO(data))
        except zipfile.BadZipFile:
            return data, None
        names = archive.namelist()
        if any(n.startswith('xl/') for n in names) or 'content.xml' in names:
            return data, None  # a workbook
        files = [n for n in names if not n.endswith('/') and not n.split('/')[-1].startswith('.')
                 and not n.startswith('__MACOSX/')]
        if len(files) != 1:
            raise ValueError(f"The zip file holds {len(files)} files: a brick reads a zip of one file only.")
        info = archive.getinfo(files[0])
        if info.file_size > MAX_BYTES:
            raise ValueError(too_large())
        try:
            with archive.open(info) as held:  # read with the limit too, since a zip's header can understate the size
                return read_limited(held), files[0]
        except zipfile.BadZipFile as e:
            raise ValueError(f"The zip file is damaged: {e}.") from None
    return data, None


def too_large():
    '''The message for a file over MAX_BYTES.'''
    return f"The file is larger than {MAX_BYTES // 2 ** 20} MB, the most a brick reads."


def read_limited(stream):
    '''What stream holds, read in chunks, so a small gzip or zip that unpacks to more than MAX_BYTES
    stops at the limit instead of filling the worker's memory.'''
    chunks, size = [], 0
    while chunk := stream.read(2 ** 20):
        size += len(chunk)
        if size > MAX_BYTES:
            raise ValueError(too_large())
        chunks.append(chunk)
    return b''.join(chunks)


BOMS = ((b'\xff\xfe\x00\x00', 'utf-32'), (b'\x00\x00\xfe\xff', 'utf-32'), (b'\xff\xfe', 'utf-16'), (b'\xfe\xff', 'utf-16'))


def bom_encoding(data):
    '''The UTF-16 or UTF-32 encoding that data's byte order mark names, or '' when it has none.'''
    return next((enc for bom, enc in BOMS if data.startswith(bom)), '')


def text_of(data, encoding=''):
    '''data as text: in encoding when given, else UTF-16 or UTF-32 by its byte order mark, as
    Excel's Unicode Text export, UTF-8, with or without its BOM, or Windows-1252.'''
    encoding = encoding or bom_encoding(data)
    if encoding:
        return data.decode(encoding)
    try:
        return data.decode('utf-8-sig')
    except UnicodeDecodeError:
        return data.decode('cp1252', errors='replace')


def read(data: bytes, fmt: str, sheet: str = '', delimiter: str = '', header_row: int = 1, columns: List[str] = None,
         types: Dict[str, str] = None, records: str = '', encoding: str = '', name: str = '', mime: str = '') -> pd.DataFrame:
    '''The table in data, read as read_table's docstring says.'''
    if header_row is None:
        header_row = 1
    if int(header_row) != header_row or header_row < 0:
        raise ValueError(f"header_row should be the number of the row with the column names, from 1, or 0 for none, not {header_row}.")
    header = int(header_row) - 1 if header_row else None
    given = fmt
    fmt = detect_format(data, given, name, mime)
    if fmt != 'excel':
        data, held = unpack(data, name)
        if held is not None and not given:
            fmt = detect_format(data, '', held)  # what the gzip or zip held
    if len(data) > MAX_BYTES:
        raise ValueError(too_large())
    decimal_comma = False
    text = {str(col) for col, kind in (types or {}).items() if _kind(kind) == 'text'}
    if fmt in ('csv', 'tsv'):
        df, sep = _read_text(text_of(data, encoding), '\t' if fmt == 'tsv' and not delimiter else delimiter, header, text)
        decimal_comma = sep != ','
    elif fmt == 'excel':
        df = _read_excel(data, sheet, header, text)
    elif fmt == 'parquet':
        df = _read_parquet(data, columns)
    else:
        df = _read_json(text_of(data, encoding), records, name)
    if header is None and fmt in ('csv', 'tsv', 'excel'):
        df.columns = [str(i) for i in range(len(df.columns))]
    df = select(df, columns)
    df = convert(df, types, decimal_comma=decimal_comma)
    return encodable(df.reset_index(drop=True))


def _read_text(text, delimiter, header, keep=()):
    '''The table in text, and the delimiter it was read with. The columns that keep names, as
    their names will be, are read as the text the file has, such as 00123; in a file whose
    delimiter isn't a comma, another text column of numbers with decimal commas, such as 1,5,
    reads as float.'''
    sep = delimiter if delimiter else _sniff(text, header or 0)
    if sep == '\\t':
        sep = '\t'
    if not text.strip():
        return pd.DataFrame(), sep
    # index_col=False: a line with a value more than the header, as some files end each line with
    # a delimiter, keeps its first value as data
    try:
        # header=None numbers the columns from 0, which read() names '0', '1' and on
        dtype = {name: str for col in keep for name in ([int(col)] if header is None and col.isdigit() else [col])}
        # pandas only warns when it cuts a line's values past the header's last column
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', pd.errors.ParserWarning)
            df = pd.read_csv(io.StringIO(text), sep=sep, header=header, index_col=False, skipinitialspace=sep != '\t',
                             dtype=dtype or None, keep_default_na=False, na_values=[''])
        if header is not None and any(issubclass(w.category, pd.errors.ParserWarning) for w in caught):
            _check_width(text, sep, header, len(df.columns))
    except pd.errors.ParserError:
        rows = _text_rows(text, sep)
        if header is not None and header >= rows:
            raise _past_end(header, rows) from None
        raise
    skip = {i for i, col in enumerate(df.columns) if str(col) in keep}
    if sep != ',':
        for i, col in enumerate(df.columns):
            if i in skip:
                continue
            s = df[col]
            if s.dtype == object or pd.api.types.is_string_dtype(s):
                s = s.mask(s.map(_missing).astype(bool))
                values = [v.strip() for v in s.dropna() if isinstance(v, str)]
                if (values and len(values) == s.notna().sum() and any(',' in v for v in values)
                        and all(DECIMAL_COMMA.match(v) for v in values)):
                    df[col] = s.map(lambda v: _comma_number(v.strip()) if isinstance(v, str) else v).astype(float)
    return _missing_in_numbers(df, skip), sep


def _check_width(text, sep, header, width):
    '''Raises ValueError naming the first line below the header, the row header counts from 0
    among the lines that aren't empty, with a value past the header's width columns, which pandas
    would leave out. A line that only ends with the delimiter, as some files write each line, has
    no such value.'''
    if len(sep) != 1:
        return
    rows = csv.reader(io.StringIO(text), delimiter=sep, skipinitialspace=sep != '\t')
    seen = 0
    for row in rows:
        if not row:
            continue
        seen += 1
        if seen > header + 1 and len(row) > width and any(value.strip() for value in row[width:]):
            shown = 'a tab' if sep == '\t' else f"'{sep}'"
            raise ValueError(f"Line {rows.line_num} has {len(row)} values, but the header names only {width} "
                             f"column{'s' if width != 1 else ''}, so values would be lost. When the values aren't "
                             f"separated by {shown}, give the delimiter, such as ; for numbers with decimal commas.")


def _text_rows(text, sep):
    '''How many rows a text file has, not counting empty lines, as pandas counts them for its header.'''
    if len(sep) != 1:
        return sum(1 for line in text.splitlines() if line.strip())
    return sum(1 for row in csv.reader(io.StringIO(text), delimiter=sep) if row)


def _past_end(header, rows):
    '''The error for a header row, 0-based, past the last of a table's rows.'''
    return ValueError(f'header_row is {header + 1}, but the table has only {rows} rows; give the number of the row '
                      f'with the column names, from 1 to {rows}, or 0 for none.')


def _sniff(text, header=0):
    '''The delimiter of text, guessed from the header row, which header counts from 0 among the
    lines that aren't empty, and the lines after it: lines above it, such as a title, have their own
    punctuation.'''
    lines = [line for line in text[:65536 * (header + 1)].splitlines() if line.strip()]
    sample = '\n'.join(lines[header:header + 50])
    try:
        return csv.Sniffer().sniff(sample, delimiters=DELIMITERS).delimiter
    except csv.Error:
        return ','


def _read_excel(data, sheet, header, keep=()):
    '''The table in a sheet, read as pandas' read_excel does, but with its empty rows left out, as
    read_csv leaves out empty lines, and the empty columns left of it and right of it, so a table
    that doesn't start at A1 reads as one that does, and header counts rows from the first that
    isn't empty. The columns that keep names, as their names will be, and those whose cells are
    all text cells, are read as text, so a text cell such as 00123 isn't read as a number.'''
    import python_calamine  # the single-user app loads it with the brick
    from pandas.io.parsers import TextParser

    book = pd.ExcelFile(io.BytesIO(data), engine='calamine')
    names = [str(n) for n in book.sheet_names]
    shown = [str(m.name) for m in book.book.sheets_metadata if m.visible == python_calamine.SheetVisibleEnum.Visible]
    name = _sheet(names, sheet, shown)
    rows = _sheet_rows(book.book.get_sheet_by_name(name).to_python(skip_empty_area=False))
    if not rows:
        return pd.DataFrame()
    if header is not None and header >= len(rows):
        raise _past_end(header, len(rows))
    width = len(rows[0])
    if header is None:
        names, body = [str(i) for i in range(width)], rows
    else:
        names, body = [str(c) for c in TextParser(rows[:header + 1], header=header).read().columns], rows[header + 1:]
    texts = {i for i in range(width) if names[i] in keep or _text_cells([row[i] for row in body])}
    try:
        # a converter keeps pandas from reading its column's values as numbers
        df = TextParser(rows, header=header, skip_blank_lines=False, converters={i: str for i in texts},
                        keep_default_na=False, na_values=['']).read()
    except pd.errors.EmptyDataError:
        return pd.DataFrame()
    return _missing_in_numbers(df, texts)


def _missing(value):
    '''Whether value is text that MISSING lists.'''
    return isinstance(value, str) and value.strip() in MISSING


def _missing_in_numbers(df, skip=()):
    '''df with each column, but those at the positions skip lists, whose values are numbers, or
    dates in a sheet, or true and false, and text that MISSING lists, read with that text missing,
    as pandas reads a file by default, and each column of only that text read as empty. Text such
    as NA stays text in other columns, as a country code.'''
    for i in range(df.shape[1]):
        s = df.iloc[:, i]
        if i in skip or not (s.dtype == object or pd.api.types.is_string_dtype(s)):
            continue
        marked = s.map(_missing).astype(bool)
        if not marked.any():
            continue
        rest = s.mask(marked)
        values = rest.dropna()
        if values.empty:
            df.isetitem(i, pd.Series(np.nan, index=s.index))
        elif values.map(lambda v: isinstance(v, bool) or v in BOOLS).all():
            df.isetitem(i, rest.map(lambda v: BOOLS.get(v, v)))
        elif values.map(lambda v: isinstance(v, (datetime.datetime, datetime.date))).all():
            df.isetitem(i, pd.to_datetime(rest))
        elif not values.map(lambda v: isinstance(v, bool)).any():
            numbers = pd.to_numeric(rest, errors='coerce')
            if numbers.notna().sum() == len(values):
                df.isetitem(i, numbers)
    return df


def _sheet_rows(cells):
    '''A sheet's rows of cells, as calamine gives them, without the rows whose cells are all empty
    and the empty columns at either side, and with each cell as pandas' read_excel gives it: whole
    numbers as int, and dates as datetimes.'''
    def empty(value):
        return value is None or value == ''

    rows = [row for row in cells if not all(empty(v) for v in row)]
    used = [i for i in range(max((len(row) for row in rows), default=0)) if any(i < len(row) and not empty(row[i]) for row in rows)]
    if not used:
        return []
    first, last = used[0], used[-1] + 1
    return [[_cell(v) for v in row[first:last]] + [''] * (last - first - len(row[first:last])) for row in rows]


def _text_cells(values):
    '''Whether a sheet's column of values, as _sheet_rows gives them, has cells and they're all
    text, not counting the text that MISSING lists.'''
    values = [v for v in values if v != '' and not _missing(v)]
    return bool(values) and all(isinstance(v, str) for v in values)


def _cell(value):
    '''A calamine cell as pandas' read_excel gives it.'''
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, datetime.date) and not isinstance(value, datetime.datetime):
        return datetime.datetime(value.year, value.month, value.day)
    return value


def sheet_names(data):
    '''The names of a workbook's sheets, in order.'''
    import python_calamine  # noqa: F401

    return [str(n) for n in pd.ExcelFile(io.BytesIO(data), engine='calamine').sheet_names]


def _sheet(names, sheet, shown=()):
    '''The name of the sheet that sheet names, among names, by its name or its number from 1, or,
    when it's empty, the first sheet that shown, the sheets that aren't hidden, has: Excel opens a
    workbook on one, and a hidden sheet first, such as a template's lists, isn't the user's table.'''
    if not names:
        raise ValueError('The workbook has no sheets.')
    sheet = '' if sheet is None else str(sheet).strip()
    if not sheet:
        return next((name for name in names if name in shown), names[0])
    if sheet in names:
        return sheet
    lowered = {n.lower(): n for n in names}
    if sheet.lower() in lowered:
        return lowered[sheet.lower()]
    if sheet.isdigit() and 1 <= int(sheet) <= len(names):
        return names[int(sheet) - 1]
    raise LookupError(f"The workbook has no sheet '{sheet}': its sheets are {', '.join(names)}. Give a name, or a number from 1.")


def _read_parquet(data, columns):
    '''The table in a Parquet file, with the levels of the index pandas saved in it that have names,
    such as a time series' dates saved with set_index('date'), as its first columns, as
    reset_index() gives them; an index without names only numbers the rows, so it's left out.'''
    import pyarrow.parquet as pq

    table = pq.read_table(io.BytesIO(data), columns=list(columns) if columns else None)
    df = table.to_pandas()
    named = [name for name in df.index.names if name is not None and name not in df.columns]
    return df.reset_index(level=named) if named else df


def _read_json(text, records, name):
    text = text.strip()
    if not text:
        return pd.DataFrame()
    try:
        payload = json.loads(text)
    except ValueError:
        # JSON Lines: one value a line
        try:
            payload = [json.loads(line) for line in text.splitlines() if line.strip()]
        except ValueError as err:
            raise ValueError(f"The file isn't JSON or JSON Lines: {err}") from err
    if records:
        payload = _follow(payload, records)
    elif isinstance(payload, dict):
        lists = [k for k, v in payload.items() if isinstance(v, list) and v and all(isinstance(x, dict) for x in v)]
        if len(lists) == 1:
            payload = payload[lists[0]]
        elif payload and all(isinstance(v, list) for v in payload.values()) and len({len(v) for v in payload.values()}) == 1:
            return pd.DataFrame(payload)
    if isinstance(payload, list):
        if all(isinstance(x, dict) for x in payload):
            return pd.json_normalize(payload)
        if all(isinstance(x, list) for x in payload) and payload:
            return pd.DataFrame(payload[1:], columns=[str(c) for c in payload[0]])
        return pd.DataFrame({'value': payload})
    if isinstance(payload, dict):
        return pd.json_normalize([payload])
    return pd.DataFrame({'value': [payload]})


def _follow(payload, records):
    '''The value at records, a path of keys and list indexes joined by dots, in the JSON payload.'''
    for key in records.split('.'):
        if isinstance(payload, dict) and key in payload:
            payload = payload[key]
        elif isinstance(payload, list) and key.isdigit() and int(key) < len(payload):
            payload = payload[int(key)]
        else:
            raise LookupError(f"The JSON has no '{key}' on the way to records '{records}'.")
    return payload


def select(df, columns):
    '''df with only columns, in their order; raises LookupError naming any it lacks.'''
    if not columns:
        return df
    names = [str(c) for c in df.columns]
    df.columns = names
    missing = [c for c in columns if c not in names]
    if missing:
        raise LookupError(f"The table has no column {', '.join(repr(c) for c in missing)}: its columns are "
                          f"{', '.join(names[:50])}{' …' if len(names) > 50 else ''}.")
    return df[list(columns)]


def convert(df, types, decimal_comma=False):
    '''df with the columns that types names converted: text, int, float, bool, date or datetime,
    and date_dmy or datetime_dmy for numeric dates read day-first. int and float read numbers with
    a decimal comma, such as 1,5, too when decimal_comma, as in a file whose delimiter isn't a
    comma.'''
    if not types:
        return df
    df = df.copy()
    df.columns = [str(c) for c in df.columns]
    for col, kind in types.items():
        kind = _kind(kind)
        if col not in df.columns:
            raise LookupError(f"types names column '{col}', which the table doesn't have.")
        if kind not in TYPES:
            raise ValueError(f"The type of '{col}' should be one of {', '.join(TYPES)}, not '{kind}'.")
        s = df[col]
        if kind != 'text':
            s = s.mask(s.map(_missing).astype(bool))
        if kind == 'text':
            df[col] = s.map(lambda v: None if pd.isna(v) else str(v))
        elif kind in ('int', 'float'):
            text = s.dtype == object or pd.api.types.is_string_dtype(s)
            numbers = pd.to_numeric(s.map(lambda v: _number_text(v, decimal_comma)) if text else s, errors='coerce')
            bad = numbers.isna() & s.notna() & (s.astype(str).str.strip() != '')
            if bad.any():
                raise ValueError(f"Column '{col}' has values that aren't numbers, such as {s[bad].iloc[0]!r}.")
            if kind == 'int':
                floats = numbers.astype(float)
                fractional = numbers.notna() & ~(np.isfinite(floats) & (floats == np.floor(floats)))
                if fractional.any():
                    value = s[fractional].iloc[0]
                    value = value.item() if isinstance(value, np.generic) else value
                    raise ValueError(f"Column '{col}' has values that aren't whole numbers, such as {value!r}; use float.")
                # int64 would wrap a larger number around into a negative one
                if numbers.dtype == np.uint64:
                    big = numbers > np.iinfo(np.int64).max
                elif pd.api.types.is_float_dtype(numbers):
                    big = (floats >= 2.0 ** 63) | (floats < -2.0 ** 63)
                else:
                    big = pd.Series(False, index=numbers.index)
                if big.any():
                    value = s[big].iloc[0]
                    value = value.item() if isinstance(value, np.generic) else value
                    raise ValueError(f"Column '{col}' has numbers too large for int, such as {value!r}; use text for ids, "
                                     "or float.")
            df[col] = numbers.astype('int64') if kind == 'int' and not numbers.isna().any() else numbers.astype(float)
        elif kind == 'bool':
            df[col] = s.map(_bool).astype('boolean')
        else:
            when = _datetimes(s, col, dayfirst=True if kind.endswith('_dmy') else None)
            df[col] = when.dt.normalize() if kind in ('date', 'date_dmy') else when
    return df


def _kind(kind):
    '''A type of types, by its name or another name for it, such as string for text.'''
    kind = str(kind).strip().lower()
    return KINDS.get(kind, kind)


def _numeric_datetimes(s, col):
    '''A column of numbers as UTC datetimes, by the shape that all its values share: 4-digit whole
    numbers are years, as 1 January; 8-digit ones are YYYYMMDD dates; numbers of 9 to 11 digits are
    Unix times in seconds, and of 12 to 14 digits in milliseconds. Raises ValueError naming col and
    a value that fits none, or another shape than the column's first value, rather than read a
    number as nanoseconds since 1970 as pd.to_datetime does.'''
    values = s.dropna()
    if values.empty:
        return pd.to_datetime(s.astype(float), utc=True)
    numbers = values.astype(float)
    whole = np.isfinite(numbers) & (numbers == np.floor(numbers))
    shapes = pd.Series('', index=values.index, dtype=object)
    shapes[whole & (numbers >= 1000) & (numbers <= 9999)] = 'year'
    ymd = whole & (numbers >= 10000101) & (numbers <= 99991231)
    if ymd.any():
        days = pd.to_datetime(numbers[ymd].astype('int64').astype(str), format='%Y%m%d', errors='coerce')
        shapes[days[days.notna()].index] = 'ymd'
    shapes[(numbers >= 1e8) & (numbers < 1e11)] = 's'
    shapes[(numbers >= 1e11) & (numbers < 1e14)] = 'ms'
    kind = shapes.iloc[0]
    bad = shapes != kind
    if not kind or bad.any():
        value = values[bad].iloc[0] if kind else values.iloc[0]
        value = value.item() if isinstance(value, np.generic) else value
        value = int(value) if isinstance(value, float) and value.is_integer() else value
        raise ValueError(f"Column '{col}' has numbers that don't read as dates, such as {value!r}: dates as numbers "
                         "are years such as 2024, YYYYMMDD dates such as 20240131, or Unix times in seconds or "
                         "milliseconds, all in one shape.")
    if kind in ('year', 'ymd'):
        text = numbers.astype('int64').astype(str)
        parsed = pd.to_datetime(text, format='%Y' if kind == 'year' else '%Y%m%d', utc=True)
    else:
        parsed = pd.to_datetime(numbers, unit=kind, utc=True)
    return parsed.reindex(s.index)


def _datetimes(s, col, dayfirst=None):
    '''s as UTC datetimes. Numeric dates, such as 01/02/2024, read day-first when dayfirst, or,
    when it's None, when a value of s can only be day-first, as 31/01/2024, else month-first: the
    same in any row order. Numbers read as _numeric_datetimes says. Raises ValueError naming col
    and a value that doesn't read.'''
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        return _numeric_datetimes(s, col)
    if not (s.dtype == object or pd.api.types.is_string_dtype(s)):
        return pd.to_datetime(s, utc=True, errors='raise')
    numeric = {v: m for v in pd.unique(s.dropna()) if isinstance(v, str) and (m := NUMERIC_DATE.match(v))}
    guessed = dayfirst is None
    if guessed:
        dayfirst = any(int(m[1]) > 12 for m in numeric.values())

    def iso(value):
        m = numeric.get(value) if isinstance(value, str) else None
        if m is None:
            return value
        day, month = (m[1], m[3]) if dayfirst else (m[3], m[1])
        if not 1 <= int(month) <= 12:
            raise ValueError(f"Column '{col}' has dates that read neither day-first nor month-first, such as {value!r}."
                             if guessed else f"Column '{col}' has values that aren't day-first dates, such as {value!r}.")
        year = int(m[4]) if len(m[4]) == 4 else int(m[4]) + (2000 if int(m[4]) < 69 else 1900)  # as strptime's %y
        return f'{year:04d}-{int(month):02d}-{int(day):02d}{m[5]}'

    text = s.map(iso) if numeric else s
    try:
        return pd.to_datetime(text, utc=True, errors='raise')
    except (ValueError, TypeError, OverflowError):
        pass  # values in more than one format, or ones that aren't dates: each on its own
    parsed = pd.to_datetime(text, utc=True, errors='coerce', format='mixed')
    bad = parsed.isna() & s.notna() & (s.astype(str).str.strip() != '')
    if bad.any():
        raise ValueError(f"Column '{col}' has values that aren't dates, such as {s[bad].iloc[0]!r}.")
    return parsed


def _number_text(value, decimal_comma=False):
    if isinstance(value, str):
        text = value.strip()
        m = DECIMAL_COMMA.match(text) if decimal_comma else None
        # 1.234 alone could be either way, so it reads as a decimal point
        if m and (',' in text or (m[1] and m[1] != '.')):
            return _comma_number(text)
        return text or None
    return value


def _comma_number(text):
    '''text, a number that DECIMAL_COMMA matches, such as 1.234,5, written as Python reads it.'''
    m = DECIMAL_COMMA.match(text)
    if m[1]:
        text = text.replace(m[1], '')
    return text.replace(',', '.')


def _bool(value):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return pd.NA
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in TRUE:
        return True
    if text in FALSE:
        return False
    if text == '':
        return pd.NA
    raise ValueError(f"'{value}' isn't true or false.")
