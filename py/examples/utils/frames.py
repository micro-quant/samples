import datetime
import decimal
import json
import math

import numpy as np
import pandas as pd

# The kinds of values one column may hold, as the dagboard's encoder sends them. A column that
# mixes kinds, such as numbers and text in a spreadsheet, can't be sent.
NUMBERS = (int, float, np.integer, np.floating)


def encodable(df: pd.DataFrame) -> pd.DataFrame:
    '''A copy of df that the dagboard's encoder can send: text column names, each once, and columns
    of one kind of value each.

    A column of Decimals becomes floats, one of datetimes UTC timestamps, with naive ones read as
    UTC, and one of booleans with gaps pandas' nullable booleans. A column that mixes kinds, or
    holds values the encoder has no type for, such as bytes, lists or dicts, becomes text: lists
    and dicts as JSON. Missing values stay missing. Categories become their values, and time spans
    and periods text.
    '''
    df = df.copy()
    df.columns = _unique([str(c) for c in df.columns])
    for col in df.columns:
        s = df[col]
        if isinstance(s.dtype, pd.CategoricalDtype):
            s = s.astype(object).where(s.notna(), None)
        if pd.api.types.is_timedelta64_dtype(s.dtype) or isinstance(s.dtype, pd.PeriodDtype):
            df[col] = s.astype(str).where(s.notna(), None)
            continue
        if pd.api.types.is_datetime64_any_dtype(s.dtype):
            df[col] = s.dt.tz_localize('UTC') if s.dt.tz is None else s.dt.tz_convert('UTC')
            continue
        if s.dtype != object:
            df[col] = s
            continue
        present = [v for v in s if not _missing(v)]
        kinds = {type(v) for v in present}
        if not kinds or kinds == {str}:
            df[col] = s.where(s.notna(), None)
        elif all(issubclass(k, (bool, np.bool_)) for k in kinds):
            df[col] = s.astype('boolean')
        elif all(issubclass(k, NUMBERS + (decimal.Decimal,)) and not issubclass(k, (bool, np.bool_)) for k in kinds):
            df[col] = pd.to_numeric(s.map(lambda v: None if _missing(v) else float(v) if isinstance(v, decimal.Decimal) else v))
        elif all(issubclass(k, (datetime.datetime, pd.Timestamp)) for k in kinds):
            df[col] = pd.to_datetime(s, utc=True)
        elif all(issubclass(k, datetime.date) and not issubclass(k, datetime.datetime) for k in kinds):
            df[col] = s.where(s.notna(), None)
        else:
            df[col] = s.map(lambda v: None if _missing(v) else _text(v))
    return df


def _missing(value):
    if value is None or value is pd.NaT or value is pd.NA:
        return True
    return isinstance(value, (float, np.floating)) and math.isnan(value)


def _text(value):
    if isinstance(value, str):
        return value
    if isinstance(value, (bytes, bytearray, memoryview)):
        data = bytes(value)
        try:
            return data.decode('utf-8')
        except UnicodeDecodeError:
            return data.hex()
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, default=str, ensure_ascii=False)
    if isinstance(value, np.ndarray):
        return json.dumps(value.tolist(), default=str, ensure_ascii=False)
    return str(value)


def _unique(names):
    '''names with a repeated one numbered from its second time: id, id_2, id_3.'''
    seen = {}
    taken = set(names)
    out = []
    for name in names:
        if name not in seen:
            seen[name] = 1
            out.append(name)
            continue
        n = seen[name]
        while True:
            n += 1
            candidate = f'{name}_{n}'
            if candidate not in taken:
                break
        seen[name] = n
        taken.add(candidate)
        out.append(candidate)
    return out


def empty_timeseries() -> pd.Series:
    '''A timeseries with no rows, indexed by (timestamp, id): its levels hold objects, since the
    dagboard's encoder can't send an empty timezone-aware DatetimeIndex.'''
    index = pd.MultiIndex.from_arrays([pd.Index([], dtype=object), pd.Index([], dtype=object)], names=['timestamp', 'id'])
    return pd.Series([], index=index, dtype=float)
