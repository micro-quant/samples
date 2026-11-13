import hashlib

import pandas

UNIT_MULT=1/10e18
START_MULT=UNIT_MULT*1000
DRIFT_MULT=UNIT_MULT/100/3
VOL_MULT=DRIFT_MULT*5


def stable_hash(value) -> int:
    '''Signed 64-bit hash of str(value), the same in every process.

    Python's hash() of a str or a timestamp changes with every process (PYTHONHASHSEED),
    so the mock feeds use this instead.
    '''
    digest = hashlib.blake2b(str(value).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big", signed=True)


def time_key(t) -> str:
    '''A text key for a timestamp: naive timestamps as they are, tz-aware ones in UTC.'''
    try:
        ts = pandas.Timestamp(t)
    except (TypeError, ValueError):
        return str(t)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts.isoformat()


def prts(times, s):
    drift = stable_hash(str(s))*DRIFT_MULT
    vol = abs(stable_hash(str(s)+"vol"))*VOL_MULT
    start = abs(stable_hash(str(s)+"start"))*START_MULT
    v = start
    values = []
    for t in times:
        err = stable_hash(time_key(t))*UNIT_MULT
        v = prnumber(v, drift, vol, err)
        values.append(v)
    return values


def prhloc(times, s):
    drift = stable_hash(str(s))*DRIFT_MULT
    vol = abs(stable_hash(str(s)+"vol"))*VOL_MULT
    start = abs(stable_hash(str(s)+"start"))*START_MULT
    oc = stable_hash(str(s)+"oc")*DRIFT_MULT/2
    hl = stable_hash(str(s)+"hl")*VOL_MULT/2
    c = start
    values = []
    for t in times:
        key = time_key(t)
        errc = stable_hash(key)*UNIT_MULT
        erro = stable_hash(key + "c")*UNIT_MULT
        errh = stable_hash(key + "h")*UNIT_MULT
        errl = stable_hash(key + "l")*UNIT_MULT
        c = prnumber(c, drift, vol, errc)
        o = c*(1+oc*erro)
        h = max(o, c)*(1+abs(hl*errh))
        l = min(o, c)*(1-abs(hl*errl))
        values.append([h,l,o,c])
    return values


def prnumber(previous:float, drift:float, vol:float, err:float):
    return previous*(1 + drift + vol*err)
