import logging
from typing import List
from urllib.parse import quote

import pandas as pd

from examples.apis.series import from_records, period_start
from examples.utils import web
from examples.utils.frames import encodable

log = logging.getLogger(__name__)

# The IMF's DataMapper API, with the World Economic Outlook among its datasets: no account or key.
# Its host hasn't been checked for the cross-origin reads a browser needs, so the single-user app
# leaves these bricks out.
BASE_URL = 'https://www.imf.org/external/datamapper/api/v1'

_web = web.Client('The IMF', BASE_URL, ttl=3600)


def indicator_ts(indicator, countries: List[str], start_year=0, end_year=0) -> pd.Series:
    indicator = (indicator or '').strip().upper()
    if not indicator:
        raise ValueError('Give an indicator, such as NGDP_RPCH; the indicators brick finds them.')
    codes = [c.strip().upper() for c in countries or [] if c and c.strip()]
    if not codes:
        raise ValueError('Give at least one country code, such as USA, or a group, such as EURO.')
    if start_year and end_year and start_year > end_year:
        raise ValueError(f'start_year {start_year} is after end_year {end_year}.')
    params = {}
    if start_year and end_year:
        params['periods'] = ','.join(str(y) for y in range(int(start_year), int(end_year) + 1))
    payload = _web.get_json(f"/{quote(indicator)}/{'/'.join(quote(c) for c in codes)}",
                            f'{indicator} for {", ".join(codes)}', params=params)
    found = ((payload.get('values') or {}).get(indicator) or {})
    records = []
    for code in codes:
        for year, value in (found.get(code) or {}).items():
            year = int(year)
            if (start_year and year < start_year) or (end_year and year > end_year):
                continue
            records.append((period_start(str(year)), code, None if value is None else float(value)))
    return from_records(records, f"The IMF has no values of {indicator} for {', '.join(codes)}: the indicators brick "
                                 'lists the indicators, and each country is its 3-letter ISO code.')


def indicators(search='') -> pd.DataFrame:
    payload = _web.get_json('/indicators', 'the list of indicators')
    rows = [{'indicator': code, 'name': (info or {}).get('label') or '', 'unit': (info or {}).get('unit') or '',
             'dataset': (info or {}).get('dataset') or '', 'source': (info or {}).get('source') or '',
             'description': ((info or {}).get('description') or '')[:500]}
            for code, info in (payload.get('indicators') or {}).items() if code]
    df = pd.DataFrame(rows, columns=['indicator', 'name', 'unit', 'dataset', 'source', 'description'])
    words = (search or '').lower().split()
    if words:
        text = (df['indicator'] + ' ' + df['name']).str.lower()
        df = df[[all(w in t for w in words) for t in text]]
    return encodable(df.set_index('indicator').sort_index())
