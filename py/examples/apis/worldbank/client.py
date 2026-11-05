import logging
from urllib.parse import quote

import numpy as np
import pandas as pd

from examples.apis.series import from_records, period_start
from examples.utils import web
from examples.utils.frames import encodable

log = logging.getLogger(__name__)

# The World Bank's Indicators API (v2): no account or key, and any site may read it. Its data is
# under CC BY 4.0. Its JSON-stat format gives many countries' years in a few bytes each.
BASE_URL = 'https://api.worldbank.org/v2'
PER_PAGE = 1000
MAX_PAGES = 30
WDI = 2  # the source id of the World Development Indicators

_web = web.Client('The World Bank', BASE_URL, ttl=3600)


def _pages(path, what, params=None):
    '''Every item the API pages through for path, up to MAX_PAGES pages.'''
    items, page = [], 1
    while True:
        payload = _web.get_json(path, what, params={**(params or {}), 'format': 'json', 'per_page': PER_PAGE, 'page': page})
        if isinstance(payload, list) and payload and isinstance(payload[0], dict) and payload[0].get('message'):
            messages = payload[0]['message']
            text = '; '.join(m.get('value', '') for m in messages if isinstance(m, dict)) or str(messages)
            raise LookupError(f'The World Bank has no {what}: {text}')
        if not isinstance(payload, list) or len(payload) < 2 or not payload[1]:
            return items
        items += payload[1]
        if page >= int(payload[0].get('pages') or 1) or page >= MAX_PAGES:
            return items
        page += 1


def indicator_ts(indicator, countries, start_year, end_year) -> pd.Series:
    indicator = (indicator or '').strip()
    if not indicator:
        raise ValueError('Give an indicator, such as NY.GDP.MKTP.CD; the indicators brick finds them.')
    codes = [c.strip().upper() for c in countries or [] if c and c.strip()]
    if not codes:
        raise ValueError('Give at least one country or region code, such as US, USA or EUU.')
    if start_year > end_year:
        raise ValueError(f'start_year {start_year} is after end_year {end_year}.')
    items = _pages(f"/country/{';'.join(quote(c) for c in codes)}/indicator/{quote(indicator)}",
                   f'values of {indicator} for {", ".join(codes)}', {'date': f'{int(start_year)}:{int(end_year)}'})
    given = set(codes)

    def code(item):
        # The code as it was given: an ISO 2 or 3 letter code, or a region's
        found = [c for c in (item.get('countryiso3code'), (item.get('country') or {}).get('id')) if c]
        return next((c for c in found if c.upper() in given), found[0] if found else '')

    records = [(period_start(i['date']), code(i), None if i.get('value') is None else float(i['value'])) for i in items]
    return from_records(records, f'The World Bank has no values of {indicator} for {", ".join(codes)} from {start_year} '
                                 f'to {end_year}.')


def indicators(search='') -> pd.DataFrame:
    items = _pages(f'/source/{WDI}/indicator', 'the World Development Indicators')
    rows = [{'indicator': i.get('id'), 'name': i.get('name'), 'unit': i.get('unit') or '',
             'source_note': (i.get('sourceNote') or '')[:500],
             'topics': ', '.join(t.get('value', '').strip() for t in i.get('topics') or [] if isinstance(t, dict))}
            for i in items]
    df = pd.DataFrame(rows, columns=['indicator', 'name', 'unit', 'source_note', 'topics'])
    words = (search or '').lower().split()
    if words:
        text = (df['indicator'].fillna('') + ' ' + df['name'].fillna('')).str.lower()
        df = df[[all(w in t for w in words) for t in text]]
    return encodable(df.set_index('indicator').sort_index())


def countries(include_aggregates=False) -> pd.DataFrame:
    items = _pages('/country', 'the list of countries')
    rows = []
    for i in items:
        region = (i.get('region') or {}).get('value', '').strip()
        if not include_aggregates and region == 'Aggregates':
            continue
        rows.append({'code': i.get('id'), 'iso2': i.get('iso2Code'), 'name': i.get('name'), 'region': region,
                     'income_level': (i.get('incomeLevel') or {}).get('value', '').strip(),
                     'capital': i.get('capitalCity') or '',
                     'latitude': float(i['latitude']) if i.get('latitude') else float('nan'),
                     'longitude': float(i['longitude']) if i.get('longitude') else float('nan')})
    df = pd.DataFrame(rows, columns=['code', 'iso2', 'name', 'region', 'income_level', 'capital', 'latitude', 'longitude'])
    return encodable(df.set_index('code').sort_index())


def panel(indicators, start_year, end_year, include_aggregates=False) -> pd.DataFrame:
    codes = list(dict.fromkeys(i.strip() for i in indicators or [] if i and i.strip()))
    if not codes:
        raise ValueError('Give at least one indicator, such as SP.DYN.LE00.IN; the indicators brick finds them.')
    if start_year > end_year:
        raise ValueError(f'start_year {start_year} is after end_year {end_year}.')
    what = f'values of {", ".join(codes)} from {start_year} to {end_year}'
    payload = _web.get_json(f"/country/all/indicator/{';'.join(quote(c) for c in codes)}", what,
                            params={'source': WDI, 'format': 'jsonstat', 'date': f'{int(start_year)}:{int(end_year)}'})
    values = _jsonstat(payload, what)
    found = countries(include_aggregates)
    values = values[values['country'].isin(found.index)]
    if values.empty:
        raise LookupError(f'The World Bank has no {what}.')
    table = values.pivot_table(index=['country', 'year'], columns='indicator', values='value', aggfunc='last')
    table = table.reindex(columns=[c for c in codes if c in table.columns]).reset_index()
    table.columns.name = None
    info = found[['name', 'region', 'income_level']]
    table = table.join(info, on='country')
    table = table[['country', 'name', 'region', 'income_level', 'year'] + [c for c in codes if c in table.columns]]
    return encodable(table.sort_values(['country', 'year'], kind='stable').reset_index(drop=True))


def _jsonstat(payload, what) -> pd.DataFrame:
    '''The values of a JSON-stat answer of the API as rows of country, indicator, year and value.'''
    if isinstance(payload, list) and payload and isinstance(payload[0], dict) and payload[0].get('message'):
        messages = payload[0]['message']
        raise LookupError(f"The World Bank has no {what}: {'; '.join(m.get('value', '') for m in messages if isinstance(m, dict))}")
    try:
        data = next(iter(payload.values()))
        dims = data['dimension']
        ids, sizes = dims['id'], dims['size']
        roles = dims.get('role') or {}
        geo, metric, time = (roles.get(r, [n])[0] for r, n in (('geo', 'country'), ('metric', 'series'), ('time', 'year')))
        labels = {name: sorted(dims[name]['category']['index'], key=dims[name]['category']['index'].get) for name in ids}
        values = data['value']
    except (AttributeError, KeyError, StopIteration, TypeError) as err:
        raise ValueError(f"The World Bank's answer for {what} isn't the JSON-stat it was: {err}") from err
    if isinstance(values, dict):
        values = [values.get(str(i)) for i in range(int(np.prod(sizes)))]
    index = pd.MultiIndex.from_product([labels[name] for name in ids], names=ids)
    s = pd.Series(pd.to_numeric(pd.Series(values, dtype=object), errors='coerce').to_numpy(float), index=index).dropna()
    rows = s.reset_index()
    rows.columns = list(ids) + ['value']
    return pd.DataFrame({'country': rows[geo].astype(str), 'indicator': rows[metric].astype(str),
                         'year': rows[time].astype(int), 'value': rows['value']})
