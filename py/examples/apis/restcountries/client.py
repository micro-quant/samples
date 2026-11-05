import logging
from urllib.parse import quote

import pandas as pd

from examples.utils import web
from examples.utils.frames import encodable

log = logging.getLogger(__name__)

# REST Countries (v3.1): no account or key, and browsers may call it. It returns at most 10 fields
# a request, and asks for them on a list of every country.
BASE_URL = 'https://restcountries.com/v3.1'
FIELDS = ['name', 'cca2', 'cca3', 'region', 'subregion', 'capital', 'population', 'area', 'latlng', 'currencies']
COLUMNS = ['code', 'iso2', 'name', 'official_name', 'region', 'subregion', 'capital', 'population', 'area_km2',
           'latitude', 'longitude', 'currencies']

_web = web.Client('REST Countries', BASE_URL, ttl=24 * 3600)


def countries(region='', codes=None) -> pd.DataFrame:
    codes = [c.strip().upper() for c in codes or [] if c and c.strip()]
    region = (region or '').strip()
    params = {'fields': ','.join(FIELDS)}
    if codes:
        items = _web.get_json('/alpha', f"the countries {', '.join(codes)}", params={**params, 'codes': ','.join(codes)})
    elif region:
        items = _web.get_json(f'/region/{quote(region.lower(), safe="")}', f'the countries of {region}', params=params)
    else:
        items = _web.get_json('/all', 'the list of countries', params=params)
    rows = []
    for c in items if isinstance(items, list) else [items]:
        if region and codes and (c.get('region') or '').lower() != region.lower():
            continue
        name = c.get('name') or {}
        latlng = c.get('latlng') or [None, None]
        rows.append({'code': c.get('cca3'), 'iso2': c.get('cca2'), 'name': name.get('common'),
                     'official_name': name.get('official'), 'region': c.get('region') or '',
                     'subregion': c.get('subregion') or '', 'capital': ', '.join(c.get('capital') or []),
                     'population': c.get('population'), 'area_km2': c.get('area'),
                     'latitude': latlng[0] if len(latlng) > 1 else None,
                     'longitude': latlng[1] if len(latlng) > 1 else None,
                     'currencies': ', '.join(sorted(c.get('currencies') or {}))})
    if not rows:
        raise LookupError(f"REST Countries has no countries {'with the codes ' + ', '.join(codes) if codes else ''}"
                          f"{' in ' + region if region else ''}.")
    df = pd.DataFrame(rows, columns=COLUMNS)
    df['population'] = pd.to_numeric(df['population'])
    for col in ('area_km2', 'latitude', 'longitude'):
        df[col] = pd.to_numeric(df[col]).astype(float)
    return encodable(df.set_index('code').sort_index())
