from typing import TypedDict, List
import pandas as pd
import requests
from io import StringIO
import itertools

TIMEOUT_SECONDS = 60

# Each survey's series ids are its prefix followed by one code from each section, in order.
# "series" lists the ids BLS publishes; most combinations of codes don't exist.
series_id_config = {
    "National Employment, Hours, and Earnings": {
        "prefix":"CE",
        "sections":["Seasonal Adjustment Codes", "Industry Codes", "Data Type Codes"],
        "series": "https://download.bls.gov/pub/time.series/ce/ce.series"
    },
    "Job Openings and Labor Turnover Survey":{
        "prefix":"JT",
        "sections":["Seasonal Adjustment Codes", "Industry", "State", "Area", "Size Class", "Data Element Codes", "Rate/Level Codes"],
        "series": "https://download.bls.gov/pub/time.series/jt/jt.series"
    },
}

series_id_parts = {
  "Seasonal Adjustment Codes": {
    "url": "https://download.bls.gov/pub/time.series/ce/ce.seasonal",
    "code": "seasonal_code",
    "name": "seasonal_text"
  },
  "Super Sector Codes": {
    "url": "https://download.bls.gov/pub/time.series/ce/ce.supersector",
    "code": "supersector_code",
    "name": "supersector_name"
  },
  "Industry Codes": {
    "url": "https://download.bls.gov/pub/time.series/ce/ce.industry",
    "code": "industry_code",
    "name": "industry_name"
  },
  "Data Type Codes": {
    "url": "https://download.bls.gov/pub/time.series/ce/ce.datatype",
    "code": "data_type_code",
    "name": "data_type_text"
  },
  "Industry": {
    "url": "https://download.bls.gov/pub/time.series/jt/jt.industry",
    "code": "industry_code",
    "name": "industry_text"
  },
  "State": {
    "url": "https://download.bls.gov/pub/time.series/jt/jt.state",
    "code": "state_code",
    "name": "state_text"
  },
  "Area": {
    "url": "https://download.bls.gov/pub/time.series/jt/jt.area",
    "code": "area_code",
    "name": "area_text"
  },
  "Size Class": {
    "url": "https://download.bls.gov/pub/time.series/jt/jt.sizeclass",
    "code": "sizeclass_code",
    "name": "sizeclass_text"
  },
  "Data Element Codes": {
    "url": "https://download.bls.gov/pub/time.series/jt/jt.dataelement",
    "code": "dataelement_code",
    "name": "dataelement_text"
  },
  "Rate/Level Codes": {
    "url": "https://download.bls.gov/pub/time.series/jt/jt.ratelevel",
    "code": "ratelevel_code",
    "name": "ratelevel_text"
  }
}

# Caches, filled on first use and kept for the life of the worker
series_id_part_dfs = {}     # section name -> lookup DataFrame
published_series_ids = {}   # survey name -> set of the ids BLS publishes
all_ids_and_names = {}      # "ids", "names" -> lists for every published series

headers = {
  "User-Agent": "microQuant examples (bls series lookup)"
}


def download_table(label, url):
    '''Downloads a tab-separated BLS file as a DataFrame of strings, raising a clear error on failure.'''
    try:
        response = requests.get(url, headers=headers, timeout=TIMEOUT_SECONDS)
    except requests.RequestException as err:
        raise RuntimeError(f"Could not download the BLS file for '{label}' ({url}): {err}") from err
    if response.status_code != 200:
        raise RuntimeError(f"The BLS file for '{label}' ({url}) returned HTTP {response.status_code} {response.reason or ''}".rstrip())
    df = pd.read_csv(StringIO(response.text), sep="\t", dtype=str)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def get_section(section):
    '''Returns (codes, names) of one section's lookup file, downloading it once.'''
    if section not in series_id_part_dfs:
        series_id_part_dfs[section] = download_table(section, series_id_parts[section]["url"])
    df = series_id_part_dfs[section]
    code_col, name_col = series_id_parts[section]["code"], series_id_parts[section]["name"]
    missing = [c for c in (code_col, name_col) if c not in df.columns]
    if missing:
        raise RuntimeError(f"The BLS file for '{section}' has no column {', '.join(missing)}")
    df = df.dropna(subset=[code_col])
    return df[code_col].str.strip().to_list(), df[name_col].fillna("").to_list()


def get_published_ids(survey):
    '''Returns the set of series ids BLS publishes for one survey, downloading the list once.'''
    if survey not in published_series_ids:
        df = download_table(f"{survey} series", series_id_config[survey]["series"])
        published_series_ids[survey] = set(df.iloc[:, 0].dropna().str.strip())  # the first column is series_id
    return published_series_ids[survey]


def get_bls_ids():
    '''Returns (ids, names) of every series that BLS publishes for the surveys in series_id_config.

    A name is the survey followed by the name of each code, separated by " | ".
    '''
    if not all_ids_and_names:
        all_ids = []
        all_names = []
        for series_id_name, config in series_id_config.items():
            published = get_published_ids(series_id_name)
            # Prefixes of the published ids, to drop combinations of codes early
            prefixes = {id[:i] for id in published for i in range(len(id) + 1)}
            series_ids = [config['prefix']]
            series_id_names = [series_id_name]
            for section in config['sections']:
                codes, names = get_section(section)
                pairs = [(a + b, an + " | " + bn)
                         for (a, an), (b, bn) in itertools.product(zip(series_ids, series_id_names), zip(codes, names))
                         if a + b in prefixes]
                series_ids = [p[0] for p in pairs]
                series_id_names = [p[1] for p in pairs]
            for id, name in zip(series_ids, series_id_names):
                if id in published:
                    all_ids.append(id)
                    all_names.append(name)
        all_ids_and_names["ids"] = all_ids
        all_ids_and_names["names"] = all_names
    return all_ids_and_names["ids"], all_ids_and_names["names"]


def get_bls_id_by_name(name):
    '''Returns the series id for a name that handle returns, downloading only that survey's lookup files.'''
    parts = name.split(" | ")
    config = series_id_config.get(parts[0])
    if config is None:
        surveys = "', '".join(series_id_config)
        raise ValueError(f"Unknown BLS series name '{name}': it must start with '{surveys}'")
    sections = config['sections']
    if len(parts) != len(sections) + 1:
        raise ValueError(f"Unknown BLS series name '{name}': it must have {len(sections) + 1} parts separated by ' | ' "
                         f"({parts[0]} | {' | '.join(sections)})")
    id = config['prefix']
    for section, part in zip(sections, parts[1:]):
        codes, names = get_section(section)
        code_by_name = dict(zip(names, codes))
        if part not in code_by_name:
            raise ValueError(f"Unknown BLS series name '{name}': '{part}' is not in '{section}'")
        id += code_by_name[part]
    return id


class BlsIds(TypedDict):
    ids: List[str]
    names: List[str]


def handle(search: str) -> BlsIds:
    '''
    returns an object containing the list of ids and the list of names of the first 500 ids and names found based on the search filter

    search: text to look for, ignoring case, in the series names and ids; empty matches every series.
    Covers the series that BLS publishes for National Employment, Hours, and Earnings (CE) and
    for the Job Openings and Labor Turnover Survey (JT). A name is the survey followed by the
    name of each part of the id, separated by " | "; bls.bls_ts_from_name accepts it.
    The lookup files are downloaded from download.bls.gov on first use, then kept in memory.
    '''
    all_ids, all_names = get_bls_ids()

    # filter values
    filtered_names = []
    filtered_ids = []
    for i, name in enumerate(all_names):
        series_id = all_ids[i]
        if len(filtered_names) == 500:
            break
        if search.lower() in name.lower() or search.lower() in series_id.lower():
            filtered_names.append(name)
            filtered_ids.append(series_id)
    return {"ids":filtered_ids, "names":filtered_names}


input_fixtures = dict(search="job openings")


def get_bls_ids_by_name():
    ids, names = get_bls_ids()
    return dict(zip(names, ids))

def get_bls_names_by_id():
    ids, names = get_bls_ids()
    return dict(zip(ids, names))

brick_kind = 'link'
