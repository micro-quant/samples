import io
import os
from urllib.parse import urlparse

import pandas as pd
import requests

# The sample CSV files that ship with the examples package
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data")
TIMEOUT_SECONDS = 30  # per download
# What pandas decompresses when it opens a URL with one of these endings itself
COMPRESSIONS = {".gz": "gzip", ".bz2": "bz2", ".xz": "xz", ".zip": "zip", ".zst": "zstd"}

def handle(csv_location: str) -> pd.DataFrame:
    '''
    Reads a CSV file into a DataFrame, with a 0-based row index and the file's header as
    column names.

    :param csv_location: Either the file name of a sample file that ships with the examples
        package, or an http(s) URL. The sample files, described in the examples README, are:
        - positions.csv and position_timeseries.csv: made-up positions of funds and managers;
        - ecb_euro_rates_monthly.csv: the European Central Bank's euro reference rates for ten
          currencies, in units per euro, on the last day of each month from January 1999;
        - co2_mauna_loa_monthly.csv: NOAA's monthly mean CO2 at Mauna Loa in ppm, with its
          deseasonalized value, from March 1958;
        - football_premier_league_2023_24.csv: the 380 results of the 2023/24 Premier League,
          from openfootball (CC0), for the sports bricks;
        - health_daily.csv: a made-up year of a fitness tracker's days (steps, sleep, resting
          heart rate and workouts) in 2025, for the health bricks.
        Other local paths are refused: bricks run in an empty working folder on a shared
        worker, so the packaged samples are the only local files they can usefully read. A URL
        is downloaded with requests, which also works in a browser when its host allows
        cross-origin reads; a name ending in .gz, .bz2, .xz, .zip or .zst is decompressed.
    :return: The file's contents as a DataFrame.
    '''
    url = urlparse(csv_location)
    if url.scheme.lower() in ("http", "https"):
        return pd.read_csv(io.BytesIO(_download(csv_location)),
                           compression=COMPRESSIONS.get(os.path.splitext(url.path)[1].lower()))

    if not csv_location or csv_location in (".", "..") or "/" in csv_location or "\\" in csv_location:
        raise ValueError(
            f"read_csv: {csv_location!r} is neither an http(s) URL nor the name of a sample "
            f"file; the sample files are {_sample_files()}")
    path = os.path.join(DATA_DIR, csv_location)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"read_csv: no sample file named {csv_location!r}; the sample files are {_sample_files()}")
    return pd.read_csv(path)

def _download(url):
    '''The body of url. Raises RuntimeError when it can't be fetched.'''
    try:
        response = requests.get(url, timeout=TIMEOUT_SECONDS)
    except requests.RequestException as err:
        raise RuntimeError(f"read_csv: {url} could not be reached: {err}") from err
    if response.status_code != 200:
        raise RuntimeError(f"read_csv: {url} returned HTTP {response.status_code}: {response.text[:300]}")
    return response.content

def _sample_files():
    return sorted(name for name in os.listdir(DATA_DIR) if name.endswith(".csv"))

input_fixtures = {
    "csv_location": "positions.csv"
}
