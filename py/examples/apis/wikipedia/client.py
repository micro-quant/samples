import logging
from datetime import timedelta
from urllib.parse import quote

import pandas as pd

from examples.apis.series import from_records
from examples.utils import web
from examples.utils.frames import encodable

log = logging.getLogger(__name__)

# The Wikimedia Analytics API's pageviews, from July 2015: no account or key, and browsers may call
# it. A browser's own User-Agent identifies the page; elsewhere the client sends the library's.
BASE_URL = 'https://wikimedia.org/api/rest_v1/metrics/pageviews'
FIRST_DAY = '2015-07-01'
GRANULARITIES = ('daily', 'monthly')
AGENTS = ('user', 'all-agents', 'automated', 'spider')

_web = web.Client('Wikimedia', BASE_URL, ttl=3600)


def _project(project):
    project = (project or 'en.wikipedia').strip().lower()
    return project if '.' in project else f'{project}.wikipedia'


def _title(article, project='en.wikipedia'):
    '''An article's title as the API's path takes it: underscores for spaces, and encoded. Wikis
    store titles with a capital first letter, so iPhone is IPhone, except the Wiktionaries, where
    apple and Apple are two entries.'''
    title = (article or '').strip().replace(' ', '_')
    if not title:
        raise ValueError('An article is empty: give titles such as Python (programming language).')
    if not project.endswith('.wiktionary'):
        title = title[0].upper() + title[1:]
    return quote(title, safe='')


def pageviews_ts(articles, start_date, end_date, project='en.wikipedia', granularity='daily', agent='user') -> pd.Series:
    titles = list(dict.fromkeys(a.strip() for a in articles or [] if a and a.strip()))
    if not titles:
        raise ValueError('Give at least one article, such as Python (programming language).')
    if start_date > end_date:
        raise ValueError(f'start_date {start_date} is after end_date {end_date}.')
    if granularity not in GRANULARITIES:
        raise ValueError(f"granularity should be daily or monthly, not {granularity}.")
    if agent not in AGENTS:
        raise ValueError(f"agent should be one of {', '.join(AGENTS)}, not {agent}.")
    project = _project(project)
    # Monthly views are asked for by whole months, from the first of start_date's month
    start = start_date.replace(day=1) if granularity == 'monthly' else start_date
    end = end_date
    records = []
    for article in titles:
        path = (f'/per-article/{project}/all-access/{agent}/{_title(article, project)}/{granularity}/'
                f'{start:%Y%m%d}00/{end:%Y%m%d}00')
        try:
            payload = _web.get_json(path, f'the pageviews of {article} on {project}')
        except web.NotFound:
            continue  # no views in the range, or no such article
        for item in payload.get('items') or []:
            records.append((pd.Timestamp(item['timestamp'][:8], tz='UTC'), article, float(item['views'])))
    return from_records(records, f"Wikimedia has no pageviews of {', '.join(titles)} on {project} from {start_date} to "
                                 f'{end_date}; check the titles, and that the range starts after {FIRST_DAY}.')


def top_articles(day, project='en.wikipedia', count=100) -> pd.DataFrame:
    project = _project(project)
    payload = _web.get_json(f'/top/{project}/all-access/{day:%Y/%m/%d}', f'the most read articles of {project} on {day}')
    items = (payload.get('items') or [{}])[0].get('articles') or []
    rows = [{'rank': a.get('rank'), 'article': (a.get('article') or '').replace('_', ' '), 'views': a.get('views')}
            for a in items[:max(1, int(count))]]
    df = pd.DataFrame(rows, columns=['rank', 'article', 'views'])
    return encodable(df.set_index('rank'))


def yesterday():
    return (pd.Timestamp.now(tz='UTC') - timedelta(days=1)).date()
