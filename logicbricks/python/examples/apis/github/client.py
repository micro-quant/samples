import logging
import re
from datetime import datetime, timezone
from urllib.parse import quote

import pandas as pd

from examples.utils import web
from examples.utils.frames import encodable

log = logging.getLogger(__name__)

# GitHub's REST API, without a token: no account, and browsers may call it, but GitHub allows 60
# requests an hour from one address, so answers are kept for an hour.
BASE_URL = 'https://api.github.com'
ACCEPT = 'application/vnd.github+json'
PER_PAGE = 100
MAX_PAGES = 5


class _Client(web.Client):
    def error(self, response, what):
        headers = getattr(response, 'headers', None) or {}
        if response.status_code in (403, 429) and headers.get('x-ratelimit-remaining') == '0':
            reset = headers.get('x-ratelimit-reset')
            when = datetime.fromtimestamp(int(reset), tz=timezone.utc).strftime('%H:%M UTC') if reset else 'within an hour'
            return web.HttpError(f"GitHub's limit of {headers.get('x-ratelimit-limit', '60')} requests an hour without a token "
                                 f'was reached while getting {what}; it resets at {when}.', response.status_code)
        return super().error(response, what)


_web = _Client('GitHub', BASE_URL, ttl=3600)
ADDRESS = re.compile(r'^(?:https?://)?(?:www\.)?github\.com(?:/(.*))?$', re.IGNORECASE)


def _pages(path, what, params, count, keep=None):
    '''Up to count items, from as many pages as that takes within MAX_PAGES. With keep, the items
    it keeps: pages are then full, so that fewer requests find count of them.'''
    items, page = [], 1
    per_page = PER_PAGE if keep else min(PER_PAGE, count)
    while len(items) < count and page <= MAX_PAGES:
        batch = _web.get_json(path, what, params={**params, 'per_page': per_page, 'page': page},
                              headers={'Accept': ACCEPT})
        items += [item for item in batch if keep is None or keep(item)]
        if len(batch) < per_page:
            break
        page += 1
    return items[:count]


def _name(text, what, example, parts):
    '''owner (parts=1) or owner/name (parts=2) from itself or from a GitHub address, with or
    without https:// and www., and of any page of the repository, such as its releases, or its
    clone address ending in .git.'''
    text = (text or '').strip()
    address = ADDRESS.match(text)
    if address:
        segments = re.split(r'[?#]', address.group(1) or '', maxsplit=1)[0].strip('/').split('/')[:parts]
        if len(segments) == 2 and segments[1].lower().endswith('.git'):
            segments[1] = segments[1][:-len('.git')]
        text = '/'.join(segments)
    text = text.strip('/')
    if not text:
        raise ValueError(f'Give {what}, such as {example}.')
    return text


def _time(value):
    return pd.Timestamp(value) if value else None


def repos(owner, sort='updated', count=30) -> pd.DataFrame:
    owner = _name(owner, 'a user or an organization', 'pandas-dev', 1)
    if sort not in ('updated', 'pushed', 'created', 'full_name'):
        raise ValueError(f'sort should be updated, pushed, created or full_name, not {sort}.')
    items = _pages(f'/users/{quote(owner, safe="")}/repos', f'the repositories of {owner}',
                   {'sort': sort, 'direction': 'asc' if sort == 'full_name' else 'desc', 'type': 'owner'},
                   max(1, int(count)))
    rows = [{'name': r.get('name'), 'description': r.get('description') or '', 'language': r.get('language') or '',
             'stars': r.get('stargazers_count'), 'forks': r.get('forks_count'), 'open_issues': r.get('open_issues_count'),
             'license': (r.get('license') or {}).get('spdx_id') or '', 'archived': bool(r.get('archived')),
             'fork': bool(r.get('fork')), 'created_at': _time(r.get('created_at')),
             'pushed_at': _time(r.get('pushed_at')), 'url': r.get('html_url')} for r in items]
    df = pd.DataFrame(rows, columns=['name', 'description', 'language', 'stars', 'forks', 'open_issues', 'license',
                                     'archived', 'fork', 'created_at', 'pushed_at', 'url'])
    return encodable(df.set_index('name'))


def releases(repo, count=30, include_prereleases=True) -> pd.DataFrame:
    repo = _name(repo, 'a repository as owner/name', 'pandas-dev/pandas', 2)
    if repo.count('/') != 1:
        raise ValueError(f'Give the repository as owner/name, such as pandas-dev/pandas, not {repo}.')
    owner, name = repo.split('/')
    items = _pages(f'/repos/{quote(owner, safe="")}/{quote(name, safe="")}/releases', f'the releases of {repo}', {},
                   max(1, int(count)), keep=None if include_prereleases else lambda r: not r.get('prerelease'))
    rows = [{'tag': r.get('tag_name'), 'name': r.get('name') or '', 'published_at': _time(r.get('published_at')),
             'prerelease': bool(r.get('prerelease')), 'author': (r.get('author') or {}).get('login') or '',
             'downloads': sum(int(a.get('download_count') or 0) for a in r.get('assets') or []),
             'url': r.get('html_url')}
            for r in items if not r.get('draft')]
    df = pd.DataFrame(rows, columns=['tag', 'name', 'published_at', 'prerelease', 'author', 'downloads', 'url'])
    return encodable(df.set_index('tag'))
