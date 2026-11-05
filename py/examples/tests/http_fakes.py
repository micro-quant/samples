"""A fake of the web for the Link Bricks' tests: requests.get and requests.post answered from
handlers by URL, with every request recorded. No test reaches the network."""
import json
from unittest.mock import patch
from urllib.parse import parse_qsl, urlencode, urlparse

# The request headers a browser sends cross-origin without asking the server first (the Fetch
# standard's CORS-safelisted request headers), and those it sets itself, which a page can't
SAFELISTED = {'accept', 'accept-language', 'content-language'}
SET_BY_BROWSER = {'user-agent', 'accept-encoding', 'connection'}


class Response:
    '''A minimal requests.Response.'''

    def __init__(self, payload=None, status_code=200, text=None, content=None, headers=None):
        if content is not None:
            self.content = content
            self.text = content.decode('latin-1')
        else:
            self.text = json.dumps(payload) if text is None else text
            self.content = self.text.encode()
        self.status_code = status_code
        self.headers = headers or {}


class Request:
    def __init__(self, method, url, params, headers, body, data):
        self.method, self.url, self.headers, self.body, self.data = method, url, headers or {}, body, data
        parsed = urlparse(url)
        self.path = parsed.scheme + '://' + parsed.netloc + parsed.path
        self.params = dict(parse_qsl(parsed.query))
        if isinstance(params, dict):
            self.params.update({k: str(v) for k, v in params.items()})
        elif params:
            self.params.update({k: str(v) for k, v in params})
        self.param_list = list(params.items()) if isinstance(params, dict) else list(params or [])

    def full_url(self):
        return self.path + ('?' + urlencode(self.params) if self.params else '')


class FakeWeb:
    '''Answers requests by the first handler whose prefix starts the URL: handlers map a prefix to
    a Response, or a function of the Request that returns one. A URL no handler takes fails the
    test.'''

    def __init__(self, handlers):
        self.handlers = handlers
        self.requests = []

    def _answer(self, method, url, params=None, headers=None, json=None, data=None, **_):
        request = Request(method, url, params, headers, json, data)
        self.requests.append(request)
        for prefix, handler in self.handlers.items():
            if request.full_url().startswith(prefix) or request.path.startswith(prefix):
                return handler(request) if callable(handler) else handler
        raise AssertionError(f'No fake answers {method} {request.full_url()}')

    def get(self, url, params=None, headers=None, **kwargs):
        return self._answer('GET', url, params, headers, **kwargs)

    def post(self, url, params=None, headers=None, json=None, data=None, **kwargs):
        return self._answer('POST', url, params, headers, json=json, data=data, **kwargs)

    def __enter__(self):
        self._patches = [patch('requests.get', self.get), patch('requests.post', self.post), patch('time.sleep')]
        for p in self._patches:
            p.start()
        return self

    def __exit__(self, *exc):
        for p in reversed(self._patches):
            p.stop()


def preflighted(request):
    '''The headers of request that would make a browser ask the server first (a CORS preflight).'''
    return sorted(k for k in request.headers if k.lower() not in SAFELISTED | SET_BY_BROWSER)


def clear_caches(*clients):
    for client in clients:
        if client.cache is not None:
            client.cache.clear()
