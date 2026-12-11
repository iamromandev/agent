# web plugin

Fetching pages and searching the web.

- **Tools:** `web_fetch(url)` (asks for approval; "Always" covers that exact URL) and `web_search(query, limit?)` through your own SearXNG (offered only when `AGENT_SEARCH_URL` is set). Both are also given to subagents.
- **Settings:** `AGENT_FETCH_TIMEOUT` (default 15 s), `AGENT_FETCH_MAX_BYTES` (default 2,000,000), `AGENT_SEARCH_URL`.

Distribution `agent-plugin-web`, package `web`, entry point `web.main:plugin`. `{"plugins": {"web": false}}` switches it off.

```
src/web/
├─ main.py                    WebPlugin
├─ tools/fetch.py, search.py  web_fetch, web_search
├─ clients/fetch.py, searx.py the HTTP clients
├─ clients/contract.py, search_contract.py  what the tools need from them
├─ text/html.py               HTML to text
├─ config/settings.py         AGENT_FETCH_*, AGENT_SEARCH_URL
└─ testing.py                 FakeFetcher, FakeSearcher
```

`make web-test`, `make web-check-ci`.
