# RepoMarket

Describe the software you need in plain language; get a ranked shortlist of projects that fit.

```sh
repomarket "minimal IDE"
uv run uvicorn repomarket.api:app
```

## Features

- DeepSeek V4.1 Flash (OpenCode Go) researches the request with web search, GitHub search, page fetches, and READMEs, then judges intent fit.
- Web search rotates across Exa, Firecrawl, Parallel, Tavily, and TinyFish; works without keys.
- GitHub stars, license, maintenance, and latest release are verified through the GitHub API.
- Score = 80% intent fit + 20% GitHub popularity; closed source ×0.70, payment required ×0.60.
- Up to 10 results, fewer when fewer match; free and open-source software preferred.
- Archived projects and projects without a push in 730 days are rejected unless `--include-inactive` (API: `include_inactive`) is set.
- HTTP API: `POST /search` with `{"query": "...", "include_inactive": false}` streams Server-Sent Events: `progress` (string), then `result` (`assumptions`, `entries`) or `error` (string).

## Install

Requires Python 3.13 and uv.

```sh
uv tool install git+https://github.com/MoguchiyDuh/repomarket
```

## Configuration

| Variable | Purpose |
| --- | --- |
| `OPENCODE_API_KEY` | Required. OpenCode Go key. |
| `GITHUB_TOKEN` | Optional. Raises GitHub rate limits and query budget. Falls back to `gh auth token` when the GitHub CLI is logged in. |
| `EXA_API_KEY`, `FIRECRAWL_API_KEY`, `PARALLEL_API_KEY`, `TAVILY_API_KEY`, `TINYFISH_API_KEY` | Optional provider keys. |
| `REPOMARKET_*` | Overrides for any field in `src/repomarket/settings.py`, e.g. `REPOMARKET_MAX_RESULTS=5`. |

## Quirks

- The API keeps running a search after the client disconnects.
- Provider choice is sticky across runs; rate-limited or out-of-quota providers cool down. State lives in `$XDG_STATE_HOME/repomarket/websearch.json`. A corrupt state file stops the command instead of being reset.
- Without a GitHub token, GitHub allows 60 API calls per hour per IP; heavy use hits the limit and the run fails at verification rather than showing unverified data.
