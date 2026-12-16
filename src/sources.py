import html
import os
import re
import time
from threading import Lock

import httpx
from tavily import TavilyClient

from src.rank import fuse
from src.schemas import SearchError, SearchHit, SearchProvider

API_URL = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "LostMediaDetective/0.1 (https://github.com/eshitakundu/lost-media-detective)"
MAX_QUERY = 300
MAX_INTRO = 400
RETRIES = 2
MAX_WAIT = 10

# Wikimedia asks for one request at a time, even if our callers use threads.
_one_at_a_time = Lock()


class WikipediaSearch:
    def __init__(self, client: httpx.Client | None = None, limit: int = 10):
        self.client = client or httpx.Client(timeout=15)
        self.limit = limit

    def search(self, query: str) -> list[SearchHit]:
        text = _shorten(query)
        if not text:
            return []
        data = self._get(list="search", srsearch=text, srlimit=self.limit, srprop="snippet")
        results = data.get("query", {}).get("search", [])
        pages = self._pages([result["pageid"] for result in results])
        hits = []
        for result in results:
            page = pages.get(result["pageid"], {})
            if "canonicalurl" not in page or "disambiguation" in page.get("pageprops", {}):
                continue
            hits.append(
                SearchHit(
                    title=page["title"],
                    url=page["canonicalurl"],
                    snippet=_snippet(page.get("extract", ""), result.get("snippet", "")),
                    query=query,
                    source="wikipedia",
                    page_id=result["pageid"],
                )
            )
        return hits

    def _pages(self, page_ids: list[int]) -> dict[int, dict]:
        """Intro, URL and disambiguation flag for each page."""
        pages: dict[int, dict] = {}
        # The API returns at most 20 intros per request.
        for start in range(0, len(page_ids), 20):
            more: dict | None = {}
            while more is not None:
                data = self._get(
                    prop="extracts|info|pageprops",
                    pageids="|".join(map(str, page_ids[start : start + 20])),
                    exintro=1,
                    explaintext=1,
                    exlimit="max",
                    inprop="url",
                    ppprop="disambiguation",
                    **more,
                )
                for page in data.get("query", {}).get("pages", []):
                    pages.setdefault(page["pageid"], {}).update(page)
                more = data.get("continue")
        return pages

    def _get(self, **params) -> dict:
        params |= {"action": "query", "format": "json", "formatversion": 2, "maxlag": 5}
        with _one_at_a_time:
            for attempt in range(RETRIES + 1):
                try:
                    response = self.client.get(
                        API_URL, params=params, headers={"User-Agent": USER_AGENT}
                    )
                except httpx.HTTPError as error:
                    raise SearchError(f"Could not reach Wikipedia: {error}") from error
                data = _json(response)
                error = data.get("error", {})
                busy = response.status_code == 429 or response.status_code >= 500
                if not busy and error.get("code") != "maxlag":
                    break
                wait = _wait(response, attempt)
                if attempt == RETRIES or wait > MAX_WAIT:
                    break
                time.sleep(wait)
        if response.is_success and data and not error:
            return data
        raise SearchError(
            f"Wikipedia search failed: {error.get('info') or f'HTTP {response.status_code}'}"
        )


class TavilySearch:
    def __init__(self, client: TavilyClient | None = None):
        # Without a key the Tavily client silently switches to a keyless mode.
        if client is None and not os.getenv("TAVILY_API_KEY"):
            raise SearchError("TAVILY_API_KEY is not set")
        self.client = client or TavilyClient()

    def search(self, query: str) -> list[SearchHit]:
        try:
            results = self.client.search(query, max_results=8)["results"]
            return [
                SearchHit(
                    title=result["title"],
                    url=result["url"],
                    snippet=result.get("content") or "",
                    query=query,
                    source="web",
                )
                for result in results
            ]
        # tavily-python has no shared base class for its errors.
        except Exception as error:
            raise SearchError(f"Web search failed: {error}") from error


class CombinedSearch:
    def __init__(self, providers: list[SearchProvider]):
        self.providers = providers

    def search(self, query: str) -> list[SearchHit]:
        results, errors = [], []
        for provider in self.providers:
            try:
                results.append(provider.search(query))
            except SearchError as error:
                errors.append(str(error))
        if errors and not results:
            raise SearchError("; ".join(errors))
        return fuse(results)


def default_search() -> SearchProvider:
    if os.getenv("TAVILY_API_KEY"):
        return CombinedSearch([WikipediaSearch(), TavilySearch()])
    return WikipediaSearch()


def _shorten(query: str) -> str:
    """Wikipedia rejects queries over 300 characters."""
    query = " ".join(query.split())
    if len(query) > MAX_QUERY:
        query = query[: MAX_QUERY + 1].rpartition(" ")[0] or query[:MAX_QUERY]
        query = query.removesuffix(" OR")
    return query


def _snippet(intro: str, highlight: str) -> str:
    intro = " ".join(intro.split())
    if len(intro) > MAX_INTRO:
        intro = intro[:MAX_INTRO].rpartition(" ")[0]
    highlight = " ".join(html.unescape(re.sub(r"<[^>]+>", "", highlight)).split())
    return " ... ".join(part for part in (intro, highlight) if part)


def _json(response: httpx.Response) -> dict:
    try:
        return response.json()
    except ValueError:
        return {}


def _wait(response: httpx.Response, attempt: int) -> int:
    """Never retry sooner than the server asks. Longer waits than MAX_WAIT give up instead."""
    seconds = response.headers.get("Retry-After", "")
    return int(seconds) if seconds.isdecimal() else 2**attempt
