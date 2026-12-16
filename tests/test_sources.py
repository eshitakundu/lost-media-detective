import httpx
import pytest

from src import sources
from src.schemas import SearchError, SearchHit
from src.sources import (
    USER_AGENT,
    CombinedSearch,
    TavilySearch,
    WikipediaSearch,
    _shorten,
    default_search,
)

RESULTS = {
    "query": {
        "search": [
            {
                "pageid": 2,
                "snippet": 'loves <span class="searchmatch">rusty</span> spoons &amp; taps',
            },
            {"pageid": 3, "snippet": "may refer to"},
            {"pageid": 1, "snippet": ""},
        ]
    }
}


def page(page_id, title, **extra):
    url = f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}"
    return {"pageid": page_id, "title": title, "canonicalurl": url, **extra}


PAGES = {
    "query": {
        "pages": [
            page(1, "Spoon", extract="word " * 300),
            page(2, "Salad Fingers", extract="A web series."),
            page(3, "Fingers", pageprops={"disambiguation": ""}),
        ]
    }
}


def wikipedia(*responses):
    """A WikipediaSearch that gets these responses in order, and the requests it made."""
    queue, requests = list(responses), []

    def handle(request):
        requests.append(request)
        return queue.pop(0)

    client = httpx.Client(transport=httpx.MockTransport(handle))
    return WikipediaSearch(client), requests


def ok(data):
    return httpx.Response(200, json=data)


@pytest.fixture
def waits(monkeypatch):
    seconds = []
    monkeypatch.setattr(sources.time, "sleep", seconds.append)
    return seconds


class Fake:
    def __init__(self, result):
        self.result = result

    def search(self, query, **_):
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def hit(url, page_id=None):
    return SearchHit(title=url, url=url, query="q", source="test", page_id=page_id)


def test_wikipedia_hits_keep_search_order_and_drop_disambiguation():
    search, requests = wikipedia(ok(RESULTS), ok(PAGES))
    hits = search.search("rusty spoons")

    assert [h.title for h in hits] == ["Salad Fingers", "Spoon"]
    assert hits[0].snippet == "A web series. ... loves rusty spoons & taps"
    assert hits[0].url == "https://en.wikipedia.org/wiki/Salad_Fingers"
    assert (hits[0].page_id, hits[0].source, hits[0].query) == (2, "wikipedia", "rusty spoons")
    assert len(hits[1].snippet) <= 700
    for request in requests:
        assert request.headers["User-Agent"] == USER_AGENT
        assert request.url.params["maxlag"] == "5"


def test_wikipedia_follows_continuation():
    first = {"query": {"pages": [page(2, "Salad Fingers")]}, "continue": {"excontinue": 1}}
    second = {"query": {"pages": [page(2, "Salad Fingers", extract="Late intro.")]}}
    search, requests = wikipedia(ok(RESULTS), ok(first), ok(second))

    assert search.search("spoons")[0].snippet.startswith("Late intro.")
    assert requests[2].url.params["excontinue"] == "1"


def test_no_results_is_not_an_error():
    search, requests = wikipedia(ok({"batchcomplete": True, "query": {"search": []}}))
    assert search.search("zzzz") == []
    assert search.search("  ") == []
    assert len(requests) == 1


def test_retries_on_429_and_maxlag(waits):
    search, _ = wikipedia(
        httpx.Response(429, headers={"Retry-After": "3"}),
        httpx.Response(200, headers={"Retry-After": "5"}, json={"error": {"code": "maxlag"}}),
        ok(RESULTS),
        ok(PAGES),
    )
    assert len(search.search("spoons")) == 2
    assert waits == [3, 5]


def test_never_retries_sooner_than_asked(waits):
    search, requests = wikipedia(httpx.Response(429, headers={"Retry-After": "99"}))
    with pytest.raises(SearchError, match="429"):
        search.search("spoons")
    assert (len(requests), waits) == (1, [])


def test_gives_up_after_two_retries(waits):
    search, requests = wikipedia(*[httpx.Response(503) for _ in range(3)])
    with pytest.raises(SearchError, match="503"):
        search.search("spoons")
    assert len(requests) == 3


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(403, text="blocked"),
        httpx.Response(200, text="not json"),
        httpx.Response(200, json={"error": {"code": "bad", "info": "Bad search"}}),
    ],
)
def test_other_failures_are_not_retried(response, waits):
    search, requests = wikipedia(response)
    with pytest.raises(SearchError):
        search.search("spoons")
    assert len(requests) == 1 and not waits


def test_network_failure_is_a_search_error():
    def fail(request):
        raise httpx.ConnectError("offline")

    with pytest.raises(SearchError, match="offline"):
        WikipediaSearch(httpx.Client(transport=httpx.MockTransport(fail))).search("spoons")


def test_long_queries_are_cut_between_words():
    short = _shorten(" OR ".join(["lighthouse"] * 50))
    assert len(short) <= 300
    assert short.endswith("OR lighthouse")


def test_tavily_maps_results_and_errors():
    result = {"title": "T", "url": "https://example.com", "content": "text", "score": 0.5}
    [found] = TavilySearch(Fake({"results": [result]})).search("q")
    assert (found.url, found.snippet, found.source) == ("https://example.com", "text", "web")

    with pytest.raises(SearchError, match="quota"):
        TavilySearch(Fake(RuntimeError("quota"))).search("q")


def test_tavily_is_only_used_with_a_key(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    assert isinstance(default_search(), WikipediaSearch)
    with pytest.raises(SearchError):
        TavilySearch()

    monkeypatch.setenv("TAVILY_API_KEY", "test")
    assert [type(p) for p in default_search().providers] == [WikipediaSearch, TavilySearch]


def test_combined_search_merges_and_survives_partial_failure():
    down = Fake(SearchError("down"))
    merged = CombinedSearch([Fake([hit("a", 1), hit("b")]), Fake([hit("b"), hit("a")])]).search("q")
    assert sorted(h.url for h in merged) == ["a", "b"]
    assert [h.url for h in CombinedSearch([down, Fake([hit("a")])]).search("q")] == ["a"]
    assert CombinedSearch([down, Fake([])]).search("q") == []


def test_combined_search_raises_when_all_fail():
    with pytest.raises(SearchError, match="one; two"):
        CombinedSearch([Fake(SearchError("one")), Fake(SearchError("two"))]).search("q")
