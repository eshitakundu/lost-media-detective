from src.baseline import run_baseline
from src.queries import keyword_query, words_from
from src.rank import fuse, label_by_rules
from src.schemas import Clues, SearchHit


def hit(title, snippet="", page_id=None, url=None):
    url = url or f"https://example.com/{title}"
    return SearchHit(
        title=title, url=url, snippet=snippet, query="q", source="test", page_id=page_id
    )


def test_words_from():
    assert words_from("My friend’s PUPPETS, the puppets didn't sing") == [
        "friend",
        "puppets",
        "sing",
    ]
    assert words_from("Amélie हिन्दी фильм") == ["amélie", "हिन्दी", "фильм"]
    assert keyword_query("a thin green man") == "thin OR green OR man"
    assert keyword_query("it was the") == ""


def test_fuse_prefers_pages_found_by_several_searches():
    a, b, c = hit("a", page_id=1), hit("b", page_id=2), hit("c")
    assert [h.title for h in fuse([[a, b], [c, b]])] == ["b", "a", "c"]


def test_fuse_dedupes_by_page_id_then_url():
    wiki = hit("a", page_id=1, url="https://w/a")
    renamed = hit("a2", page_id=1, url="https://w/a2")
    from_web = hit("a3", url="https://w/a")
    assert fuse([[from_web], [wiki, renamed]]) == [from_web]
    assert fuse([]) == []


def test_whole_words_only():
    [candidate] = label_by_rules(
        [hit("Narrative", "rusty spoons!")], Clues(keywords=["rat", "Rusty spoons"])
    )
    assert candidate.matched == ["Rusty spoons"]
    assert candidate.unknown == ["rat"]


def test_labels_keep_search_order():
    hits = [hit("x"), hit("y", "rat"), hit("rat")]
    labelled = label_by_rules(hits, Clues(keywords=["rat"]))
    assert [c.title for c in labelled] == ["x", "y", "rat"]
    assert [c.matched for c in labelled] == [[], ["rat"], ["rat"]]


def test_years():
    clues = Clues(earliest_year=2009, latest_year=2012)
    texts = ["Released in 2011", "From the 2010s", "No date", "Aired 1995 to 1998"]
    labelled = label_by_rules([hit(str(i), text) for i, text in enumerate(texts)], clues)
    assert [bool(c.conflicting) for c in labelled] == [False, False, False, True]
    assert "1995-1998" in labelled[-1].conflicting[0]


def test_baseline_only_returns_what_search_found():
    hits = [hit("b", "spoons"), hit("spoons"), hit("c")]

    class Search:
        def search(self, query):
            self.query = query
            return hits

    search = Search()
    candidates = run_baseline("the rusty spoons", search)
    assert search.query == "rusty OR spoons"
    assert [c.url for c in candidates] == [h.url for h in hits]
    assert candidates == sorted(candidates, key=lambda c: -c.score)
    assert candidates[0].matched == ["spoons"] and candidates[0].unknown == ["rusty"]
