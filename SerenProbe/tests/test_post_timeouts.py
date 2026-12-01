"""live_eval.post gives each kind of request its own budget.

A /search fan-out can take minutes on a cold cross-store corpus; a draft submit or
review lands up to 48 long-term operations in one call (both Vellmarch slices died
in seeding on the nuc at the 30 s every other write gets, 20 Oct 2026); a plain
write stays tight.
"""
import pytest

from seren_probe.runtime import live_eval
from seren_probe.runtime.write_guard import allow_targets, clear_targets

URL = "http://127.0.0.1:7620"


@pytest.fixture
def owned():
    allow_targets([URL])
    yield
    clear_targets()


class _Reply:
    content = b"{}"

    def raise_for_status(self):
        pass

    def json(self):
        return {}


@pytest.mark.parametrize("path,kind", [
    ("/search", "search"),
    ("/drafts", "draft"),
    ("/drafts/0123abcd/review", "draft"),
    ("/fact", "write"),
    ("/short", "write"),
])
def test_each_kind_of_request_gets_its_own_timeout(owned, monkeypatch, path, kind):
    seen = {}

    def fake_post(url, json, timeout):
        seen["timeout"] = timeout
        return _Reply()
    monkeypatch.setattr(live_eval.httpx, "post", fake_post)
    live_eval.post(URL, path, {})
    want = {"search": live_eval._SEARCH_TIMEOUT, "draft": live_eval._DRAFT_TIMEOUT, "write": live_eval._WRITE_TIMEOUT}[kind]
    assert seen["timeout"] == want


def test_the_slow_budgets_are_slower_than_a_plain_write():
    assert live_eval._DRAFT_TIMEOUT > live_eval._WRITE_TIMEOUT
    assert live_eval._SEARCH_TIMEOUT > live_eval._WRITE_TIMEOUT


def test_a_plain_write_and_read_stay_tight_by_default():
    assert live_eval._WRITE_TIMEOUT == 30.0 and live_eval._READ_TIMEOUT == 30.0


@pytest.mark.parametrize("path,setting", [
    ("/fact", "SEREN_PROBE_WRITE_TIMEOUT"),
    ("/search", "SEREN_PROBE_SEARCH_TIMEOUT"),
    ("/drafts", "SEREN_PROBE_DRAFT_TIMEOUT"),
])
def test_a_timed_out_write_names_the_call_and_the_setting(owned, monkeypatch, path, setting):
    def slow(url, json, timeout):
        raise live_eval.httpx.ReadTimeout("timed out")
    monkeypatch.setattr(live_eval.httpx, "post", slow)
    with pytest.raises(live_eval.httpx.TimeoutException) as got:
        live_eval.post(URL, path, {})
    assert f"POST {URL}{path} timed out after" in str(got.value) and setting in str(got.value)


def test_a_timed_out_read_names_the_call_and_the_setting(monkeypatch):
    def slow(url, timeout):
        raise live_eval.httpx.ConnectTimeout("timed out")
    monkeypatch.setattr(live_eval.httpx, "get", slow)
    with pytest.raises(live_eval.httpx.TimeoutException) as got:
        live_eval.get(URL, "/health")
    assert f"GET {URL}/health timed out after 30 s" in str(got.value) and "SEREN_PROBE_READ_TIMEOUT" in str(got.value)
