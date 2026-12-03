"""Tests for seren_probe.live_import - copy live Loci/Memory into the container.

Pure logic (mock transports), so no live services needed. The load-bearing test
is the safety invariant: the ONLY verb ever sent to a live URL is GET.

Since 19 Oct 2026 a copy keeps the story: a Loci key's history (each change with its
reason, a forgotten key forgotten again) and Memory's long-term as cores, satellites
and supersessions through an approved draft. The round trips at the bottom run
against the real SerenLoci / SerenMemory apps in-process when they are importable.
"""
import hashlib

import pytest

from seren_probe.runtime import live_import as li

LIVE_LOCI = "http://192.0.2.101:7422"
LIVE_MEM = "http://192.0.2.101:7420"
TGT_LOCI = "http://127.0.0.1:7451"
TGT_MEM = "http://127.0.0.1:7450"

_FACTS = {"facts": [
    {"project": "*", "key": "camelCase", "value": "is life", "why": "readability"},
    {"project": "seren", "key": "port", "value": "6361", "why": None},
    {"project": "*", "key": "", "value": "skip", "why": None},          # no key -> skipped
]}
_SHORT = {"entries": [{"id": "s1", "content": "ground on embedder", "metadata": {"topic": "migration"}}]}
_NEAR = {"entries": [{"id": "n1", "content": "ask about supersede gap",
                      "metadata": {"topic": "loci", "trigger_type": "always"}}]}
_LONG = {"entries": [{"id": "l1", "content": "Smart > Good", "metadata": {"topic": "ethos"}}]}
_LONG_STORY = {"entries": [
    {"id": "c2", "content": "the seat moved to Blackmere", "metadata": {"topic": "seat", "kind": "core", "created_at": 3}},
    {"id": "c1", "content": "the seat is at Grimsgate", "metadata": {"topic": "seat", "kind": "core", "created_at": 1,
                                                                    "superseded_by": "c2"}},
    {"id": "s1", "content": "the fire burned the hall", "metadata": {"topic": "seat", "kind": "satellite",
                                                                     "core_id": "c2", "created_at": 4}},
    {"id": "s9", "content": "a satellite of a purged core", "metadata": {"kind": "satellite", "core_id": "gone"}},
]}
_FACTS_STORY = {"facts": [
    {"id": "f3", "project": "p", "key": "db", "value": "db-03", "why": "now", "created_at": 3,
     "superseded_at": None, "superseded_by": None},
    {"id": "f1", "project": "p", "key": "db", "value": "db-01", "why": "first", "created_at": 1,
     "superseded_at": 2, "superseded_by": "f2", "why_changed": "db-01 lost its disk"},
    {"id": "f2", "project": "p", "key": "db", "value": "db-02", "why": None, "created_at": 2,
     "superseded_at": 3, "superseded_by": "f3"},
    {"id": "g1", "project": "p", "key": "old", "value": "gone", "why": None, "created_at": 1,
     "superseded_at": 5, "superseded_by": None, "why_changed": "nobody uses it"},
]}
# p/host forgotten at 2, then p/addr's value moved into it at 3 and changed there at 4:
# by key the move would land on a live p/host; by the clock p/host is free.
_FACTS_MOVED = {"facts": [
    {"id": "a1", "project": "p", "key": "addr", "value": "10.0.0.5", "why": "the box", "created_at": 1,
     "superseded_at": 3, "superseded_by": "h2", "why_changed": "one name for one box"},
    {"id": "h1", "project": "p", "key": "host", "value": "old-box", "created_at": 1.5,
     "superseded_at": 2, "superseded_by": None},
    {"id": "h2", "project": "p", "key": "host", "value": "10.0.0.5", "why": "the box", "created_at": 3,
     "superseded_at": 4, "superseded_by": "h3"},
    {"id": "h3", "project": "p", "key": "host", "value": "10.0.0.6", "why": "the new box", "created_at": 4,
     "superseded_at": None, "superseded_by": None},
]}


class Recorder:
    """One transport trio that records every call as (verb, url, path, body). The
    target speaks the draft API: a review answers each op with the id it became."""
    def __init__(self, facts=_FACTS, long=_LONG):
        self.calls = []
        self._sid = 0
        self._drafts = {}
        self._data = {"/facts": facts, "/short": _SHORT, "/near": _NEAR, "/long": long}

    def get(self, url, path, params=None):
        self.calls.append(("GET", url, path, params))
        return self._data.get(path, {})

    def post(self, url, path, body):
        self.calls.append(("POST", url, path, body))
        self._sid += 1
        if path == "/drafts":
            self._drafts[f"d{self._sid}"] = body["operations"]
            return {"id": f"d{self._sid}"}
        if path.endswith("/review"):
            ops = self._drafts[path.split("/")[2]]
            return {"results": [{"op": d["op"], ("satellite_id" if ops[d["op"]]["kind"] == "attach"
                                                 else "long_term_id"): f"x{self._sid}-{d['op']}"}
                                for d in body["decisions"]]}
        if path == "/short":
            return {"ok": True, "id": f"sid{self._sid}"}
        return {"ok": True}

    def delete(self, url, path):
        self.calls.append(("DELETE", url, path, None))

    def to(self, url):
        return [c for c in self.calls if c[1] == url]


def test_import_loci_copies_facts_skips_keyless():
    r = Recorder()
    n = li.import_loci(LIVE_LOCI, TGT_LOCI, post=r.post, get=r.get)
    assert n == 2
    fact_posts = [b for v, u, p, b in r.calls if v == "POST" and p == "/fact"]
    assert fact_posts[0] == {"project": "*", "key": "camelCase", "value": "is life",
                             "why": "readability", "source": "import"}


def test_import_loci_read_only_on_live():
    r = Recorder()
    li.import_loci(LIVE_LOCI, TGT_LOCI, post=r.post, get=r.get)
    assert all(v == "GET" for v, u, p, b in r.to(LIVE_LOCI))
    assert all(u == TGT_LOCI for v, u, p, b in r.calls if v == "POST")


def test_import_memory_all_tiers():
    r = Recorder()
    c = li.import_memory(LIVE_MEM, TGT_MEM, post=r.post, get=r.get, delete=r.delete)
    assert (c["short"], c["near"], c["long"]) == (1, 1, 1)
    posts = [(p, b) for v, u, p, b in r.calls if v == "POST"]
    assert ("/short", {"content": "ground on embedder", "topic": "migration"}) in posts
    assert ("/near", {"intent": "ask about supersede gap", "topic": "loci",
                      "trigger_type": "always"}) in posts


def test_import_memory_long_tier_lands_through_a_draft():
    """Not /short -> /promote any more: promote can only make a plain core, so a live
    store's satellites and supersessions arrived flattened."""
    r = Recorder(long=_LONG_STORY)
    c = li.import_memory(LIVE_MEM, TGT_MEM, post=r.post, get=r.get, delete=r.delete)
    assert ("GET", LIVE_MEM, "/long", {"include_superseded": True, "include_satellites": True}) in r.calls
    assert (c["long"], c["satellites"], c["superseded"], c["orphans"]) == (2, 1, 1, 1)
    ops = [op for v, u, p, b in r.calls if p == "/drafts" for op in b["operations"]]
    assert [o["kind"] for o in ops] == ["new_core", "supersede", "attach"]
    assert ops[0]["content"] == "the seat is at Grimsgate"
    assert ops[1]["content"] == "the seat moved to Blackmere"
    assert ops[2]["content"] == "the fire burned the hall"
    paths = [p for v, u, p, b in r.calls if u == TGT_MEM]
    assert not any(p.endswith("/promote") for p in paths)
    assert not any(v == "DELETE" for v, u, p, b in r.calls)


def test_import_loci_rebuilds_each_keys_past_with_its_reasons():
    r = Recorder(facts=_FACTS_STORY)
    rep = li.import_loci_report(LIVE_LOCI, TGT_LOCI, post=r.post, get=r.get, delete=r.delete)
    assert ("GET", LIVE_LOCI, "/facts", {"include_superseded": True}) in r.calls
    assert rep == {"facts": 1, "history": 2, "moved": 0, "flattened": 0, "forgotten": 1, "cited": 0, "cites_refused": 0}
    writes = [b for v, u, p, b in r.calls if p == "/fact"]
    # the order the live store saw: old was set beside db-01, at t=1
    assert [(w["key"], w["value"]) for w in writes] == [("db", "db-01"), ("old", "gone"), ("db", "db-02"),
                                                        ("db", "db-03")]
    db = [w for w in writes if w["key"] == "db"]
    assert "why_changed" not in db[0] and db[1]["why_changed"] == "db-01 lost its disk"
    assert "why_changed" not in db[2]
    assert [(v, u, p) for v, u, p, b in r.calls if v == "DELETE"] == [
        ("DELETE", TGT_LOCI, "/fact?project=p&key=old&why_changed=nobody+uses+it")]


def test_import_loci_replays_moves_and_forgets_by_the_clock():
    r = Recorder(facts=_FACTS_MOVED)
    rep = li.import_loci_report(LIVE_LOCI, TGT_LOCI, post=r.post, get=r.get, delete=r.delete)
    assert rep == {"facts": 1, "history": 1, "moved": 1, "flattened": 0, "forgotten": 1, "cited": 0, "cites_refused": 0}
    seen = [(v, p, (b or {}).get("key"), (b or {}).get("value")) for v, u, p, b in r.calls if u == TGT_LOCI]
    assert seen == [("POST", "/fact", "addr", "10.0.0.5"), ("POST", "/fact", "host", "old-box"),
                    ("DELETE", "/fact?project=p&key=host", None, None),
                    ("POST", "/fact/move", "addr", None), ("POST", "/fact", "host", "10.0.0.6")]
    move = next(b for v, u, p, b in r.calls if p == "/fact/move")
    assert move == {"project": "p", "key": "addr", "to_project": "p", "to_key": "host",
                    "why_changed": "one name for one box"}


class OldLoci(Recorder):
    """A target from before /fact/move: the path is not there at all, or the route
    is there and refuses this one move."""
    def __init__(self, status=404, detail="Not Found", **kw):
        super().__init__(**kw)
        self.status, self.detail = status, detail

    def post(self, url, path, body):
        out = super().post(url, path, body)
        if path == "/fact/move":
            import httpx
            raise httpx.HTTPStatusError("refused", request=httpx.Request("POST", url + path),
                                        response=httpx.Response(self.status, json={"detail": self.detail}))
        return out


def test_an_older_target_takes_a_move_as_a_new_fact_and_a_forget_not_a_crash():
    """A harness image's pip layer cached from before Loci 5.2.0 has no /fact/move.
    The import used to die on the first move, half done."""
    r = OldLoci(facts=_FACTS_MOVED)
    rep = li.import_loci_report(LIVE_LOCI, TGT_LOCI, post=r.post, get=r.get, delete=r.delete)
    assert rep == {"facts": 1, "history": 1, "moved": 0, "flattened": 1, "forgotten": 1, "cited": 0, "cites_refused": 0}
    seen = [(v, p, (b or {}).get("key"), (b or {}).get("value")) for v, u, p, b in r.calls if u == TGT_LOCI]
    assert seen == [("POST", "/fact", "addr", "10.0.0.5"), ("POST", "/fact", "host", "old-box"),
                    ("DELETE", "/fact?project=p&key=host", None, None),
                    ("POST", "/fact/move", "addr", None),
                    ("POST", "/fact", "host", "10.0.0.5"),
                    ("DELETE", "/fact?project=p&key=addr&why_changed=one+name+for+one+box", None, None),
                    ("POST", "/fact", "host", "10.0.0.6")]


@pytest.mark.parametrize("status,detail", [(404, "no live fact to move for project='p' key='addr'"),
                                           (409, "project='p' key='host' already holds a live value")])
def test_a_move_the_target_refuses_is_an_error_not_a_flattening(status, detail):
    """Only a missing route flattens. A move the route itself refuses means the
    replay got the store wrong, and that must not pass quietly."""
    import httpx
    r = OldLoci(status=status, detail=detail, facts=_FACTS_MOVED)
    with pytest.raises(httpx.HTTPStatusError):
        li.import_loci_report(LIVE_LOCI, TGT_LOCI, post=r.post, get=r.get, delete=r.delete)


def test_memory_read_only_on_live():
    r = Recorder()
    li.import_memory(LIVE_MEM, TGT_MEM, post=r.post, get=r.get, delete=r.delete)
    assert all(v == "GET" for v, u, p, b in r.to(LIVE_MEM))


def test_safety_no_nonget_to_any_live_url():
    """The whole point: nothing but GET is ever sent to a live store."""
    r = Recorder()
    li.import_loci(LIVE_LOCI, TGT_LOCI, post=r.post, get=r.get)
    li.import_memory(LIVE_MEM, TGT_MEM, post=r.post, get=r.get, delete=r.delete)
    live = {LIVE_LOCI, LIVE_MEM}
    assert [c for c in r.calls if c[1] in live and c[0] != "GET"] == []


def test_orchestrator_only_live_nodes():
    class N:
        def __init__(self, name, live_url=None):
            self.name = name; self.live_url = live_url

    class Topo:
        loci = [N("l-live", "http://h:7422"), N("l-synth")]
        memory = [N("m-live", "http://h:7420")]

    url_of = {"l-live": "http://127.0.0.1:1", "l-synth": "http://127.0.0.1:2",
              "m-live": "http://127.0.0.1:3"}
    r = Recorder()
    out = li.import_live_stores(Topo(), url_of, post=r.post, get=r.get, delete=r.delete)
    assert set(out) == {"l-live", "m-live"}          # synth node (no live_url) skipped
    assert out["l-live"]["kind"] == "loci" and out["l-live"]["facts"] == 2
    assert out["m-live"]["kind"] == "memory" and out["m-live"]["short"] == 1


# ── round trips through the real stores, in-process ─────────────────────────

class _Words:
    """Deterministic offline embedder: shared words -> nearby vectors."""
    def __init__(self) -> None:
        pass

    @classmethod
    def name(cls) -> str:
        return "bow-import-test"

    def get_config(self) -> dict:
        return {}

    @classmethod
    def build_from_config(cls, config: dict) -> "_Words":
        return cls()

    def __call__(self, input):
        out = []
        for text in input:
            vec = [0.0] * 64
            for tok in text.lower().split():
                vec[int(hashlib.md5(tok.encode()).hexdigest(), 16) % 64] += 1.0
            mag = sum(v * v for v in vec) ** 0.5 or 1.0
            out.append([v / mag for v in vec])
        return out


def _bridge(clients):
    """post/get/delete transports routed to in-process apps by url."""
    def post(url, path, body):
        r = clients[url].post(path, json=body)
        assert r.status_code == 200, f"{path}: {r.status_code} {r.text}"
        return r.json()

    def get(url, path, params=None):
        r = clients[url].get(path, params=params or {})
        assert r.status_code == 200, f"{path}: {r.status_code} {r.text}"
        return r.json()

    def delete(url, path):
        clients[url].delete(path)
    return post, get, delete


def test_round_trip_through_real_loci_keeps_the_past(tmp_path):
    pytest.importorskip("seren_loci")
    from fastapi.testclient import TestClient
    from seren_loci.app import create_app
    from seren_loci.config import LociConfig, StorageConfig

    def app(name):
        return TestClient(create_app(LociConfig(storage=StorageConfig(db_path=str(tmp_path / f"{name}.db")))))
    with app("live") as live, app("target") as tgt:
        for v in ("db-01", "db-02", "db-03"):
            live.post("/fact", json={"project": "p", "key": "db", "value": v, "why": f"why {v}"})
        live.post("/fact", json={"project": "p", "key": "old", "value": "gone"})
        live.delete("/fact", params={"project": "p", "key": "old", "why_changed": "nobody uses it"})
        moves = "why_changed" in live.post("/fact", json={"project": "q", "key": "addr", "value": "10.0.0.5"}).json()
        if moves:
            live.post("/fact/move", json={"project": "q", "key": "addr", "to_key": "host",
                                          "why_changed": "one name for one box"})
        post, get, delete = _bridge({LIVE_LOCI: live, TGT_LOCI: tgt})
        rep = li.import_loci_report(LIVE_LOCI, TGT_LOCI, post=post, get=get, delete=delete)
        assert rep == {"facts": 2, "history": 2, "moved": int(moves), "flattened": 0, "forgotten": 1, "cited": 0, "cites_refused": 0}
        hist = tgt.get("/fact/history", params={"project": "p", "key": "db"}).json()["history"]
        assert [h["value"] for h in hist] == ["db-03", "db-02", "db-01"]
        assert tgt.get("/fact", params={"project": "p", "key": "old"}).status_code == 404
        assert tgt.get("/fact/history", params={"project": "p", "key": "old"}).json()["count"] == 1
        if moves:
            # the reasons were kept where the live store kept them, and the move reads back across
            assert hist[1]["why_changed"] is None
            old = tgt.get("/fact/history", params={"project": "p", "key": "old"}).json()["history"]
            assert old[0]["why_changed"] == "nobody uses it"
            assert tgt.get("/fact", params={"project": "q", "key": "host"}).json()["value"] == "10.0.0.5"
            moved = tgt.get("/fact/history", params={"project": "q", "key": "host"}).json()["history"]
            assert [(h["key"], h.get("why_changed")) for h in moved] == [
                ("host", None), ("addr", "one name for one box")]


def test_round_trip_through_real_memory_keeps_cores_satellites_and_supersessions(tmp_path):
    pytest.importorskip("seren_memory")
    from fastapi.testclient import TestClient
    from seren_memory.app import create_app
    from seren_memory.config import ConsolidatorConfig, MemoryConfig, StorageConfig
    from seren_probe.core.seed_dataset import MemoryItem, SatelliteItem, _seed_one_store

    apps = []

    def app(name):
        cfg = MemoryConfig(storage=StorageConfig(persist_dir=str(tmp_path / name)),
                           consolidator=ConsolidatorConfig(enabled=False, pruned_safety_days=1))
        a = create_app(cfg, embedding_function=_Words(), _allow_store_reset=True)
        apps.append(a)
        return TestClient(a)
    try:
        with app("live") as live, app("target") as tgt:
            post, get, delete = _bridge({LIVE_MEM: live, TGT_MEM: tgt})
            _seed_one_store("live", [
                MemoryItem("short", "the comet was seen over the Ashfen", topic="omen"),
                MemoryItem("long", "House Vayne holds its seat at Grimsgate", topic="seat", ref="a"),
                MemoryItem("long", "House Vayne moved its seat to Blackmere after the fire", topic="seat",
                           ref="b", supersedes="a",
                           satellites=[SatelliteItem("the fire burned the great hall to the ground")]),
            ], LIVE_MEM, "memory", post)
            c = li.import_memory(LIVE_MEM, TGT_MEM, post=post, get=get, delete=delete)
            assert (c["short"], c["long"], c["satellites"], c["superseded"], c["orphans"]) == (1, 2, 1, 1, 0)

            def story(client):
                rows = client.get("/long", params={"include_superseded": True,
                                                   "include_satellites": True}).json()["entries"]
                by_id = {r["id"]: r for r in rows}
                out = set()
                for r in rows:
                    m = r["metadata"]
                    core = by_id.get(m.get("core_id"), {}).get("content")
                    nxt = by_id.get(m.get("superseded_by"), {}).get("content")
                    out.add((r["content"], m.get("kind"), core, nxt))
                return out
            assert story(tgt) == story(live)
            assert len(story(tgt)) == 3
    finally:
        for a in apps:
            try:
                a.state.store.close()
            except Exception:  # noqa: BLE001
                pass


# ── a live store with a bearer: the node names a key Probe holds ─────────────
# An installed store has a bearer, so a copy that sends none is refused at the
# door (found 2 Dec 2026, the first time a real install was pointed at). The
# config names WHICH held key to send; the key itself is never in a config.

class _Node:
    def __init__(self, name, live_url=None, live_key=None):
        self.name, self.live_url, self.live_key = name, live_url, live_key


class _KeyedRecorder(Recorder):
    """A live side that wants a bearer, and notes the one each read carried."""
    def __init__(self, wants=None, **kw):
        super().__init__(**kw)
        self.wants, self.seen = wants or {}, []

    def get(self, url, path, params=None, headers=None):
        auth = (headers or {}).get("Authorization")
        self.seen.append((url, path, auth))
        if url in self.wants and auth != f"Bearer {self.wants[url]}":
            import httpx
            req = httpx.Request("GET", f"{url}{path}")
            raise httpx.HTTPStatusError("refused", request=req, response=httpx.Response(401, request=req))
        return super().get(url, path, params)


LIVE_L, LIVE_M = "http://h:7422", "http://h:7420"
POD = {"l": "http://127.0.0.1:1", "m": "http://127.0.0.1:3"}


def _keyed_topo(loci_key="loci-key", mem_key="mem-key"):
    class Topo:
        loci = [_Node("l", LIVE_L, loci_key)]
        memory = [_Node("m", LIVE_M, mem_key)]
    return Topo()


def test_a_named_key_rides_as_the_bearer_on_the_live_reads_and_nowhere_else():
    r = _KeyedRecorder(wants={LIVE_L: "s3cret-l", LIVE_M: "s3cret-m"})
    held = {"loci-key": "s3cret-l", "mem-key": "s3cret-m"}
    out = li.import_live_stores(_keyed_topo(), POD, post=r.post, get=r.get, delete=r.delete, key_of=held.get)
    assert out["l"]["facts"] == 2 and out["m"]["short"] == 1
    assert (out["l"]["key"], out["m"]["key"]) == ("loci-key", "mem-key"), "the report names the key"
    assert "s3cret" not in repr(out), "and never carries it"
    assert {a for u, _p, a in r.seen if u == LIVE_L} == {"Bearer s3cret-l"}
    assert {a for u, _p, a in r.seen if u == LIVE_M} == {"Bearer s3cret-m"}, "each store its own key"
    assert all(a is None for u, _p, a in r.seen if u not in (LIVE_L, LIVE_M)), "the pod's stores are never sent one"
    assert all(c[0] == "GET" for c in r.calls if c[1] in (LIVE_L, LIVE_M)), "still read-only on the live side"


def test_a_key_probe_does_not_hold_stops_the_copy_before_anything_is_written():
    r = _KeyedRecorder(wants={LIVE_L: "s3cret-l", LIVE_M: "s3cret-m"})
    with pytest.raises(li.LiveStoreRefused) as said:
        li.import_live_stores(_keyed_topo(), POD, post=r.post, get=r.get, delete=r.delete,
                              key_of={"loci-key": "s3cret-l"}.get)          # the Memory's key is not held
    assert "'mem-key'" in str(said.value) and "Keys tab" in str(said.value) and "'m'" in str(said.value)
    assert r.calls == [] and r.seen == [], "nothing read, nothing written: not half a copy"
    with pytest.raises(li.LiveStoreRefused):
        li.import_live_stores(_keyed_topo(), POD, post=r.post, get=r.get, delete=r.delete)      # no key holder at all


def test_a_store_that_wants_a_key_says_so_in_words_that_name_the_fix():
    r = _KeyedRecorder(wants={LIVE_L: "s3cret-l"})
    class NoKey:
        loci, memory = [_Node("l", LIVE_L)], []
    with pytest.raises(li.LiveStoreRefused) as said:
        li.import_live_stores(NoKey(), POD, post=r.post, get=r.get, delete=r.delete)
    assert "401" in str(said.value) and "LiveStoreKey" in str(said.value) and LIVE_L in str(said.value)
    with pytest.raises(li.LiveStoreRefused) as wrong:
        li.import_live_stores(_keyed_topo(mem_key=None), {**POD}, post=r.post, get=r.get, delete=r.delete,
                              key_of={"loci-key": "not-it"}.get)
    assert "'loci-key' was refused" in str(wrong.value) and "not-it" not in str(wrong.value), "names the key, never shows it"


def test_a_store_with_no_bearer_is_read_as_it_always_was():
    r = Recorder()            # its get() takes no headers at all: an unkeyed node must not send any
    class Open:
        loci, memory = [_Node("l", LIVE_L)], [_Node("m", LIVE_M)]
    out = li.import_live_stores(Open(), POD, post=r.post, get=r.get, delete=r.delete)
    assert out["l"]["facts"] == 2 and "key" not in out["l"]


def test_the_config_takes_a_key_by_name_and_refuses_anything_else():
    from seren_probe.core.topology import TopologyError, compile_topology
    def cfg(**node):
        return {"ProbeConfig": {"StartingPort": 7520,
                                "Loci": {"LociCount": 1, "LociConfigs": [{"Name": "l", "Port": 7521, **node}]},
                                "Memory": {"MemoryCount": 1, "MemoryConfigs": [{"Name": "m", "Port": 7520}]},
                                "Corpus": {"CorpusCount": 1, "CorpusConfigs": [
                                    {"Name": "c", "Port": 7524, "Stores": [{"Store": "l"}, {"Store": "m"}]}]}}}
    topo = compile_topology(cfg(LiveStoreUrl="http://192.0.2.10:7422", LiveStoreKey="alice-loci"))
    node = next(n for n in topo.loci if n.name == "l")
    assert (node.live_url, node.live_key) == ("http://192.0.2.10:7422", "alice-loci")
    assert next(n for n in topo.memory).live_key is None
    with pytest.raises(TopologyError) as pasted:
        compile_topology(cfg(LiveStoreUrl="http://192.0.2.10:7422", LiveStoreKey="Bearer abc/DEF+123=="))
    assert any("never the key itself" in e for e in pasted.value.errors), pasted.value.errors
    with pytest.raises(TopologyError) as orphan:
        compile_topology(cfg(LiveStoreKey="alice-loci"))
    assert any("no LiveStoreUrl" in e for e in orphan.value.errors), orphan.value.errors


def test_round_trip_through_real_memory_keeps_an_episode_on_every_core_it_hangs_on(tmp_path):
    """An episode behind more than one core kept its first home only in a copy
    (found 2 Dec 2026, on a store where one satellite in six had two)."""
    pytest.importorskip("seren_memory")
    from fastapi.testclient import TestClient
    from seren_memory.app import create_app
    from seren_memory.config import ConsolidatorConfig, MemoryConfig, StorageConfig
    from seren_probe.core.seed_dataset import MemoryItem, SatelliteItem, _seed_one_store

    apps = []

    def app(name):
        cfg = MemoryConfig(storage=StorageConfig(persist_dir=str(tmp_path / name)),
                           consolidator=ConsolidatorConfig(enabled=False, pruned_safety_days=1))
        a = create_app(cfg, embedding_function=_Words(), _allow_store_reset=True)
        apps.append(a)
        return TestClient(a)
    try:
        with app("live") as live, app("target") as tgt:
            post, get, delete = _bridge({LIVE_MEM: live, TGT_MEM: tgt})
            _seed_one_store("live", [
                MemoryItem("long", "the harbour wall was rebuilt in stone", topic="harbour", ref="wall"),
                MemoryItem("long", "the storm of the ninth year sank six ships", topic="storm", ref="storm",
                           satellites=[SatelliteItem("the storm broke the old harbour wall", also=["wall"]),
                                       SatelliteItem("the lamp keeper counted the masts at dawn")]),
            ], LIVE_MEM, "memory", post)
            c = li.import_memory(LIVE_MEM, TGT_MEM, post=post, get=get, delete=delete)
            assert (c["long"], c["satellites"], c["shared"], c["orphans"]) == (2, 2, 1, 0)

            def homes(client):
                rows = client.get("/long", params={"include_superseded": True,
                                                   "include_satellites": True}).json()["entries"]
                by_id = {r["id"]: r["content"] for r in rows}
                return {r["content"]: (by_id.get(r["metadata"].get("core_id")),
                                       sorted(by_id.get(a) for a in (r["metadata"].get("also_core_ids") or [])))
                        for r in rows if r["metadata"].get("kind") == "satellite"}
            assert homes(live)["the storm broke the old harbour wall"][1] == ["the harbour wall was rebuilt in stone"], \
                "the live store is as it was seeded: one episode, two cores"
            assert homes(tgt) == homes(live), "and the copy keeps both homes"
    finally:
        for a in apps:
            try:
                a.state.store.close()
            except Exception:  # noqa: BLE001
                pass


# ── a question can point at a real memory: the copy hands back its answer key ──
# A copied memory keeps the id it has in the live store as its ref. The copy knew
# which pod row each live row became and threw the list away, and the eval looked
# for its answer key before the copy had run (found 2 Dec 2026, before the first
# real pull: expect_ref against a copied store resolved nothing).

def test_the_copy_hands_back_which_row_each_live_row_became():
    r = Recorder(long=_LONG_STORY)
    refs: dict = {}
    li.import_memory("http://live:7420", "http://127.0.0.1:1", post=r.post, get=r.get, delete=r.delete, refs=refs)
    assert set(refs) >= {"c1", "c2", "s1"}, "every long row that landed, by its live id"
    assert "s9" not in refs, "an orphan never landed, so it has no copy to point at"
    assert len(set(refs.values())) == len(refs) and all(refs.values()), "each to a row of its own"
    shorts = [row["id"] for row in _SHORT["entries"] if row.get("id")]
    assert all(s in refs for s in shorts), "short-term rows too"


def test_the_answer_key_is_bound_per_node_and_bare():
    class Topo:
        loci = []
        memory = [_Node("m", LIVE_M)]
    r, out = Recorder(long=_LONG_STORY), {}
    li.import_live_stores(Topo(), POD, post=r.post, get=r.get, delete=r.delete, refs_out=out)
    assert out["m:c2"] == out["c2"] and out["m:c1"] and "m:s1" in out, "as the seeder binds a seed file's refs"


def test_a_pod_that_already_holds_its_copy_is_matched_again_by_words():
    live = {"/short": {"entries": [{"id": "L-s", "content": "the comet was seen"}]},
            "/near": {"entries": []},
            "/long": {"entries": [{"id": "L-a", "content": "twice told"}, {"id": "L-b", "content": "twice told"},
                                  {"id": "L-new", "content": "written after the copy was made"}]}}
    pod = {"/short": {"entries": [{"id": "p1", "content": "the comet was seen"}]},
           "/near": {"entries": []},
           "/long": {"entries": [{"id": "p2", "content": "twice told"}, {"id": "p3", "content": "twice told"}]}}
    asked = []

    def get(url, path, params=None, headers=None):
        asked.append((url, path, (headers or {}).get("Authorization")))
        return (live if url == LIVE_M else pod)[path]

    class Topo:
        loci = [_Node("l", LIVE_L, "loci-key")]            # a Loci copy needs no map: a key is its own answer
        memory = [_Node("m", LIVE_M, "mem-key"), _Node("m-synthetic")]
    out, unbound = li.live_ref_map(Topo(), {**POD, "m-synthetic": "http://127.0.0.1:9"}, get=get,
                                   key_of={"mem-key": "s3cret-m"}.get)
    assert (out["L-s"], out["L-a"], out["L-b"]) == ("p1", "p2", "p3"), "the same words, matched in order"
    assert out["m:L-a"] == "p2" and unbound == ["L-new"], "and what has no copy is said, not guessed"
    assert {a for u, _p, a in asked if u == LIVE_M} == {"Bearer s3cret-m"}, "the live side is read with its key"
    assert {a for u, _p, a in asked if u != LIVE_M} == {None} and all(u != LIVE_L for u, _p, _a in asked)


def test_the_copy_of_a_loci_keeps_what_each_fact_rests_on():
    """The citations between facts are what a fact brings along as its reasons;
    a copy without them is a store whose facts stand alone (found 2 Dec 2026)."""
    r = Recorder()
    r._data["/city"] = {"links": [
        {"project": "p", "key": "retry_limit", "on_project": "p", "on_key": "gateway_timeout", "why": "sized against it"},
        {"project": "p", "key": "retry_limit", "on_project": "*", "on_key": "no_friday_deploys", "why": None}]}
    rep = li.import_loci_report("http://live:7422", "http://127.0.0.1:1", post=r.post, get=r.get, delete=r.delete)
    cites = [c[3] for c in r.to("http://127.0.0.1:1") if c[2] == "/fact/cite"]
    assert rep["cited"] == 2 and rep["cites_refused"] == 0
    assert cites == [{"project": "p", "key": "retry_limit", "on_project": "p", "on_key": "gateway_timeout",
                      "why": "sized against it"},
                     {"project": "p", "key": "retry_limit", "on_project": "*", "on_key": "no_friday_deploys"}]
    last_fact = max(i for i, c in enumerate(r.calls) if c[2] == "/fact")
    assert all(i > last_fact for i, c in enumerate(r.calls) if c[2] == "/fact/cite"), "after every fact is live"
    assert [c for c in r.calls if c[1] == "http://live:7422" and c[0] != "GET"] == [], "still read-only on the live side"
    plain = Recorder()                                   # a live Loci that says nothing at /city has none to copy
    assert li.import_loci_report("http://live:7422", "http://127.0.0.1:1", post=plain.post, get=plain.get,
                                 delete=plain.delete)["cited"] == 0


def test_an_episode_waits_for_a_core_that_lands_in_a_later_batch():
    """Long items land in batches of about 48 operations. An episode on two cores
    waited for its second only inside its own batch, and a real store's first copy
    stopped with "satellites wait on a core that never landed" (2 Dec 2026)."""
    from seren_probe.core.seed_dataset import MemoryItem, SatelliteItem, _seed_one_store
    r = Recorder()
    items = [MemoryItem("long", "the first core", ref="first",
                        satellites=[SatelliteItem("an episode behind the first and the last", ref="shared", also=["last"])])]
    items += [MemoryItem("long", f"filler core {i}", ref=f"fill{i}") for i in range(120)]      # three batches of them
    items += [MemoryItem("long", "the last core", ref="last")]
    part = _seed_one_store("m", items, "http://127.0.0.1:1", "memory", r.post)
    refs = dict(part.refs)
    assert {"first", "last", "shared"} <= set(refs), "all three landed"
    drafts = [c[3]["operations"] for c in r.calls if c[2] == "/drafts"]
    assert len(drafts) >= 3, "more than one batch, or this proves nothing"
    shared = [op for ops in drafts for op in ops if op.get("content") == "an episode behind the first and the last"]
    assert len(shared) == 1, "attached once, not once per batch"
    assert shared[0]["target_core_id"] == refs["first"] and shared[0]["also_target_core_ids"] == [refs["last"]]
    at = next(i for i, ops in enumerate(drafts) if shared[0] in ops)
    last_at = next(i for i, ops in enumerate(drafts) if any(op.get("content") == "the last core" for op in ops))
    assert at > last_at, "only after the core it also hangs on had landed"


def test_an_episode_on_a_core_that_never_lands_is_said_at_the_end_not_mid_seed():
    from seren_probe.core.seed_dataset import MemoryItem, SatelliteItem, _seed_one_store
    r = Recorder()
    items = [MemoryItem("long", "a core", ref="a", satellites=[SatelliteItem("stray", also=["nowhere"])]),
             MemoryItem("long", "another", ref="b")]
    with pytest.raises(ValueError) as said:
        _seed_one_store("m", items, "http://127.0.0.1:1", "memory", r.post)
    assert "nowhere" in str(said.value) and "never landed" in str(said.value)
    assert any(op.get("content") == "another" for c in r.calls if c[2] == "/drafts" for op in c[3]["operations"]), \
        "everything that could land did, before it was said"
