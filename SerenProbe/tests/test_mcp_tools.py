"""
The MCP bench (seren_probe.mcp.tools): the ledger, the jobs, the guards.

What these hold:
  - the read tools answer through Probe's OWN routes, in-process, bearer and all
  - a long operation is a job: it returns at once, outlives the call that
    started it, and its run lands in the ledger
  - one job at a time, and a dashboard run on the progress board counts - unless
    that board has been still long enough to be a run that died
  - stop_topology wants the pod named; nothing on the surface deletes

Everything runs against a throwaway state dir; no container, no socket.
"""
from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient

from seren_probe.app import create_app
from seren_probe.config import SerenProbeConfig
from seren_probe.mcp import tools as tool_mod
from seren_probe.mcp.tools import TOOL_NAMES, ProbeToolImpl, register_tools
from seren_probe.runtime import ledger, progress
from seren_probe.runtime.docker_env import configure_state_dir

from test_probe_surfaces import _pretend_topology_is_up


@pytest.fixture(autouse=True)
def state_in_tmp(tmp_path, monkeypatch):
    monkeypatch.setenv("SEREN_PROBE_STATE_DIR", str(tmp_path / "state"))
    configure_state_dir("")
    progress.clear_all()
    yield tmp_path / "state"
    progress.clear_all()
    configure_state_dir("")


@pytest.fixture
def client():
    with TestClient(create_app(SerenProbeConfig())) as c:
        yield c


def _impl(c):
    return ProbeToolImpl(c.app.state, c.app)


def _record(hit_rate: float) -> str:
    rec = ledger.record_run("eval", {"stores": {"L": {"hit_rate": hit_rate}}, "query_count": 1},
                            project_name="probe-test", question_hash="qh")
    return rec["id"]


# ══ reads go through the routes ═══════════════════════════════════════════

def test_the_ledger_reads_through_the_routes(client):
    impl = _impl(client)
    assert asyncio.run(impl.list_runs())["count"] == 0
    a, b = _record(0.5), _record(0.75)
    listed = asyncio.run(impl.list_runs(kind="eval"))
    assert listed["count"] == 2 and {r["id"] for r in listed["runs"]} == {a, b}
    one = asyncio.run(impl.get_run(a))
    assert one["id"] == a and one["results"]["stores"]["L"]["hit_rate"] == 0.5
    cmp = asyncio.run(impl.compare_runs(a, b))
    assert cmp.get("ok") is not False, cmp


def _record_real(hit: float, note: str = "") -> str:
    """A run shaped as an eval shapes it: scores in `aggregate`, an array per question beside them."""
    snap = {"aggregate": {"hit_rate": hit, "mrr": hit, "ndcg": hit, "precision": 0.123456, "count": 3},
            "per_query": {"hit_rates": [hit] * 3}, "kind": "seren_loci", "question_count": 3, "k": 10,
            "empty_count": 1, "empty_passes": 1, "empty_pass_rate": 1.0}
    rec = ledger.record_run("eval", {"stores": {"loci-v": snap}, "question_count": 3},
                            project_name="probe-test", question_hash="qh", note=note)
    return rec["id"]


def test_the_run_list_says_which_run_was_good(client):
    impl = _impl(client)
    a = _record_real(2 / 3, note="bm25")
    row = next(r for r in asyncio.run(impl.list_runs())["runs"] if r["id"] == a)
    want = {"loci-v": {"hit_rate": 0.667, "mrr": 0.667, "ndcg": 0.667, "empty_pass_rate": 1.0}}
    assert row["scores"] == want, "the few scores that matter, rounded"
    assert "headline" not in row and "stores" not in row and row["note"] == "bm25"
    full = next(r for r in asyncio.run(impl.list_runs(full=True))["runs"] if r["id"] == a)
    assert full["headline"]["loci-v"]["precision"] == 0.123456 and full["stores"] == ["loci-v"]


def test_one_run_is_its_aggregates_unless_the_detail_is_asked_for(client):
    impl = _impl(client)
    a = _record_real(0.5)
    one = asyncio.run(impl.get_run(a))
    assert one["results"]["stores"]["loci-v"]["aggregate"]["hit_rate"] == 0.5
    assert "per_query" not in one["results"]["stores"]["loci-v"]
    assert one["headline"]["loci-v"]["hit_rate"] == 0.5
    assert "per_query" in asyncio.run(impl.get_run(a, detail=True))["results"]["stores"]["loci-v"]


def test_two_real_runs_compare_as_what_moved(client):
    impl = _impl(client)
    a, b, same = _record_real(0.5, note="before"), _record_real(1.0, note="after"), _record_real(0.5)
    cmp = asyncio.run(impl.compare_runs(a, b))
    assert cmp["moved"] == {"loci-v": {m: {"a": 0.5, "b": 1.0, "delta": 0.5} for m in ("hit_rate", "mrr", "ndcg")}}, \
        "the scores that changed, and none that did not"
    assert cmp["unchanged"] == [] and cmp["same_questions"] is True
    assert (cmp["a"]["note"], cmp["b"]["note"]) == ("before", "after") and "headline" not in cmp["a"]
    nothing = asyncio.run(impl.compare_runs(a, same))
    assert nothing["moved"] == {} and nothing["unchanged"] == ["loci-v"], "nothing moved is said in a line"
    full = asyncio.run(impl.compare_runs(a, b, full=True))
    assert full["stores"]["loci-v"]["precision"]["delta"] == 0.0 and "headline" in full["a"]


def test_a_store_only_one_run_had_is_named_not_dropped(client):
    impl = _impl(client)
    snap = {"aggregate": {"hit_rate": 1.0, "mrr": 1.0}, "kind": "seren_loci", "question_count": 3, "k": 10}
    a = ledger.record_run("eval", {"stores": {"loci-v": snap, "loci-old": snap}}, question_hash="qh")["id"]
    b = ledger.record_run("eval", {"stores": {"loci-v": snap, "loci-new": snap}}, question_hash="qh")["id"]
    cmp = asyncio.run(impl.compare_runs(a, b))
    assert cmp["only_in_a"] == ["loci-old"] and cmp["only_in_b"] == ["loci-new"] and cmp["unchanged"] == ["loci-v"]


def test_a_missing_run_is_the_routes_own_404(client):
    out = asyncio.run(_impl(client).get_run("nope"))
    assert out["ok"] is False and out["status"] == 404 and "nope" in str(out["error"])


def test_the_in_process_call_carries_probes_own_bearer():
    cfg = SerenProbeConfig()
    cfg.server.bearer_token = "s3cret"
    with TestClient(create_app(cfg)) as c:
        assert c.get("/eval/runs").status_code == 401, "the door is locked to outsiders"
        out = asyncio.run(_impl(c).list_runs())
        assert out.get("count") == 0, out


def test_status_says_nothing_is_up_and_nothing_is_busy(client):
    st = asyncio.run(_impl(client).probe_status())
    assert st["job"] is None and st["busy"] is None
    assert st["topology"]["running"] is False


@pytest.mark.parametrize("bad", ["../docker/stop", "a/b", "x?y=1", "..", ""])
def test_an_id_cannot_steer_the_call_to_another_route(client, bad):
    impl = _impl(client)
    for out in (asyncio.run(impl.get_run(bad)), asyncio.run(impl.activate_config(bad))):
        assert out["ok"] is False and "not an id" in out["error"]


def test_a_slow_route_behind_middleware_is_not_cancelled_as_a_hang_up():
    """inprocess.receive must not say http.disconnect until the response is
    done: BaseHTTPMiddleware cancels the route on a disconnect, and a regrade is
    hours long."""
    from starlette.applications import Starlette
    from starlette.middleware import Middleware
    from starlette.middleware.base import BaseHTTPMiddleware
    from starlette.responses import JSONResponse
    from starlette.routing import Route
    from seren_probe.mcp import inprocess

    async def slow(request):
        await request.body()
        await asyncio.sleep(0.3)
        return JSONResponse({"finished": True})

    class Passthrough(BaseHTTPMiddleware):
        async def dispatch(self, request, call_next):
            return await call_next(request)

    app = Starlette(routes=[Route("/slow", slow, methods=["POST"])],
                    middleware=[Middleware(Passthrough)])
    status, body = asyncio.run(inprocess.call(app, "POST", "/slow", json={"x": 1}))
    assert status == 200 and body == {"finished": True}


def test_the_mcp_layer_cannot_open_a_socket():
    """The in-process caller is ASGI into the app object and nothing else."""
    import ast
    from pathlib import Path
    import seren_probe.mcp as pkg
    for py in Path(pkg.__file__).parent.glob("*.py"):
        tree = ast.parse(py.read_text(encoding="utf-8"))
        mods = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        mods |= {(n.module or "").split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        assert not mods & {"httpx", "requests", "socket", "aiohttp", "urllib3"}, py.name


def test_without_the_app_the_route_tools_say_so(client):
    out = asyncio.run(ProbeToolImpl(client.app.state).list_runs())
    assert out["ok"] is False and "needs the app" in out["error"]


# ══ jobs ══════════════════════════════════════════════════════════════════

def test_an_eval_job_finishes_into_the_ledger(client, monkeypatch):
    _pretend_topology_is_up(client.app, monkeypatch)
    impl = _impl(client)
    out = asyncio.run(impl.run_evaluation(wait_seconds=10))
    assert out["ok"] and out["job"]["state"] == "done", out
    run_id = out["job"]["outcome"]["run_id"]
    assert [r["id"] for r in ledger.list_runs()] == [run_id]
    assert ledger.list_runs()[0]["note"] == "", "no note said, none kept"
    prog = asyncio.run(impl.probe_progress())
    assert prog["jobs"][0]["id"] == out["job"]["id"] and prog["jobs"][0]["state"] == "done"
    noted = asyncio.run(impl.run_evaluation(wait_seconds=10, note="flat word score\n  against bm25"))
    kept = ledger.load_run(noted["job"]["outcome"]["run_id"])
    assert kept["note"] == "flat word score against bm25", "what the run is for, on one line"


def test_a_job_returns_at_once_and_outlives_the_call(client, monkeypatch):
    _pretend_topology_is_up(client.app, monkeypatch)
    gate = {}

    async def _slow(state, body=None):
        await gate["go"].wait()
        return {"stores": {}, "query_count": 0, "run_id": "r1"}
    monkeypatch.setattr(tool_mod, "run_topology_eval", _slow)
    impl = _impl(client)

    async def scenario():
        gate["go"] = asyncio.Event()
        first = await impl.run_evaluation()                  # no wait: back at once
        assert first["job"]["state"] == "running" and "background" in first["job"]["note"]
        second = await impl.run_evaluation()
        assert second["ok"] is False and "still running" in second["error"], "one job at a time"
        refused = await impl.stop_topology("probe-test")
        assert refused["ok"] is False and "still running" in refused["error"]
        gate["go"].set()
        await client.app.state.mcp_jobs[first["job"]["id"]]["_task"]
        return first["job"]["id"]
    jid = asyncio.run(scenario())
    job = client.app.state.mcp_jobs[jid]
    assert job["state"] == "done" and job["outcome"]["run_id"] == "r1"


def test_a_dashboard_run_on_the_board_holds_the_bench(client, monkeypatch):
    _pretend_topology_is_up(client.app, monkeypatch)
    progress.start("All-scc", "eval", 10)
    out = asyncio.run(_impl(client).run_evaluation())
    assert out["ok"] is False and "dashboard" in out["error"]


def test_a_board_left_still_by_a_dead_run_does_not(client, monkeypatch):
    _pretend_topology_is_up(client.app, monkeypatch)
    progress.start("All-scc", "eval", 10)
    monkeypatch.setattr(progress, "seconds_since_change", lambda: tool_mod.BOARD_STILL_SECONDS + 1)
    out = asyncio.run(_impl(client).run_evaluation(wait_seconds=10))
    assert out["ok"] and out["job"]["state"] == "done", out


def test_a_route_refusal_is_the_jobs_error(client):
    out = asyncio.run(_impl(client).run_regrade(wait_seconds=10))
    assert out["ok"] is False and out["job"]["state"] == "failed"
    assert out["job"]["status"] == 400 and "No topology running" in str(out["job"]["error"])


def test_the_board_knows_when_it_last_moved():
    progress.clear_all()
    progress.start("L", "seed", 3)
    assert progress.seconds_since_change() < 5


# ══ guards ════════════════════════════════════════════════════════════════

def test_start_refuses_when_a_pod_is_already_up(client, monkeypatch):
    _pretend_topology_is_up(client.app, monkeypatch)
    out = asyncio.run(_impl(client).start_topology())
    assert out["ok"] is False and "already up" in out["error"]


def test_stop_wants_the_pod_named(client, monkeypatch):
    impl = _impl(client)
    assert "nothing to stop" in asyncio.run(impl.stop_topology("x"))["error"]
    _pretend_topology_is_up(client.app, monkeypatch)
    out = asyncio.run(impl.stop_topology("some-other-pod"))
    assert out["ok"] is False and "'probe-test'" in out["error"]


def test_nothing_on_the_surface_deletes():
    assert not [n for n in TOOL_NAMES if any(w in n for w in ("delete", "remove", "clear", "drop"))]


def test_every_tool_is_registered_with_its_docstring():
    seen = {}

    class _FakeMCP:
        def tool(self, name):
            def deco(fn):
                seen[name] = fn
                return fn
            return deco
    register_tools(_FakeMCP(), ProbeToolImpl(object()))
    assert set(seen) == set(TOOL_NAMES)
    assert all((fn.__doc__ or "").strip() for fn in seen.values()), "the docstring is what a model reads"


# ══ a pod a restart left behind ═══════════════════════════════════════════

_LEFT_CONFIG = """ProbeConfig:
  StartingPort: 7520
  Loci: {LociCount: 1, LociConfigs: [{Name: L, Port: 7521}]}
  Memory: {MemoryCount: 1, MemoryConfigs: [{Name: M, Port: 7525}]}
  Corpus: {CorpusCount: 1, CorpusConfigs: [{Name: C, Port: 7527, Stores: [{Store: L}, {Store: M}]}]}
"""


def test_status_names_a_pod_a_restart_left_running_and_adopt_takes_it_back(client, monkeypatch):
    from seren_probe.runtime import docker_env
    impl = _impl(client)
    assert "left_running" not in asyncio.run(impl.probe_status())["topology"], "nothing was left"
    nothing = asyncio.run(impl.adopt_topology())
    assert nothing["ok"] is False and nothing["status"] == 404

    left = {"project_name": "probe-test", "work_dir": "/nowhere", "seeded": True, "probe_config_text": _LEFT_CONFIG,
            "url_of": {"L": "http://127.0.0.1:7521", "M": "http://127.0.0.1:7525", "C": "http://127.0.0.1:7527"},
            "loci": ["L"], "memory": ["M"], "corpus": ["C"],
            "services": [], "running_count": 3, "service_total": 3}
    monkeypatch.setattr(docker_env, "adoptable_topology", lambda: dict(left))

    seen = asyncio.run(impl.probe_status())["topology"]
    assert seen["managed"] is False, "it is not this Probe's yet"
    assert seen["left_running"]["project_name"] == "probe-test" and seen["left_running"]["seeded"] is True
    assert seen["left_running"]["running_count"] == 3 and "adopt_topology" in seen["left_running"]["say"]

    took = asyncio.run(impl.adopt_topology())
    assert took["ok"] is True and took["adopted"] == "probe-test" and took["seeded"] is True
    ts = client.app.state.topology_state
    assert ts["adopted"] is True and ts["seeded"] is True and client.app.state.compiled_topology is not None
    again = asyncio.run(impl.adopt_topology())
    assert again["ok"] is False and "already attached" in again["error"]


def test_an_activation_counts_the_lints_notes_by_kind():
    said = "paraphrase - the query shares no words with its answer by design"
    many = [f"[L] questions[{i}] (loci) 'what is thing {i}': {said}" for i in range(14)]
    few = [f"[C] questions[{i}] (corpus) \"it's: thing {i}\": {said}" for i in range(3)]
    plain = "live-import node(s) ['L'] were SKIPPED by the lint"
    got = tool_mod._brief_activation({"ok": True, "lint": {"ok": True, "notes": many + few + [plain]}})
    assert got["lint"]["notes_counted"] == 18
    assert got["lint"]["notes"] == [
        f"[L] 14 loci questions (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, ...): {said}", *few, plain], \
        "four or more become a line; fewer stand as they were written; a note about no question is untouched"
    short = {"ok": True, "lint": {"ok": True, "notes": many[:5]}}
    assert tool_mod._brief_activation(short) is short, "a short list is not worth counting"
    assert tool_mod._brief_activation({"ok": False, "error": "x"}) == {"ok": False, "error": "x"}
