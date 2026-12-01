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
    prog = asyncio.run(impl.probe_progress())
    assert prog["jobs"][0]["id"] == out["job"]["id"] and prog["jobs"][0]["state"] == "done"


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
