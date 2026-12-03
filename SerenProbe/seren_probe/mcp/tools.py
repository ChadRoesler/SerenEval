"""
seren_probe.mcp.tools
═════════════════════

MCP tools for SerenProbe. A connected model can stand a topology up, score it,
sweep its knobs, and read the ledger back - the whole bench, without curl.

Tool roster:
    READ (instant)
    probe_status        - is a pod up, which config is active, what job is running
    probe_progress      - the live per-store X/Y board and the current/last job
    list_runs           - the ledger, newest first
    get_run             - one run's numbers
    compare_runs        - two runs side by side, movers first
    regrade_plan        - what a regrade would sweep, resolved, not run
    capture_status      - which corpora have a capture, and whether it is stale
    list_bundles        - installed .iqz bundles and their configs
    get_eval_results    - the latest eval's results, lean
    get_store_config    - what the eval would run against

    ACT
    activate_config     - make one of a bundle's configs the active ProbeConfig
    adopt_topology      - take back a pod a restarted Probe left running, as it is
    start_topology      - JOB: compose up the active config, health-gated
    run_evaluation      - JOB: seed (first time) and score the running pod
    run_capture         - JOB: one read-only /search pass per corpus, frozen
    run_regrade         - JOB: sweep the config's CorpusRegrades sets
    stop_topology       - tear the pod down; you must name it

    There is no delete over MCP - not a run, not a bundle, not the results. The
    ledger is the history this whole surface exists to make readable; losing a
    row to a model's slip is the one mistake here that cannot be re-run. The
    viewer has the delete buttons, for when a person means it.

ONE IMPLEMENTATION, CALLED IN-PROCESS. Every tool except the three originals
calls Probe's OWN route through an in-process ASGI call (inprocess.py): no socket, the
same app, the same middleware, the same guards, the same ledger write. The
routes hold the logic (regrade's engine routing, the capture staleness rules,
the bundle activation) and a second copy of it here would be out of date the
day after it was written - the reason the Workbench passes tools through
rather than describing them, and the reason run_evaluation already shared
runtime.eval_run with POST /eval/run (see below).

JOBS, BECAUSE A CALL HAS A CLOCK AND AN EVAL DOES NOT. A topology eval takes
hours; the Workbench gives one tool call five minutes. A long route awaited
inside the MCP handler would be cancelled when the caller hung up, and the
cancellation lands AFTER the worker thread started and BEFORE the ledger
write - the run finishes into nothing. So the long ones are started as a task
on the app's own loop, held on app.state (not on the request), and return a
job id at once; probe_progress reads it. `wait_seconds` lets a short one come
back inline (capped under the Workbench's call timeout).

ONE JOB AT A TIME, the same rule progress.py states for the whole app: a
second seed/eval would race the first one's writes. A job refuses while
another MCP job runs, and while the progress board shows unfinished rows -
which is how an eval or regrade started from the dashboard is seen. A
dashboard spin-up writes no progress rows, so that one is not seen; said
here rather than discovered.

WHAT THIS USED TO DO, so it is not put back: run_evaluation imported
`run_live_evaluation` from live_eval - the retired fixed-five-store evaluator
that SEEDED the operator's real stores if it found them empty. That function
was deleted for exactly that reason; the import stayed, so every MCP call was
an ImportError, and no test touched this class. Both doors now go through
runtime.eval_run, so the topology-only rule and the seed guard hold here by
construction rather than by a second copy of the code.
"""
from __future__ import annotations

import asyncio
import logging
import re
import time
import uuid
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Optional

from ..runtime.eval_run import (
    EvalFailed, EvalInputError, NoTopologyRunning, configured_store_count, lean,
    run_topology_eval,
)

if TYPE_CHECKING:   # the SDK is the [mcp] extra; the impl itself never needs it
    from mcp.server.fastmcp import FastMCP

logger = logging.getLogger(__name__)

# Under the Workbench's 300 s per-call ceiling (seren_workbench.upstream
# CALL_TIMEOUT), with room for the hop: a wait that outlives the caller is the
# cancelled-handler problem the jobs exist to avoid.
MAX_WAIT_SECONDS = 240
JOBS_KEPT = 10          # finished jobs remembered for probe_progress
# A live run moves the board at least every few minutes: seeding bumps per
# item, a live regrade combo pulses q_done per question. Thirty minutes of
# stillness with rows open is a run that died and left them.
BOARD_STILL_SECONDS = 1800


class _Busy(Exception):
    pass


class ProbeToolImpl:
    """The tool implementations, callable via FastMCP (in production) and
    directly (in tests). Holds the app's state object - the SAME one the
    routes read and write - so results scored over MCP show on the dashboard
    and results scored from the dashboard are readable over MCP. Holds the app
    itself too, for the in-process route calls; without it only the three
    original tools work.

    (A private dict of references used to stand in for this. The route
    REPLACES app.state.eval_results on every run rather than mutating it, so
    the dict's reference went stale after the first eval and get_eval_results
    returned the empty seed forever.)
    """

    def __init__(self, app_state: Any, app: Any = None) -> None:
        self.app_state = app_state
        self.app = app

    # ══ plumbing ═══════════════════════════════════════════════════════════
    async def _route(self, method: str, path: str, *, params: Optional[dict] = None,
                     json: Any = None) -> dict:
        """Call one of Probe's own routes in-process. Returns the route's JSON;
        a 4xx/5xx becomes {"ok": false, "status", "error"} with the route's
        own detail, which is already written for whoever has to act on it."""
        if self.app is None:
            return {"ok": False, "error": "this tool needs the app (ProbeToolImpl(app.state, app))"}
        from . import inprocess
        headers = {}
        cfg = getattr(self.app_state, "config", None)
        try:
            bearer = cfg.server.resolve_bearer() if cfg is not None else None
        except Exception:      # noqa: BLE001 - no bearer is a config the middleware allows
            bearer = None
        if bearer:
            headers["Authorization"] = f"Bearer {bearer}"
        status, body = await inprocess.call(self.app, method, path, params=params,
                                            json=json, headers=headers)
        if status >= 400:
            detail = body.get("detail", body) if isinstance(body, dict) else body
            return {"ok": False, "status": status, "error": detail}
        return body if isinstance(body, dict) else {"ok": True, "body": body}

    @staticmethod
    def _id(value: str) -> str:
        from .inprocess import segment
        return segment(value)

    def _jobs(self) -> dict:
        jobs = getattr(self.app_state, "mcp_jobs", None)
        if jobs is None:
            jobs = {}
            self.app_state.mcp_jobs = jobs
        return jobs

    def _running_job(self) -> Optional[dict]:
        for j in self._jobs().values():
            if j["state"] == "running":
                return j
        return None

    def _busy_reason(self) -> str:
        j = self._running_job()
        if j:
            return f"job {j['id']} ({j['kind']}) is still running - probe_progress shows it"
        from ..runtime import progress
        open_rows = [n for n, row in progress.snapshot().items() if not row.get("done")]
        still = progress.seconds_since_change()
        # Open rows on a board that has not moved for half an hour are a run
        # that died between stores, not a run in progress: they would otherwise
        # hold the bench shut until the dashboard's next run cleared them.
        if open_rows and still is not None and still < BOARD_STILL_SECONDS:
            return (f"something is already running from the dashboard ({len(open_rows)} store(s) "
                    f"unfinished on the progress board, e.g. {open_rows[0]}) - one operation at a time")
        return ""

    @staticmethod
    def _view(job: dict) -> dict:
        out = {k: v for k, v in job.items() if not k.startswith("_")}
        end = job.get("finished_at") or time.time()
        out["elapsed_s"] = round(end - job["started_at"], 1)
        return out

    async def _start_job(self, kind: str, work: Callable[[], Awaitable[dict]],
                         summarize: Callable[[dict], dict], wait_seconds: int,
                         params: Optional[dict] = None) -> dict:
        why = self._busy_reason()
        if why:
            return {"ok": False, "error": f"not started: {why}"}
        jobs = self._jobs()
        job = {"id": uuid.uuid4().hex[:10], "kind": kind, "state": "running",
               "params": params or {}, "started_at": time.time()}

        async def _run():
            try:
                body = await work()
                if isinstance(body, dict) and body.get("ok") is False:
                    job.update(state="failed", error=body.get("error"), status=body.get("status"))
                else:
                    job.update(state="done", outcome=summarize(body if isinstance(body, dict) else {}))
            except Exception as exc:      # noqa: BLE001 - a job reports, never raises into the loop
                logger.exception("mcp job %s (%s) failed", job["id"], kind)
                job.update(state="failed", error=f"{type(exc).__name__}: {exc}")
            finally:
                job["finished_at"] = time.time()

        # Held on app.state, not the request: the task must outlive the call.
        job["_task"] = asyncio.get_running_loop().create_task(_run())
        jobs[job["id"]] = job
        done = [j for j in jobs.values() if j["state"] != "running"]
        for old in sorted(done, key=lambda j: j["started_at"])[:-JOBS_KEPT or None]:
            jobs.pop(old["id"], None)

        wait = max(0, min(int(wait_seconds or 0), MAX_WAIT_SECONDS))
        if wait:
            try:
                await asyncio.wait_for(asyncio.shield(job["_task"]), timeout=wait)
            except asyncio.TimeoutError:
                pass
        view = self._view(job)
        if job["state"] == "running":
            view["note"] = ("started in the background; probe_progress shows how far along it is "
                            "and its outcome when it ends")
        return {"ok": job["state"] != "failed", "job": view}

    # ══ the three originals ════════════════════════════════════════════════
    def get_eval_results(self) -> dict:
        """The latest evaluation results, lean (per-question detail is on the
        dashboard's drill-down, not here). Empty if nothing has been scored in
        this process yet. For any earlier run, list_runs and get_run."""
        cached = getattr(self.app_state, "eval_results", None)
        if cached:
            return lean(cached)
        return {"stores": {}, "query_count": 0, "date": ""}

    def get_store_config(self) -> dict:
        """What the eval would run against: whether a topology is up and which
        stores it holds, plus the operator-typed live-store URLs (usually
        empty; the topology path never reads them)."""
        scfg = dict(getattr(self.app_state, "store_config", None) or {})
        ts = getattr(self.app_state, "topology_state", None) or {}
        url_of = ts.get("url_of") if isinstance(ts, dict) else None
        return {
            "topology_running": bool(ts and getattr(self.app_state, "compiled_topology", None)),
            "topology_project": ts.get("project_name", "") if isinstance(ts, dict) else "",
            "topology_stores": sorted(url_of.keys()) if isinstance(url_of, dict) else [],
            "seeded": bool(ts.get("seeded")) if isinstance(ts, dict) else False,
            "stores": configured_store_count(scfg),
            **scfg,
        }

    async def run_evaluation(self, reseed: bool = False,
                             max_parallel_stores: int = 8,
                             max_parallel_questions: int = 1,
                             wait_seconds: int = 0, note: str = "") -> dict:
        """Score every store in the running topology against the active
        ProbeConfig's questions. A JOB: returns a job id at once (or the
        outcome, if it finishes within wait_seconds, max 240); probe_progress
        follows it, and the finished run lands in the ledger (its run_id is in
        the outcome; get_run for the numbers). Refuses when no topology is up:
        Probe never evaluates - or seeds - stores it did not start itself. The
        first eval on a fresh pod seeds it; after that it scores as-is. Pass
        reseed=true only to stack a SECOND copy of the corpus on purpose -
        seeding is additive. Hours on a big corpus. `note` is kept on the run
        in the ledger: say what this run is FOR ("flat word score against
        bm25"), because a month on the numbers alone will not.
        """
        if not (getattr(self.app_state, "topology_state", None)
                and getattr(self.app_state, "compiled_topology", None)):
            return {"ok": False, "error": str(NoTopologyRunning())}
        body = {"reseed": bool(reseed),
                "max_parallel_stores": int(max_parallel_stores),
                "max_parallel_questions": int(max_parallel_questions),
                "note": str(note or "")}

        async def work() -> dict:
            try:
                results = await run_topology_eval(self.app_state, body)
            except NoTopologyRunning as exc:
                return {"ok": False, "error": str(exc)}
            except EvalInputError as exc:
                return {"ok": False, "error": {"message": "eval inputs could not be resolved",
                                               "detail": exc.detail}}
            except EvalFailed as exc:
                return {"ok": False, "error": f"evaluation failed: {exc}"}
            return {"ok": True, "results": lean(results)}

        return await self._start_job("evaluation", work, _summarize_eval, wait_seconds, body)

    # ══ reads ══════════════════════════════════════════════════════════════
    async def probe_status(self) -> dict:
        """Where the bench stands, in one call: whether a pod is up (its
        project name, stores, whether it is seeded), which ProbeConfig is
        active and which bundle it came from, the MCP job running now (if
        any), and whether anything else is mid-flight on the progress board."""
        docker = await self._route("GET", "/docker/status")
        if isinstance(docker, dict) and not docker.get("managed"):
            # A restart empties this Probe's memory of its pod, not Docker. "Nothing
            # exists" was the whole answer here while four containers held a seeded
            # copy of a store (3 Dec 2026); the next step from there is a rebuild and
            # a reseed nobody needed.
            left = await self._route("GET", "/docker/adoptable")
            if isinstance(left, dict) and left.get("adoptable"):
                docker = {**docker, "left_running": {
                    **{k: left.get(k) for k in ("project_name", "running_count", "service_total", "seeded",
                                                "has_config", "loci", "memory", "corpus")},
                    "say": ("a pod this Probe started before it was restarted is still up. adopt_topology "
                            "takes it back as it is: no rebuild, no reseed.")}}
        src = getattr(self.app_state, "probe_config_source", None) or {}
        has_text = bool(getattr(self.app_state, "probe_config_text", None))
        from ..runtime import progress
        rows = progress.snapshot()
        job = self._running_job()
        return {
            "topology": docker,
            "active_config": ({"bundle": src.get("bundle"), "config": src.get("config_name"),
                               "edited": bool(src.get("edited"))} if src
                              else {"uploaded": True} if has_text else None),
            "job": self._view(job) if job else None,
            "progress_open": sorted(n for n, r in rows.items() if not r.get("done")),
            "busy": self._busy_reason() or None,
        }

    async def probe_progress(self) -> dict:
        """The live board: each store's X/Y and phase (seed, eval, regrade
        combo), the stores scored so far with their headline numbers, and the
        MCP jobs - the running one and the last few finished, each with its
        outcome or its error. Poll this while a job runs."""
        from ..runtime import progress
        parts = progress.partials()
        heads = {n: {k: v for k, v in snap.items() if k != "q_detail" and not isinstance(v, (list, dict))}
                 for n, snap in (parts or {}).items() if isinstance(snap, dict)}
        jobs = sorted(self._jobs().values(), key=lambda j: j["started_at"], reverse=True)
        return {"stores": progress.snapshot(), "scored_so_far": heads,
                "jobs": [self._view(j) for j in jobs]}

    async def list_runs(self, kind: str = "", bundle: str = "", config: str = "",
                        limit: int = 20, full: bool = False) -> dict:
        """The run ledger, newest first: every eval and regrade sweep this
        Probe has kept, each with its id, kind, config and bundle, question
        hash, versions, duration, note, and its scores per store: hit rate,
        MRR, nDCG, and where graded docket coverage, stale rate and the
        empty-question pass rate, enough to say which run was good. Filters
        are exact; kind is "eval" or "regrade". full=true gives every metric
        of every store. get_run for one run's numbers, compare_runs for two."""
        params = {"limit": int(limit)}
        for k, v in (("kind", kind), ("bundle", bundle), ("config", config)):
            if v:
                params[k] = v
        got = await self._route("GET", "/eval/runs", params=params)
        if full or not isinstance(got.get("runs"), list):
            return got
        return {**got, "runs": [_brief_run(r) for r in got["runs"]]}

    async def get_run(self, run_id: str, detail: bool = False) -> dict:
        """One run from the ledger: its record, each store's aggregate scores
        and its per-tag table. detail=true adds the per-question arrays (a
        number per question per metric, for every store): large on a big run.
        The drill-down rows stay on disk either way."""
        try:
            rid = self._id(run_id)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        return await self._route("GET", f"/eval/runs/{rid}", params=None if detail else {"slim": "true"})

    async def compare_runs(self, a: str, b: str, full: bool = False) -> dict:
        """Two runs side by side (a is the before, b the after), as what
        MOVED: every metric of every store both runs scored whose value
        changed, largest first, and per tag the within-k shares that changed.
        `unchanged` names the stores that scored the same on everything;
        only_in_a / only_in_b name the stores one run had and the other did
        not, which are not compared at all. same_questions - if false, the two
        runs asked different questions and their deltas describe different
        experiments. full=true gives every metric of every store."""
        got = await self._route("GET", "/eval/compare", params={"a": a, "b": b})
        return got if full or "stores" not in got else _brief_compare(got)

    async def regrade_plan(self) -> dict:
        """What run_regrade WOULD sweep against the active config, resolved by
        the same code the sweep uses: per corpus, its sets (inherited or its
        own), the knobs and the combos, and why a corpus is skipped. Touches
        nothing. Read it before a sweep that could take the afternoon."""
        return await self._route("GET", "/eval/regrade/plan")

    async def capture_status(self) -> dict:
        """Which corpora have a saved capture and whether each is still good:
        stale if the stores were reseeded after it or the question set has
        changed. A stale capture is not replayed; the sweep re-captures."""
        return await self._route("GET", "/eval/capture/status")

    async def list_bundles(self) -> dict:
        """The installed .iqz bundles, newest first: each one's id, its
        configs (the names activate_config takes) and how many runs in the
        ledger name it."""
        return await self._route("GET", "/bundles")

    # ══ acts ═══════════════════════════════════════════════════════════════
    async def activate_config(self, bundle_id: str, config: str = "", full: bool = False) -> dict:
        """Make one of a bundle's configs the active ProbeConfig (config may be
        left out when the bundle holds exactly one). The choice survives a
        Probe restart. A running pod with the SAME stores and wiring takes the
        new config at once: its questions, seeds and regrade sets, and each
        corpus's Config pushed to its container (`hot_swap` in the answer says
        what was done; no restart, no reseed). A pod whose structure differs is
        left alone, and `hot_swap` says to stop it and start_topology. The
        lint's notes come back counted by kind; full=true gives every line."""
        try:
            bid = self._id(bundle_id)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        body = {"config": config} if config else {}
        got = await self._route("POST", f"/bundles/{bid}/activate", json=body)
        return got if full else _brief_activation(got)

    async def adopt_topology(self) -> dict:
        """Take back a pod that outlived a Probe restart (probe_status shows it
        as left_running). No build and no reseed: the containers already hold
        their data, and the config the pod was last given is compiled again,
        so its questions and knobs are live. Refuses when a pod is already
        attached, when nothing is up, or when the pod's config was never
        saved. Starts nothing and stops nothing."""
        if getattr(self.app_state, "topology_state", None):
            return {"ok": False, "error": "a topology is already attached to this Probe; nothing to adopt"}
        return await self._route("POST", "/docker/adopt", json={})

    async def start_topology(self, build: bool = True, wait_seconds: int = 0) -> dict:
        """Stand up the active ProbeConfig's whole topology with docker compose
        (ports 7520+, never the live family's) and health-gate every store. A
        JOB: minutes with a build. A compile error comes back as the job's
        error, naming the node and the fix, before any container starts. The
        pod starts empty; the first run_evaluation seeds it. build=false skips
        the image build when the images are current."""
        ts = getattr(self.app_state, "topology_state", None)
        if ts:
            return {"ok": False, "error": (f"a topology is already up ({ts.get('project_name')}); "
                                           "stop_topology first, or evaluate the one that is running")}
        body = {"build": bool(build)}
        return await self._start_job(
            "start_topology", lambda: self._route("POST", "/docker/start", json=body),
            _summarize_start, wait_seconds, body)

    async def run_capture(self, corpus: str = "", wait_seconds: int = 0) -> dict:
        """Capture now, sweep later: one read-only /search pass over each
        eligible corpus's member stores, frozen to disk with the question set's
        fingerprint, so run_regrade replays it instead of hitting containers.
        corpus limits it to one (re-capture just the one you reseeded). A JOB."""
        body = {"corpus": corpus} if corpus else {}
        return await self._start_job(
            "capture", lambda: self._route("POST", "/eval/capture", json=body),
            _summarize_capture, wait_seconds, body)

    async def run_regrade(self, mode: str = "auto", corpus: str = "",
                          sort_by: str = "docket_coverage", k: int = 10,
                          wait_seconds: int = 0) -> dict:
        """Sweep the active config's CorpusRegrades sets against the running
        pod's corpora. A JOB; the sweep lands in the ledger as a regrade run.
        mode: auto (pure-fusion sets replay a capture in seconds, hops/edges
        sets go live, which is ~minutes per combo), capture (refused for
        hops/edges sets), live (everything end to end, slow). corpus limits it
        to one. sort_by defaults to docket_coverage, the Callosum's mission
        metric. regrade_plan first to see what it will cost."""
        body: dict = {"mode": mode, "sort_by": sort_by, "k": int(k)}
        if corpus:
            body["corpus"] = corpus
        return await self._start_job(
            "regrade", lambda: self._route("POST", "/eval/regrade", json=body),
            _summarize_regrade, wait_seconds, body)

    async def stop_topology(self, project_name: str) -> dict:
        """Tear the running pod down with docker compose. Its stores and their
        seeded data go with it; standing it up again means a fresh seed, which
        can be hours. Name the pod you mean (probe_status shows its
        project_name): a mismatch is refused, and so is a stop while anything
        is running against it."""
        ts = getattr(self.app_state, "topology_state", None)
        if not ts:
            return {"ok": False, "error": "no topology is attached to this Probe; nothing to stop"}
        running = ts.get("project_name", "")
        if project_name != running:
            return {"ok": False, "error": (f"the running pod is {running!r}, not {project_name!r}; "
                                           "name the one you mean")}
        why = self._busy_reason()
        if why:
            return {"ok": False, "error": f"not stopped: {why}"}
        return await self._route("POST", "/docker/stop", json={})


# ══ outcomes: what a finished job says, small; the ledger holds the rest ══════
# What a run list shows per store: the scores that say whether a run was good.
# Every other metric is one get_run away.
_BRIEF_METRICS = ("hit_rate", "mrr", "ndcg", "docket_coverage", "stale_rate", "empty_pass_rate")


def _brief_run(run: dict) -> dict:
    """A ledger row for a list: its scores cut to the few that matter, rounded,
    and without the list of store names the scores already carry."""
    if not isinstance(run, dict):
        return run
    head = run.get("headline") if isinstance(run.get("headline"), dict) else {}
    scores = {store: {m: round(float(v), 3) for m in _BRIEF_METRICS if isinstance((v := (ms or {}).get(m)), (int, float))}
              for store, ms in head.items()}
    return {**{k: v for k, v in run.items() if k not in ("headline", "stores")}, "scores": scores}


_NOTE_ABOUT_A_QUESTION = re.compile(r"^(\[[^\]]+\]) questions\[(\d+)\] \((\w+)\) (.*)$", re.S)


def _brief_activation(got: dict) -> dict:
    """An activation with the lint's notes counted by kind. The lint writes one
    note per question per store it is asked of, and a paraphrase set brings the
    same sentence seventy times: several thousand tokens to say "36 questions
    are paraphrases". A note said about four questions or more becomes one line
    naming who it was said to, how many, and which questions; the rest stand."""
    lint = got.get("lint") if isinstance(got, dict) else None
    notes = lint.get("notes") if isinstance(lint, dict) else None
    if not isinstance(notes, list) or len(notes) < 8:
        return got
    groups: dict[tuple, list[tuple[str, str]]] = {}      # (said to, asks, what was said) -> [(question number, the note)]
    order: list = []
    for note in notes:
        m = _NOTE_ABOUT_A_QUESTION.match(note) if isinstance(note, str) else None
        cut = max(m.group(4).rfind("': "), m.group(4).rfind('": ')) if m else -1
        if cut < 0:
            order.append(note)
            continue
        key = (m.group(1), m.group(3), m.group(4)[cut + 3:])
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append((m.group(2), note))
    out: list = []
    for item in order:
        if not isinstance(item, tuple):
            out.append(item)
        elif len(groups[item]) < 4:
            out.extend(note for _num, note in groups[item])
        else:
            who, asks, said = item
            nums = [num for num, _note in groups[item]]
            out.append(f"{who} {len(nums)} {asks} questions ({', '.join(nums[:12])}"
                       f"{', ...' if len(nums) > 12 else ''}): {said}")
    return {**got, "lint": {**lint, "notes": out, "notes_counted": len(notes)}}


def _brief_compare(c: dict) -> dict:
    """A compare as what moved. The route's answer carries both runs' whole
    headlines and every metric of every store, delta or no delta: several
    hundred lines to say that nothing changed."""
    def who(run: dict) -> dict:
        return {k: run.get(k) for k in ("id", "kind", "started_at", "config_name", "bundle", "note",
                                        "question_count", "question_hash", "probe_version", "versions")}
    a, b = c.get("a") or {}, c.get("b") or {}
    sa, sb = set(a.get("stores") or []), set(b.get("stores") or [])
    r = lambda v: round(float(v), 4)                                                       # noqa: E731
    moved: dict[str, dict] = {}
    for store, metrics in (c.get("stores") or {}).items():
        diff = {m: {"a": r(v["a"]), "b": r(v["b"]), "delta": r(v["delta"])}
                for m, v in metrics.items() if abs(v.get("delta") or 0.0) > 1e-9}
        if diff:
            moved[store] = dict(sorted(diff.items(), key=lambda kv: -abs(kv[1]["delta"])))
    tags = {store: {t: v for t, v in rows.items() if abs(v.get("delta") or 0.0) > 1e-9}
            for store, rows in (c.get("by_tag") or {}).items()}
    return {"a": who(a), "b": who(b), "same_questions": c.get("same_questions"),
            "moved": moved, "unchanged": sorted(set(c.get("stores") or {}) - set(moved)),
            "only_in_a": sorted(sa - sb), "only_in_b": sorted(sb - sa),
            "by_tag_moved": {s: t for s, t in tags.items() if t}}


def _summarize_eval(body: dict) -> dict:
    res = body.get("results") or {}
    stores = res.get("stores") or {}
    out = {"run_id": res.get("run_id"), "query_count": res.get("query_count"),
           "stores": sorted(stores), "errors": sorted(n for n, s in stores.items()
                                                      if isinstance(s, dict) and s.get("error"))}
    for k in ("seed_skipped", "resolve_warnings"):
        if res.get(k):
            out[k] = res[k]
    out["next"] = "get_run(run_id) for the numbers; compare_runs against an earlier run"
    return out


def _summarize_regrade(body: dict) -> dict:
    res = body.get("results") or {}
    out = {"run_id": res.get("run_id"), "engines": res.get("engines"),
           "corpora": [c.get("corpus") for c in res.get("corpora") or []],
           "sets": res.get("set_names"), "question_count": res.get("question_count")}
    for k in ("engine_note", "stale_captures"):
        if res.get(k):
            out[k] = res[k]
    out["next"] = "get_run(run_id) for the sweep's tables"
    return out


def _summarize_capture(body: dict) -> dict:
    return {k: body[k] for k in ("captured", "question_hash", "note") if k in body}


def _summarize_start(body: dict) -> dict:
    logs = body.get("logs") or []
    return {"stores": body.get("stores"), "loci": body.get("loci"), "memory": body.get("memory"),
            "corpus": body.get("corpus"), "warnings": body.get("warnings"),
            "log_tail": logs[-15:] if isinstance(logs, list) else logs}


TOOL_NAMES = (
    "probe_status", "probe_progress", "list_runs", "get_run", "compare_runs",
    "regrade_plan", "capture_status", "list_bundles", "get_eval_results", "get_store_config",
    "activate_config", "adopt_topology", "start_topology", "run_evaluation", "run_capture", "run_regrade",
    "stop_topology",
)


def register_tools(mcp: "FastMCP", impl: ProbeToolImpl) -> None:
    """Wire every tool in TOOL_NAMES onto a FastMCP instance; the method's
    docstring is the description a model reads."""
    for name in TOOL_NAMES:
        mcp.tool(name=name)(getattr(impl, name))
