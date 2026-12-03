"""
Eval routes - /eval/results, /eval/run.

Runs evaluations against live stores and returns metrics. Results cached
in app.state for the viewer to read.
"""
from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Request

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/eval", tags=["eval"])


# The one implementation of "run the eval" lives in runtime.eval_run; the MCP
# tool calls the same function. `_lean` keeps its old name for the callers here.
from ..runtime.eval_run import (   # noqa: E402
    EvalFailed, EvalInputError, NoTopologyRunning, lean as _lean, run_topology_eval,
)


@router.get("/results")
async def get_eval_results(request: Request):
    """The last eval's results - from memory, or rehydrated from disk.

    THE FALLBACK IS THE POINT. Results used to live only in app.state, so a restart
    or an adopt returned {} and the viewer rendered "not yet seeded/evaluated" about
    a pod that had been fully scored. The app didn't know, and said something
    definite anyway -- the same class of mistake as grading against a missing answer
    key, and it sends you to re-run an hour of work you already have.

    Rehydrating HERE rather than in the adopt route covers every way app.state can
    end up empty (restart, adopt, a worker recycle) in one place, instead of one fix
    per entry point and a new gap the next time someone adds another.

    Guarded by project name: results belong to the pod that produced them, and a
    different fleet's numbers are worse than none.
    """
    cached = request.app.state.eval_results
    if cached:
        return _lean(cached)
    ts = getattr(request.app.state, "topology_state", None)
    topo = getattr(request.app.state, "compiled_topology", None)
    if ts and ts.get("project_name"):
        try:
            from ..runtime.docker_env import load_eval_results, eval_results_staleness
            env = load_eval_results(ts["project_name"])
        except Exception as exc:      # noqa: BLE001 - a convenience read, never fatal
            logger.warning("could not rehydrate eval results: %s", exc)
            env = None
        if env:
            # DISCARD, don't warn-and-show. A stale capture is excluded and silently
            # re-captured because that is cheap and recoverable; an eval result is an
            # HOUR of work that cannot be silently recomputed, so the honest move is to
            # get out of the way and let the operator decide to re-run. Results that
            # describe a fleet which no longer exists are not degraded data -- they are
            # a DIFFERENT fleet's data, and showing them with a caveat invites reading
            # them anyway.
            fp = qh = ""
            if topo is not None:
                try:
                    from ..core.topology import topology_fingerprint
                    from ..core.resolve import resolve_eval_inputs
                    from ..runtime import regrade as _rg
                    fp = topology_fingerprint(topo)
                    qh = _rg.corpus_question_hash(resolve_eval_inputs(topo, {}).questions)
                except Exception:      # noqa: BLE001 - unknown means "don't judge on it"
                    pass
            why = eval_results_staleness(env, fp, ts.get("seeded_at", ""), qh)
            if why:
                logger.info("discarding saved eval results: %s", why)
                try:
                    from ..runtime.docker_env import clear_eval_results
                    clear_eval_results()
                except Exception:      # noqa: BLE001
                    pass
                return {"stores": {}, "query_count": 0, "date": "", "discarded": why}
            # `restored` is not decoration. "Scored in this process" and "scored
            # earlier, read back off disk" are different confidence levels, and the
            # viewer says so rather than presenting a rehydrated table as live.
            results = {**env["results"], "restored": True,
                       "restored_at": env.get("saved_at", "")}
            request.app.state.eval_results = results     # app.state keeps the FULL object
            return _lean(results)                        # the wire gets the lean one
    return {"stores": {}, "query_count": 0, "date": ""}


@router.get("/runs")
async def list_runs(request: Request, kind: str | None = None, bundle: str | None = None,
                    config: str | None = None, question_hash: str | None = None, limit: int = 100):
    """The ledger, newest first: every eval and regrade sweep this Probe has
    kept. Filters are exact. Each row is the run without its results; fetch one
    by id for those."""
    from ..runtime import ledger
    rows = ledger.list_runs(kind=kind, bundle=bundle, config_name=config,
                            question_hash=question_hash, limit=limit)
    return {"count": len(rows), "runs": rows}


@router.get("/runs/{run_id}")
async def get_run(request: Request, run_id: str, slim: bool = False):
    """One run: the record with its results leaned for the wire (the drill-down
    rows stay on disk) and its per-tag table. slim=true also leaves out the
    per-question arrays and the repeated docket blocks: the aggregates only."""
    from ..runtime import ledger
    rec = ledger.load_run(run_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"no run {run_id!r}")
    results = rec.get("results") or {}
    return {**rec, "results": ledger.slim(results) if slim else _lean(results)}


@router.get("/runs/{run_id}/detail/{store}")
async def get_run_detail(request: Request, run_id: str, store: str):
    """Per-question drill-down for one store of a KEPT run: what /eval/detail
    answers for the latest eval, read from the run's own file. A run keeps every
    question's rank and the docket that came back; until this route only the
    latest eval's could be opened, so a run in the ledger showed its scores and
    never which questions made them (2 Dec 2026)."""
    from ..runtime import ledger
    rec = ledger.load_run(run_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"no run {run_id!r}")
    results = rec.get("results") if isinstance(rec.get("results"), dict) else {}
    out = _store_detail(results.get("stores") or {}, store, "this run did not score it")
    return {**out, "run_id": rec.get("id"), "run_started_at": rec.get("started_at")}


@router.delete("/runs/{run_id}")
async def delete_run(request: Request, run_id: str):
    from ..runtime import ledger
    if not ledger.delete_run(run_id):
        raise HTTPException(status_code=404, detail=f"no run {run_id!r}")
    return {"ok": True, "deleted": run_id}


@router.get("/compare")
async def compare_runs(request: Request, a: str, b: str):
    """Two runs side by side: per-store metric deltas, per-tag within-k deltas,
    the movers first, and whether the question sets match (if not, the numbers
    describe different experiments and it says so)."""
    from ..runtime import ledger
    ra, rb = ledger.load_run(a), ledger.load_run(b)
    missing = [x for x, r in ((a, ra), (b, rb)) if r is None]
    if missing:
        raise HTTPException(status_code=404, detail=f"no run {missing[0]!r}")
    return ledger.compare_runs(ra, rb)


@router.delete("/results")
async def delete_eval_results(request: Request):
    """Throw the saved eval away on purpose.

    The automatic checks catch the changes they can SEE. They cannot see a rebuilt
    image at the same version pin, or edited seed CONTENT behind an unchanged path,
    or any of the reasons an operator simply knows the numbers are junk. Without
    this the only way to clear a cache file is to tear down the pod, which is a
    terrible trade for a stale JSON.
    """
    from ..runtime.docker_env import clear_eval_results
    request.app.state.eval_results = {}
    clear_eval_results()
    return {"ok": True}


@router.get("/progress")
async def get_eval_progress():
    """Live X/Y status per store for the Eval table's status column.

    Polled from the viewer while a blocking /eval/seed or /eval/run request is
    still in flight on a SEPARATE connection -- see runtime/progress.py for why
    that split is required (the seed/run response IS the finished result; there
    is nothing to poll on that request). Returns instantly regardless of what
    the worker threads are doing, and reads {} once nothing is running.

    SHAPE IS UNCHANGED ON PURPOSE. Early per-store results live at /eval/partials
    instead of being folded in here as {"stores": ..., "partials": ...}. Wrapping
    this response would have silently emptied the status column of every caller
    already reading it -- a new feature is not a reason to break a working
    contract when a new endpoint costs nothing.
    """
    from ..runtime import progress
    return progress.snapshot()


@router.get("/partials")
async def get_eval_partials():
    """Snapshots of every store scored SO FAR in the run that is currently going.

    Lets the Eval table fill in column by column instead of staying blank for the
    length of the run. Loci columns finish in seconds; corpora are serialized and
    All-scc fans 22 containers, so without this every fast column is hostage to the
    slowest thing in the topology. Error snapshots publish too -- a container that
    died in wave 1 should be visible immediately, not after the corpora finish.

    Rows are the same shape as /eval/results rows (flags, negative_test,
    is_catchall are all attached before publishing), so the viewer can render them
    through the existing code path with no special case.

    A PEEK, NOT THE RESULT. Anything computed ACROSS stores is absent here by
    construction -- the docket with/without-edges comparison and the ground_truth
    notes cannot be computed until every column is in. An empty docket here is
    correct, not a bug. Read this to watch; read /eval/results to conclude.
    """
    from ..runtime import progress
    parts = progress.partials()
    # Same reasoning as /eval/results: strip per-question detail off the poll. Partials
    # are hit on an interval while a run is live -- shipping every column's full docket
    # on each tick is exactly the payload /eval/detail exists to avoid.
    lean = {name: ({k: v for k, v in snap.items() if k != "q_detail"}
                   if isinstance(snap, dict) else snap)
            for name, snap in (parts or {}).items()}
    return {"partials": lean}


@router.get("/detail/{store}")
async def get_eval_detail(store: str, request: Request):
    """Per-question drill-down for ONE store from the last eval: the query, where
    the expected answer ranked, and the full top-k docket that came back. Powers the
    viewer's store-detail modal, which is how you turn a score of 0.6 into "these
    are the six-in-ten that missed, and here's what outranked the right answer."

    Served separately from /eval/results ON PURPOSE -- the detail for a 22-store
    report is megabytes and /results is polled. Reads the FULL object out of
    app.state (or triggers the same disk rehydrate /results uses), so a restart or
    an adopt still opens the modal instead of lying that the pod was never scored.
    """
    results = request.app.state.eval_results
    if not (results and results.get("stores")):
        # Populate app.state via the same rehydrate path /results owns; we only want
        # the side effect (it returns the LEAN copy, which is not what we need here).
        await get_eval_results(request)
        results = request.app.state.eval_results
    return _store_detail((results or {}).get("stores") or {}, store, "run an eval first")


def _store_detail(stores: dict, store: str, if_absent: str) -> dict:
    """One store's drill-down out of a results object: the latest eval's, or a
    kept run's. The same answer either way, so the viewer's modal opens both."""
    snap = stores.get(store)
    if not isinstance(snap, dict):
        raise HTTPException(
            status_code=404,
            detail=(f"no eval results for store {store!r} - {if_absent}, or the "
                    f"store name is stale (declared: {sorted(stores)[:20]})."))
    detail = snap.get("q_detail")
    if detail is None:
        # Scored by an older build, before per-question capture existed. Honest 409
        # instead of an empty modal that reads as "this store answered nothing".
        raise HTTPException(
            status_code=409,
            detail=(f"store {store!r} was scored before per-question detail was "
                    f"captured - re-run the eval to populate the drill-down."))
    return {
        "store": store,
        "kind": snap.get("kind"),
        "aggregate": snap.get("aggregate", {}),
        "question_count": snap.get("question_count"),
        "k": snap.get("k"),
        "error": snap.get("error"),
        "questions": detail,
    }


@router.post("/seed")
async def seed_eval(request: Request):
    """Seed the running topology's stores from the ProbeConfig -- and ONLY that.
    No scoring, no metrics. Split off from /eval/run so the Eval tab can offer
    'seed' and 'evaluate' as two separate, honest actions instead of one button
    that silently seeds on your behalf the first time you click 'evaluate'.

    Same additive-seed guard as /eval/run: a fresh pod (seeded=False) seeds; an
    already-seeded pod is a no-op unless reseed:true, because seed_from_plan
    does not clear first and reseeding stacks a second copy of the corpus.
    """
    ts = getattr(request.app.state, "topology_state", None)
    topo = getattr(request.app.state, "compiled_topology", None)
    if not (ts and topo):
        raise HTTPException(
            status_code=400,
            detail=("No topology is running - Start a topology first (Docker tab). "
                    "SerenProbe only seeds stores it spun up itself."))
    from ..core.resolve import resolve_eval_inputs
    from ..core.seed_dataset import SeedError, seed_from_plan
    from ..runtime import progress
    progress.clear_all()
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}
    try:
        ei = resolve_eval_inputs(topo, body)
    except SeedError as e:
        raise HTTPException(status_code=400, detail={
            "stage": "validate", "errors": e.errors, "warnings": e.warnings})

    ts_seeded = bool(ts.get("seeded"))
    force_reseed = bool(body.get("reseed"))
    if not ei.seed_by_store:
        return {"ok": True, "seeded": False,
                "note": "config has no seed sources - nothing to seed (stores are pre-seeded)."}
    if ts_seeded and not force_reseed:
        return {"ok": True, "seeded": False,
                "note": ("stores are already seeded - seed_from_plan is additive, so seeding "
                         "again would stack a second copy of the corpus. Pass reseed:true to "
                         "force it.")}

    # RECORD BEFORE THE WRITE, same reasoning as /eval/run: seeding is thousands of
    # blocking round-trips, and marking AFTER makes a completed side effect
    # conditional on the persistence write below succeeding too. A crash mid-seed
    # should leave a LOUD partial (seeded=True, low scores next eval), never a
    # silent stack of a second corpus on the next attempt.
    #
    # seeded_at is the reference the capture-staleness guard compares against: a
    # regrade capture OLDER than this timestamp describes data that no longer
    # exists. ISO-8601 UTC on purpose -- string comparison IS chronological
    # comparison for these, no parsing needed at the check site.
    from datetime import datetime
    ts["seeded"] = True
    ts["seeded_at"] = datetime.utcnow().isoformat()
    try:
        from ..runtime.docker_env import save_topology_state, load_topology_state
        saved = load_topology_state() or {}
        save_topology_state({**saved, **ts})
    except Exception as exc:     # noqa: BLE001
        logger.warning("could not persist seeded flag before seed-only run: %s", exc)

    try:
        from starlette.concurrency import run_in_threadpool
        from ..runtime.live_eval import post as _post, _delete as _delete_fn
        from ..runtime.write_guard import allow_targets
        allow_targets(ts["url_of"].values())
        seed_result = await run_in_threadpool(
            seed_from_plan, topo, ei.seed_by_store, ts["url_of"], _post, _delete_fn,
            max_parallel_stores=body.get("max_parallel_stores", 8), report_progress=True)

        live_import_report: dict = {}
        if any(getattr(n, "live_url", None) for n in topo.loci + topo.memory):
            from ..runtime.live_import import import_live_stores
            from ..runtime import keys as _keys
            cfg = getattr(request.app.state, "config", None)
            live_import_report = await run_in_threadpool(
                lambda: import_live_stores(topo, ts["url_of"], post=_post,      # guarded, and a draft's own budget
                                           key_of=lambda name: _keys.resolve(name, cfg)))
    except Exception as exc:
        logger.error("Seed-only run failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))

    try:
        from ..runtime.docker_env import save_topology_state, load_topology_state
        saved = load_topology_state() or {}
        save_topology_state({**saved, **ts})
    except Exception as exc:     # noqa: BLE001
        logger.warning("could not persist topology state (seeded flag) after seed-only run: %s", exc)

    result = {"ok": True, "seeded": True,
               "loci_counts": seed_result.loci_counts, "memory_counts": seed_result.memory_counts}
    if live_import_report:
        result["live_import"] = live_import_report
    if ei.warnings:
        result["resolve_warnings"] = ei.warnings
    return result


@router.post("/run")
async def run_eval(request: Request):
    """Score the topology docker_start spun up. The body may carry `reseed`,
    `max_parallel_stores`, `max_parallel_questions`, `questions`, `seed: false`.

    Everything that matters - the topology-only rule, the seed guard, the
    persist-before-eval ordering - is in runtime.eval_run.run_topology_eval,
    shared with the MCP tool. This route only translates its exceptions into
    the status codes it always returned: 400 for "nothing to score", 500 for
    "the evaluator raised".
    """
    try:
        body = await request.json()
    except Exception:
        body = {}
    try:
        results = await run_topology_eval(request.app.state, body)
    except NoTopologyRunning as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except EvalInputError as exc:
        raise HTTPException(status_code=400, detail=exc.detail)
    except EvalFailed as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    # app.state + disk hold the FULL results (with q_detail); the response is lean,
    # so the eval-complete payload isn't fat with every column's docket. The viewer
    # renders the table from this and fetches drill-down from /eval/detail on click.
    return {"ok": True, "results": _lean(results)}


@router.get("/regrade/results")
async def get_regrade_results(request: Request):
    """The last sweep's results from THIS process, so a browser reload can re-populate
    the Copy-sweep button and the per-corpus result tables without re-running the
    sweep. Unlike /eval/results this is NOT persisted to disk -- a server restart
    legitimately clears it (the containers it described may be gone), but a page
    refresh should not lose a sweep that's still sitting in memory."""
    return getattr(request.app.state, "regrade_results", None) or {}


@router.get("/regrade/plan")
async def get_regrade_plan(request: Request):
    """What a regrade WOULD sweep, resolved but not run.

    A sweep is minutes-to-hours per corpus and corpora run serially, so "which of my
    corpora are actually in this, and how many combos each" is worth answering BEFORE
    spending the afternoon rather than after. With per-corpus CorpusRegrades the answer
    stopped being readable off the config: sets are inherited, overridden by name, or
    opted out of, and that resolution happens in code. This calls the SAME resolver the
    sweep uses (sets_for_corpus), so the plan cannot disagree with what executes.

    Read-only and instant -- touches no container, turns no knob.
    """
    topo = getattr(request.app.state, "compiled_topology", None)
    if not topo:
        return {"corpora": [], "note": "No topology compiled - set an active ProbeConfig first."}
    from ..runtime.regrade_live import sets_for_corpus, compact_combos

    base = list(getattr(topo, "corpus_regrades", None) or [])
    rows, total_combos = [], 0
    for c in topo.corpus:
        if getattr(c, "is_catchall", False) or not c.stores:
            continue
        own = getattr(c, "regrades", None)
        own_names = {r.name for r in (own or [])}
        sets = sets_for_corpus(c, base)
        if not sets:
            # Say WHY it is out. "Opted out" and "nothing to inherit" look identical in
            # a table and mean completely different things -- one is a decision, the
            # other is a config gap you probably did not intend.
            rows.append({"corpus": c.name, "skipped": True, "sets": [], "combos": 0,
                         "reason": ("opted out (empty CorpusRegrades)" if own is not None
                                    else "no top-level CorpusRegrades to inherit")})
            continue
        srows, n_total = [], 1          # +1 for the baseline measurement
        for rs in sets:
            _combos = compact_combos(rs.overrides)
            n = len(_combos)
            n_total += n
            srows.append({"name": rs.name, "combos": n,
                          "source": "corpus" if rs.name in own_names else "base",
                          "knobs": {k: list(v) for k, v in rs.overrides.items()},
                          # The ACTUAL combos, not just how many. The viewer renders a
                          # skeleton row per combo so a running sweep shows every row it
                          # will eventually fill -- and it must not rebuild the product
                          # in JS to do it. compact_combos is the contract; a second
                          # implementation of it in the viewer is a second thing to go
                          # stale the next time a knob's semantics change.
                          "combo_params": _combos})
        total_combos += n_total
        # combos EXCLUDES the baseline, measured reports the total passes. They used to
        # be one number: a single-combo set displayed "2", which reads as a miscount
        # rather than "your combo plus the baseline it is measured against". Invisible
        # at 44, glaring at 2 -- and a number the operator cannot reconcile is a number
        # they stop trusting.
        rows.append({"corpus": c.name, "skipped": False, "sets": srows,
                     "combos": n_total - 1, "measured": n_total})
    return {"corpora": rows, "total_combos": total_combos,
            "swept": sum(1 for r in rows if not r["skipped"]), "corpus_count": len(rows)}


@router.post("/capture")
async def run_capture(request: Request):
    """Capture NOW, sweep later. One read-only /search pass over each eligible
    corpus's member stores, frozen to disk with a timestamp and a question-set
    fingerprint. The regrade button then replays from this file without touching a
    single container -- capture is the only part of a pure-fusion sweep that costs
    anything, so splitting it off makes regrades effectively free to repeat.

    body.corpus limits it to one corpus (re-capture just the one you reseeded).
    Eligible = has at least one pure (non-hops) set after per-corpus resolution;
    hops-only corpora get no capture because nothing can ever replay against one.
    """
    ts = getattr(request.app.state, "topology_state", None)
    topo = getattr(request.app.state, "compiled_topology", None)
    if not (ts and topo):
        raise HTTPException(status_code=400,
                            detail="No topology running - Start a topology first.")
    from ..runtime import regrade as regrade_mod
    if not regrade_mod._SCC_AVAILABLE:
        raise HTTPException(status_code=400, detail=(
            "capture-replay needs 'seren-corpus-callosum' installed host-side: "
            "pip install seren-corpus-callosum"))
    from ..core.resolve import resolve_eval_inputs
    from ..core.seed_dataset import SeedError
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}
    try:
        ei = resolve_eval_inputs(topo, body)
    except SeedError as e:
        raise HTTPException(status_code=400, detail={
            "stage": "validate", "errors": e.errors, "warnings": e.warnings})
    corpus = body.get("corpus")
    if corpus and corpus not in {c.name for c in topo.corpus}:
        raise HTTPException(status_code=400, detail=f"unknown corpus {corpus!r}")
    from ..runtime import progress
    progress.clear_all()
    try:
        captures = await regrade_mod.capture_corpora(
            topo, ts["url_of"], ei.questions,
            corpus_filter={corpus} if corpus else None, report_progress=True)
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Capture failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))
    if not captures:
        return {"ok": True, "captured": [], "note": (
            "No corpus was eligible - a capture only serves pure-fusion sets, and "
            "every corpus in scope either has none or opted out.")}
    qhash = regrade_mod.corpus_question_hash(ei.questions)
    from ..runtime.docker_env import save_corpus_captures
    save_corpus_captures(ts.get("project_name", ""), captures, qhash)
    return {"ok": True, "captured": sorted(captures), "question_hash": qhash}


@router.get("/capture/status")
async def get_capture_status(request: Request):
    """Which corpora have a saved capture, and whether each is still TRUSTWORTHY.

    Stale is decided here, in one place, by the same rules the regrade route
    enforces: (a) captured_at older than the pod's seeded_at -- the capture
    describes data that no longer exists; (b) question-hash mismatch -- the capture
    cannot answer the current questions and every miss would grade as a retrieval
    failure that never happened. The viewer renders this; it never re-derives it.
    """
    ts = getattr(request.app.state, "topology_state", None)
    topo = getattr(request.app.state, "compiled_topology", None)
    if not (ts and topo):
        return {"corpora": {}, "note": "No topology running."}
    from ..runtime.docker_env import load_corpus_captures
    env = load_corpus_captures(ts.get("project_name", ""))
    if not env:
        return {"corpora": {}, "seeded_at": ts.get("seeded_at", "")}
    qhash_now = ""
    try:
        from ..core.resolve import resolve_eval_inputs
        from ..runtime import regrade as regrade_mod
        ei = resolve_eval_inputs(topo, {})
        qhash_now = regrade_mod.corpus_question_hash(ei.questions)
    except Exception:      # noqa: BLE001 - status must never 500 over a config hiccup
        pass
    seeded_at = ts.get("seeded_at", "")
    hash_ok = (not qhash_now) or env.get("question_hash") == qhash_now
    out = {}
    for name, entry in env.get("corpora", {}).items():
        cat = entry.get("captured_at", "")
        reseeded = bool(seeded_at and cat and cat < seeded_at)
        out[name] = {
            "captured_at": cat,
            "stale": reseeded or not hash_ok,
            "reason": ("stores were reseeded after this capture" if reseeded
                       else "" if hash_ok else "question set changed since this capture")}
    return {"corpora": out, "seeded_at": seeded_at,
            "question_hash": env.get("question_hash", ""), "hash_ok": hash_ok}


@router.post("/regrade")
async def run_regrade(request: Request):
    """Roll the active ProbeConfig's CorpusRegrades sets against the running
    topology's corpora - a capture-once/replay-many SCC fusion sweep. Read-only on
    the eval containers; never touches live memory. 501 if SCC isn't importable
    host-side (regrade replays the REAL Federation to predict each knob combo)."""
    import time as _time
    _started_at = _time.time()
    ts = getattr(request.app.state, "topology_state", None)
    topo = getattr(request.app.state, "compiled_topology", None)
    if not (ts and topo):
        raise HTTPException(status_code=400,
                            detail="No topology running - Start a topology first.")
    if not getattr(topo, "corpus_regrades", None) and not any(
            getattr(c, "regrades", None) for c in topo.corpus):
        # Checks BOTH levels. A config with no top-level CorpusRegrades but per-corpus
        # sets on a few corpora is the opt-in workflow, and the old top-level-only
        # guard rejected it at the door.
        raise HTTPException(
            status_code=400,
            detail=("No CorpusRegrades sets anywhere in the active ProbeConfig - add "
                    "a top-level CorpusRegrades (applies to every corpus) or a "
                    "per-corpus one (applies to just that corpus)."))
    from ..core.resolve import resolve_eval_inputs
    from ..core.seed_dataset import SeedError
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}
    try:
        ei = resolve_eval_inputs(topo, body)
    except SeedError as e:
        raise HTTPException(status_code=400, detail={
            "stage": "validate", "errors": e.errors, "warnings": e.warnings})
    if not ei.questions:
        raise HTTPException(status_code=400,
                            detail="No questions to regrade - set a Questions in the ProbeConfig.")
    from ..runtime.regrade_live import run_live_regrade
    from starlette.concurrency import run_in_threadpool
    # Same clear_all as /eval/seed and /eval/run: a stale row from a previous,
    # unrelated operation must never bleed into this one's table.
    from ..runtime import progress
    progress.clear_all()
    try:
        # sort_by defaults to docket_coverage, NOT ndcg. Coverage is the SCC's mission
        # metric: it divides matched docket items by the number the question ASKED for,
        # so it answers "did the assembled briefing carry the ground" rather than "was
        # the ranking pretty".
        #
        # (This comment used to justify the default by claiming metrics._ndcg returns
        # 1.0 when `relevant` is empty, so an empty result set would win the sweep.
        # That was true and is not any more -- _ndcg returns 0.0 in that case now, on
        # purpose, so unscorable questions score like HR and recall instead of
        # inflating. The default stands on the reason above. There were TWO copies of
        # the stale rationale, here and in regrade_live; a duplicated explanation is a
        # duplicated chance to go stale, which is exactly what happened.)
        #
        # max_parallel_corpora defaults to 1: corpora fan into SHARED member
        # containers, so parallel sweeps contend and the contention grades as a knob
        # result. run_live_regrade serializes regardless and warns if asked otherwise;
        # the default matches the behaviour so the warning means something.
        #
        # run_in_threadpool: the sweep is dozens of BLOCKING httpx round-trips
        # (configure + search per combo per question). On the event loop it freezes
        # the entire app for the length of the sweep.
        # ENGINE SELECTION. Two engines measure the same thing at wildly different
        # cost, and neither is universally correct:
        #
        #   live    - POST /configure + re-search every question, PER COMBO. Exercises
        #             the real containers end to end, so it can sweep ANY knob. Also
        #             ~11 minutes a combo: 44 sets against one corpus is most of a day.
        #   capture - one read-only /search pass per corpus, frozen, then every combo
        #             replays the REAL Federation in-process against that capture.
        #             Seconds instead of hours, same fusion code, same hits.
        #
        # Capture-replay is faithful for every knob that only RE-FUSES candidates the
        # stores already returned: rrf_k, loci_weight, loci_floor,
        # min_per_store, fusion_mode, and n_results/fetch_multiplier up to capture_n.
        # It CANNOT reproduce hops/edges -- the /by_topic call depends on the regraded
        # packet's own ids and centre topics, so it is packet-coupled and a single
        # frozen /search cannot answer it. Sweeping hops on the fast path would return
        # confident, meaningless numbers, which is worse than being slow.
        #
        # So: auto picks capture when it is faithful and live when it is not, and says
        # which it used in the response. An explicit mode is honoured, except that
        # mode=capture with packet-coupled knobs is REFUSED rather than quietly
        # downgraded -- a caller asking for the fast path on a sweep it cannot do has a
        # wrong expectation, and a 400 corrects it where a silent fallback would not.
        mode = str(body.get("mode", "auto")).lower()
        if mode not in ("auto", "live", "capture"):
            raise HTTPException(status_code=400, detail="mode must be auto, live or capture")
        # Per-corpus button: body.corpus scopes the whole run to one corpus. Validated
        # here so a typo is a 400 naming the real corpora, not an empty result that
        # reads as "nothing to sweep".
        one_corpus = body.get("corpus")
        if one_corpus and one_corpus not in {c.name for c in topo.corpus}:
            raise HTTPException(status_code=400, detail=(
                f"unknown corpus {one_corpus!r} - declared corpora: "
                f"{sorted(c.name for c in topo.corpus)}"))
        corpus_filter = {one_corpus} if one_corpus else None

        from ..runtime.regrade_live import sets_for_corpus, is_packet_coupled
        _base = list(getattr(topo, "corpus_regrades", None) or [])
        # Scoped to the requested corpus, so `routed`/`set_names` describe THIS run
        # rather than the whole config.
        _scoped = [c for c in topo.corpus
                   if not corpus_filter or c.name in corpus_filter]
        _all_sets = [rs for c in _scoped for rs in sets_for_corpus(c, _base)]
        coupled = sorted({rs.name for rs in _all_sets if is_packet_coupled(rs)})
        pure = sorted({rs.name for rs in _all_sets if not is_packet_coupled(rs)})

        from ..runtime import regrade as regrade_mod
        scc_ok = regrade_mod._SCC_AVAILABLE

        if mode == "capture" and coupled:
            raise HTTPException(status_code=400, detail=(
                f"capture-replay cannot sweep packet-coupled sets {coupled} - they "
                f"depend on the regraded packet's own ids/topics, so a frozen /search "
                f"capture cannot reproduce them. Use mode=auto to route them to the "
                f"live engine automatically, or mode=live for everything."))
        if mode == "capture" and not scc_ok:
            raise HTTPException(status_code=400, detail=(
                "capture-replay replays the real SCC Federation and needs the "
                "'seren-corpus-callosum' package installed in this environment: "
                "pip install seren-corpus-callosum"))

        # PER-SET ROUTING, not per-run. Routing by run meant a single hops set dragged
        # every pure-fusion set onto the eight-hour path with it -- on a 4-set config
        # that is 3 sets paying the slow price for the 1 that needs it. Each set goes
        # to the only engine that can measure it faithfully, and the results merge.
        run_capture = scc_ok and pure and mode in ("auto", "capture")
        run_live = bool(coupled) if mode == "auto" else (mode == "live")
        if mode == "live":
            run_capture, run_live = False, True
        if not scc_ok and mode == "auto":
            run_capture, run_live = False, True      # no SCC: everything on live

        merged: dict[str, dict] = {}
        engines: list[str] = []

        # SAVED CAPTURES, staleness-gated HERE. A capture older than the pod's
        # seeded_at describes data that no longer exists; a question-hash mismatch
        # cannot answer the current queries. Either way it is EXCLUDED -- the engine
        # captures fresh for that corpus instead, so nothing silently replays against
        # dead data and nothing blocks. The response hollers per corpus
        # (capture_source on each result, stale_captures for the rejected).
        saved_caps: dict = {}
        stale_notes: dict = {}
        if run_capture:
            try:
                from ..runtime.docker_env import load_corpus_captures
                env = load_corpus_captures(ts.get("project_name", ""))
                if env:
                    qhash_now = regrade_mod.corpus_question_hash(ei.questions)
                    hash_ok = env.get("question_hash") == qhash_now
                    seeded_at = ts.get("seeded_at", "")
                    for name, entry in env.get("corpora", {}).items():
                        cat = entry.get("captured_at", "")
                        if not hash_ok:
                            stale_notes[name] = "question set changed since capture"
                        elif seeded_at and cat and cat < seeded_at:
                            stale_notes[name] = "stores reseeded after capture"
                        else:
                            saved_caps[name] = entry.get("capture") or {}
            except Exception as exc:      # noqa: BLE001 - saved captures are a shortcut,
                logger.warning("could not load saved captures: %s", exc)  # never a wall

        def _absorb(res: dict, engine: str):
            """Fold one engine's per-corpus rows into the merged result, tagging every
            set row with the engine that produced it. Rows are NOT re-based across
            engines: each carries its own baseline and its deltas are relative to it,
            because the two baselines are genuinely different measurements (capture
            replays with edges off by construction). Silently mixing them would
            manufacture deltas nobody measured."""
            engines.append(engine)
            for c in res.get("corpora", []):
                name = c.get("corpus")
                for row in c.get("sets", []):
                    row["engine"] = engine
                slot = merged.setdefault(name, {"corpus": name, "sets": []})
                for key in ("flavor", "error"):
                    if key in c and key not in slot:
                        slot[key] = c[key]
                slot.setdefault(f"baseline_{engine}", c.get("baseline"))
                slot["sets"].extend(c.get("sets", []))

        if run_capture:
            _absorb(await regrade_mod.run_config_regrade(
                topo, ts["url_of"], ei.questions,
                eval_k=body.get("k", 10),
                sort_by=body.get("sort_by", "docket_coverage"),
                report_progress=True,
                set_filter=lambda s: not is_packet_coupled(s),
                corpus_filter=corpus_filter,
                saved_captures=saved_caps), "capture-replay")
        if run_live:
            # run_in_threadpool: the live sweep is dozens of BLOCKING httpx round-trips
            # (configure + search per combo per question). On the event loop it freezes
            # the entire app for the length of the sweep.
            _absorb(await run_in_threadpool(
                run_live_regrade,
                topo, ts["url_of"], ei.questions,
                sort_by=body.get("sort_by", "docket_coverage"),
                max_parallel_corpora=body.get("max_parallel_corpora", 1),
                report_progress=True,
                set_filter=(is_packet_coupled if mode == "auto" else None),
                corpus_filter=corpus_filter), "live")

        results = {
            "corpora": list(merged.values()),
            "sort_by": body.get("sort_by", "docket_coverage"),
            "engines": engines,
            "routed": {"capture-replay": pure if run_capture else [],
                       "live": coupled if (run_live and mode == "auto") else
                               (pure + coupled if run_live else [])},
            "set_names": sorted({rs.name for rs in _all_sets}),
            # The header/markdown read this; without it they printed "0 corpus questions"
            # on a sweep that clearly ran. Same filter the engines use to build `rqs`
            # (asks==corpus, non-empty), so the count matches what was actually swept.
            "question_count": sum(
                1 for q in ei.questions
                if getattr(q, "asks", "") == "corpus" and not getattr(q, "expect_empty", False)),
        }
        if one_corpus:
            results["corpus"] = one_corpus
        if stale_notes:
            results["stale_captures"] = stale_notes
        if not scc_ok:
            results["engine_note"] = (
                "seren-corpus-callosum is not installed, so every set ran on the slow "
                "live engine. pip install seren-corpus-callosum to replay pure-fusion "
                "sets from a single capture.")
        elif coupled and mode == "auto":
            results["engine_note"] = (
                f"sets {coupled} contain packet-coupled knobs (hops/edges) and ran on "
                f"the live engine; {pure} replayed from a capture. Deltas are relative "
                f"to each engine's own baseline, not across engines.")
    except HTTPException:
        # Let deliberate 4xx through UNTOUCHED. The generic handler below catches
        # Exception, and HTTPException is one -- so without this, every validation
        # error raised inside this block (bad mode, capture-replay asked for a
        # packet-coupled sweep, SCC missing) comes back as a 500 with its
        # actionable message buried in a generic "Regrade failed".
        raise
    except Exception as exc:
        logger.error("Regrade failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))
    request.app.state.regrade_results = results
    # THE LEDGER: a sweep is a run too, so it sits in the same list as the evals
    # and compares on the same screen.
    try:
        from ..runtime import ledger
        from ..core.topology import pinned_versions, topology_fingerprint
        from ..runtime import regrade as _rg
        rec = ledger.record_run("regrade", results if isinstance(results, dict) else {"sweep": results},
                                project_name=ts.get("project_name", ""),
                                fingerprint=topology_fingerprint(topo), seeded_at=ts.get("seeded_at", ""),
                                question_hash=_rg.corpus_question_hash(ei.questions),
                                config_name=ts.get("config_name"), bundle=ts.get("bundle"),
                                versions=pinned_versions(topo), started_at=_started_at,
                                knobs={"mode": str(body.get("mode", "auto")).lower()},
                                config_edited=bool(ts.get("config_edited")))
        if rec and isinstance(results, dict):
            results["run_id"] = rec["id"]
    except Exception as exc:     # noqa: BLE001
        logger.warning("could not record the regrade run: %s", exc)
    return {"ok": True, "results": results}
