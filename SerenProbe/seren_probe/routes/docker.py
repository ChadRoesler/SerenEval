"""
Docker routes - /docker/start, /docker/stop, /docker/status, /docker/config,
/docker/validate.

Manages the Docker test environment lifecycle and deployment configuration.

There is no /docker/run-eval any more. It called launch_and_eval(), the retired
fixed-five-store one-shot, which raised on every call - so the route was a
guaranteed 500 that both READMEs and the dashboard's "Run Eval" button pointed
at. The one-shot is two calls now: POST /docker/start, then POST /eval/run.
"""
from __future__ import annotations

import logging
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from starlette.concurrency import run_in_threadpool

# EVERY docker helper in docker_env shells out to the Docker CLI with a BLOCKING
# subprocess.run(). Called straight from an `async def`, each one seizes uvicorn's
# event loop for its whole duration -- so the app cannot serve another request or
# even write a log line while it runs. For `compose ps` that's rude (a few hundred
# ms). For `compose up --build` it is a ten-minute outage that looks exactly like a
# dead button: no status, no logs, no progress, no error. Every one of them goes
# through run_in_threadpool. If you add a route here that touches Docker, it does
# too -- no exceptions.

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/docker", tags=["docker"])


@router.post("/start")
async def docker_start(request: Request):
    """Compile the ProbeConfig -> emit compose -> `docker compose up` the whole
    declared topology -> health-gate every store. Compile errors surface HERE,
    before Docker runs (compassion-first: the operator sees exactly what's wrong,
    naming node/rule/fix, without a container ever starting)."""
    from ..core.topology import load_probe_config, TopologyError
    from ..runtime.docker_env import spin_up_topology
    from ..runtime.keys import KeysError

    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}

    # Source the ProbeConfig: request body wins, then the uploaded active config
    # (POST /docker/probeconfig), then the shipped example next to the package.
    probe_config = body.get("probe_config")
    source: dict = {}
    if probe_config is None:
        probe_config = getattr(request.app.state, "probe_config_text", None)
        # The active config may have come out of a bundle: its refs mean files
        # inside that bundle, so the topology carries the bundle's folder.
        source = getattr(request.app.state, "probe_config_source", None) or {}
    try:
        if probe_config is not None:
            topology = load_probe_config(probe_config, base_dir=source.get("base_dir"))   # YAML string or dict
        else:
            default_pc = Path(__file__).resolve().parent.parent / "ProbeConfig.yml"
            topology = load_probe_config(default_pc)
    except TopologyError as e:
        raise HTTPException(status_code=400, detail={
            "stage": "compile", "errors": e.errors, "warnings": e.warnings})

    build = bool(body.get("build", True))
    project = (body.get("project_name") or "seren-probe-target")
    overrides = body.get("image_overrides")
    image_overrides = overrides if isinstance(overrides, dict) else None
    try:
        # The big one. `docker compose up --build` + a health-gate on every store
        # is minutes of blocking work; on the event loop it silences the entire app
        # for the duration. Off the loop, /docker/status keeps answering and the
        # request log keeps flowing, so a long build is VISIBLE instead of a freeze.
        env = await run_in_threadpool(
            spin_up_topology, topology, project_name=project, build=build,
            image_overrides=image_overrides, config=getattr(request.app.state, "config", None))
    except KeysError as exc:
        # A node asked for a key Probe doesn't hold. Refused before anything was
        # written or started, so there is no pod to take down; the message names
        # the key, never a value.
        raise HTTPException(status_code=exc.status, detail={"stage": "keys", "error": str(exc)})
    except Exception as exc:
        logger.error("Topology spin-up failed: %s", exc)
        # A pod that came up and never answered its health gate has been taken
        # down again (docker_env.spin_up_topology); its last log lines ride
        # along so the operator sees why without docker at hand.
        raise HTTPException(status_code=500, detail={"stage": "spin_up", "error": str(exc),
                                                     "logs": list(getattr(exc, "logs", None) or [])})

    # Stash for the eval + teardown. url_of maps EVERY store -> host URL.
    request.app.state.topology_state = {
        "project_name": env.project_name, "work_dir": env.work_dir, "url_of": env.url_of,
        "loci": env.loci, "memory": env.memory, "corpus": env.corpus,
        "seeded": False,       # fresh containers: empty stores, first eval seeds them
        # Where the config came from, for the ledger (every run names its bundle
        # and config) and for an adopt after a restart (the base its refs need).
        "bundle": source.get("bundle"), "config_name": source.get("config_name"),
        "base_dir": source.get("base_dir"), "config_edited": bool(source.get("edited")),
    }
    request.app.state.compiled_topology = topology

    # Persist the pod's identity so a RESTARTED app can adopt this fleet instead
    # of rebuilding + reseeding it. The containers outlive the process; its memory
    # of them shouldn't be the thing that dies.
    from ..runtime.docker_env import save_topology_state
    save_topology_state({**request.app.state.topology_state,
                         "probe_config_text": getattr(request.app.state, "probe_config_text", None)})

    return {"ok": True, "warnings": topology.warnings, "stores": env.url_of,
            "loci": env.loci, "memory": env.memory, "corpus": env.corpus, "logs": env.logs}


@router.get("/adoptable")
async def docker_adoptable(request: Request):
    """Is there a topology already RUNNING that we could adopt?

    Restarting SerenProbe wipes app.state but not Docker. Without this, a perfectly
    healthy fleet is orphaned and the operator rebuilds + reseeds for nothing.
    Only offers what `compose ps` says is actually up - the state file is a memory,
    the daemon is the truth.
    """
    if getattr(request.app.state, "topology_state", None):
        return {"adoptable": False, "reason": "a topology is already attached to this app"}
    from ..runtime.docker_env import adoptable_topology
    st = await run_in_threadpool(adoptable_topology)   # shells out to `compose ps`
    if not st:
        return {"adoptable": False}
    return {
        "adoptable": True,
        "project_name": st["project_name"],
        "stores": st.get("url_of", {}),
        "loci": st.get("loci", []), "memory": st.get("memory", []), "corpus": st.get("corpus", []),
        "running_count": st.get("running_count"), "service_total": st.get("service_total"),
        "seeded": bool(st.get("seeded")),
        "has_config": bool(st.get("probe_config_text")),
    }


@router.post("/adopt")
async def docker_adopt(request: Request):
    """Attach to the already-running topology instead of rebuilding it.

    Re-compiles the SAVED ProbeConfig (so knobs/questions/regrades are live again)
    and restores the store map. No build, no reseed - the containers already hold
    the data. If the pod was already seeded we say so and carry the flag, because
    seeding is ADDITIVE (seed_from_plan does not clear first): reseeding an
    already-seeded store silently gives you two copies of the corpus.
    """
    from ..runtime.docker_env import adoptable_topology
    from ..core.topology import load_probe_config, TopologyError

    st = await run_in_threadpool(adoptable_topology)   # shells out to `compose ps`
    if not st:
        raise HTTPException(status_code=404,
                            detail="No running topology to adopt (nothing is up, or no saved state).")
    pc_text = st.get("probe_config_text")
    if not pc_text:
        raise HTTPException(status_code=409,
                            detail=("A pod is running but its ProbeConfig wasn't saved, so its "
                                    "knobs/questions can't be restored. Stop it and Start fresh."))
    try:
        topology = load_probe_config(pc_text, base_dir=st.get("base_dir"))
    except TopologyError as e:
        raise HTTPException(status_code=400, detail={
            "stage": "compile", "errors": e.errors, "warnings": e.warnings})

    request.app.state.topology_state = {
        "project_name": st["project_name"], "work_dir": st["work_dir"],
        "url_of": st.get("url_of", {}), "loci": st.get("loci", []),
        "memory": st.get("memory", []), "corpus": st.get("corpus", []),
        "seeded": bool(st.get("seeded")), "adopted": True,
        "bundle": st.get("bundle"), "config_name": st.get("config_name"), "base_dir": st.get("base_dir"),
        "config_edited": bool(st.get("config_edited")),
    }
    request.app.state.compiled_topology = topology
    request.app.state.probe_config_text = pc_text
    request.app.state.probe_config_source = (
        {"bundle": st["bundle"], "config_name": st.get("config_name"), "base_dir": st.get("base_dir"),
         "edited": bool(st.get("config_edited"))}
        if st.get("bundle") else None)

    return {"ok": True, "adopted": st["project_name"], "stores": st.get("url_of", {}),
            "loci": st.get("loci", []), "memory": st.get("memory", []),
            "corpus": st.get("corpus", []), "seeded": bool(st.get("seeded")),
            "warnings": topology.warnings,
            "note": ("Adopted the running fleet - no rebuild, no reseed. "
                     + ("Its stores are ALREADY SEEDED; Run Eval will score them as-is "
                        "(pass reseed:true to force a re-seed, which ADDS a second copy)."
                        if st.get("seeded") else
                        "Its stores look unseeded; the next Run Eval will seed them."))}


@router.post("/stop")
async def docker_stop(request: Request):
    # Topology (compose) path first.
    ts = getattr(request.app.state, "topology_state", None)
    if ts:
        from ..runtime.docker_env import compose_down
        try:
            await run_in_threadpool(compose_down, ts["work_dir"], ts["project_name"])
        except Exception as exc:
            logger.error("compose down failed: %s", exc)
            raise HTTPException(status_code=500, detail=str(exc))
        request.app.state.topology_state = None
        request.app.state.compiled_topology = None
        from ..runtime.docker_env import clear_topology_state
        clear_topology_state()      # the fleet is gone; don't offer to adopt a ghost
        return {"ok": True, "torn_down": ts["project_name"]}
    # Legacy single-container fallback.
    ds = request.app.state.docker_state
    if not ds or not ds.get("container_id"):
        # No record of a pod. Docker may still hold one under the project
        # name (a spin-up that failed before the state was kept, a Probe
        # restarted without adopting): look, and say what was found.
        from ..runtime.docker_env import DEFAULT_CONTAINER_NAME, compose_down_project, find_pod_containers
        try:
            body = await request.json()
        except Exception:
            body = {}
        project = (body.get("project_name") if isinstance(body, dict) else None) or DEFAULT_CONTAINER_NAME
        found = await run_in_threadpool(find_pod_containers, project)
        if not found:
            return {"ok": False, "error": "Nothing running", "looked_for": project}
        await run_in_threadpool(compose_down_project, project)
        left = await run_in_threadpool(find_pod_containers, project)
        return {"ok": not left, "torn_down": project, "found": found, "left": left,
                "note": "containers under the project name with no record of them in this Probe "
                        "(a spin-up that failed, or a Probe that restarted without adopting); taken down by their label"}
    try:
        from ..runtime.docker_env import stop_container as _stop
        await run_in_threadpool(_stop, ds)
        request.app.state.docker_state = {}
        return {"ok": True}
    except Exception as exc:
        logger.error("Docker stop failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/status")
async def docker_status(request: Request):
    # Topology (compose) path: report the live store map + per-kind lists.
    ts = getattr(request.app.state, "topology_state", None)
    if ts:
        from ..runtime.docker_env import compose_ps
        ps = await run_in_threadpool(compose_ps, ts["work_dir"], ts["project_name"])
        # topology_state is only set after a health-gated spin-up, so treat the
        # fleet as running unless `compose ps` positively reports zero up. (The
        # old payload omitted 'running' entirely, so the viewer read it as stopped.)
        running = (ps["running"] > 0) if (ps["ok"] and ps["total"]) else True
        return {"managed": True, "mode": "topology", "running": running, "exists": True,
                # Surface the persistent seeded flag - the SAME top-level key /eval/run
                # sets (eval.py) and /adoptable already reports. Without it, /status told
                # the viewer nothing about seeding, so a page refresh - which has only
                # /status to read, the progress registry being ephemeral - couldn't tell
                # an already-seeded fleet from a fresh one and re-prompted to seed.
                "seeded": bool(ts.get("seeded")),
                "project_name": ts["project_name"], "stores": ts["url_of"],
                "loci": ts["loci"], "memory": ts["memory"], "corpus": ts["corpus"],
                "services": ps["services"], "running_count": ps["running"],
                "service_total": ps["total"]}
    ds = request.app.state.docker_state
    if ds and ds.get("container_id"):
        from ..runtime.docker_env import container_status
        status = await run_in_threadpool(
            container_status, ds.get("container_name", "seren-probe-target"))
        status["managed"] = True
        return status
    return {"managed": False, "running": False, "exists": False}


# ── Config management ─────────────────────────────────────────────────


@router.get("/config")
async def docker_config_list(request: Request):
    """List available deployment configs with validation status and Docker
    availability info."""
    from ..runtime.docker_env import _discover_configs, check_docker_available
    docker_info = await run_in_threadpool(check_docker_available)   # `docker info`
    configs = _discover_configs()
    active = getattr(request.app.state, "docker_config_active", "default")
    return {
        "docker": docker_info,
        "configs": [{
            "name": c.name,
            "description": c.description,
            "tags": c.tags,
            "has_compose": c.has_compose,
            "valid": c.valid,
            "validation_errors": c.validation_errors,
            "created_at": c.created_at,
        } for c in configs],
        "active_config": active,
    }


@router.post("/config/save")
async def docker_config_save(request: Request):
    """Save a new deployment config from uploaded files.

    Expects JSON body with:
      - name: str (config name)
      - dockerfile: str (Dockerfile content)
      - compose: str (optional docker-compose.yml content)
      - description: str (optional)
      - tags: list[str] (optional)
    """
    body = await request.json()
    name = body.get("name", "").strip()
    if not name:
        raise HTTPException(status_code=400, detail="Config name is required")
    if "/" in name or ".." in name:
        raise HTTPException(status_code=400, detail="Invalid config name")

    from ..runtime.docker_env import save_config
    try:
        cfg = save_config(
            name=name,
            dockerfile_content=body.get("dockerfile", ""),
            compose_content=body.get("compose", ""),
            description=body.get("description", ""),
            tags=body.get("tags", []),
        )
        return {"ok": True, "config": {
            "name": cfg.name,
            "valid": cfg.valid,
            "validation_errors": cfg.validation_errors,
            "has_compose": cfg.has_compose,
        }}
    except Exception as exc:
        logger.error("Config save failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/config/activate")
async def docker_config_activate(request: Request):
    """Set the active deployment config by name."""
    body = await request.json()
    name = body.get("name", "").strip()
    if not name:
        raise HTTPException(status_code=400, detail="Config name is required")

    from ..runtime.docker_env import get_config_path
    path = get_config_path(name)
    if path is None:
        raise HTTPException(status_code=404, detail=f"Config '{name}' not found")

    request.app.state.docker_config_active = name
    request.app.state.docker_config_path = str(path)
    return {"ok": True, "active_config": name, "path": str(path)}


@router.post("/validate")
async def docker_validate(request: Request):
    """Validate the current Docker setup and active config.

    Returns Docker availability, config validation, and port checks.
    """
    from ..runtime.docker_env import (
        check_docker_available, validate_dockerfile, validate_compose,
        get_config_path,
    )
    docker_info = await run_in_threadpool(check_docker_available)

    active = getattr(request.app.state, "docker_config_active", "default")
    config_path_str = getattr(request.app.state, "docker_config_path", None)

    config_valid = True
    config_errors: list[str] = []

    if config_path_str:
        p = Path(config_path_str)
        if p.name == "docker-compose.yml":
            valid, errs = await run_in_threadpool(validate_compose, p)
            config_valid = valid
            config_errors = errs
        elif p.name == "Dockerfile":
            valid, errs = await run_in_threadpool(validate_dockerfile, p)
            config_valid = valid
            config_errors = errs
    else:
        # Fall back to the default Dockerfile location
        default_df = Path(__file__).resolve().parent.parent.parent / "Dockerfile"
        if default_df.exists():
            valid, errs = await run_in_threadpool(validate_dockerfile, default_df)
            config_valid = valid
            config_errors = errs
        else:
            config_valid = False
            config_errors.append("No Dockerfile found - nothing to build")

    return {
        "docker": docker_info,
        "active_config": active,
        "config_valid": config_valid,
        "config_errors": config_errors,
    }


@router.get("/config/{name}")
async def docker_config_get(name: str):
    """Retrieve the full config files for a named deployment config."""
    from ..runtime.docker_env import docker_config_dir
    config_dir = docker_config_dir() / name
    if not config_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"Config '{name}' not found")

    result = {"name": name, "dockerfile": "", "compose": "", "metadata": {}}

    df = config_dir / "Dockerfile"
    if df.exists():
        result["dockerfile"] = df.read_text()

    compose = config_dir / "docker-compose.yml"
    if compose.exists():
        result["compose"] = compose.read_text()

    meta = config_dir / "metadata.json"
    if meta.exists():
        import json as _json
        result["metadata"] = _json.loads(meta.read_text())

    return result


@router.post("/probeconfig")
async def upload_probeconfig(request: Request):
    """Upload + validate a ProbeConfig (YAML string or object). Compiles it -
    surfacing errors/warnings compassion-first - and, if valid, stores it as the
    ACTIVE topology that /docker/start will use. This is how people swap in their
    own eval topology to eval against their own stuff. An uploaded config's paths
    are opened by THIS process, relative to its working directory; a dataset that
    has to travel goes in a bundle (POST /bundles, then /bundles/{id}/activate),
    which ends in the same activate below with the bundle's folder as the base."""
    try:
        body = await request.json()
    except Exception:
        body = {}
    pc = body.get("probe_config") if isinstance(body, dict) else body
    if pc is None:
        raise HTTPException(status_code=400,
                            detail="Provide 'probe_config' (a YAML string or a ProbeConfig object).")
    # Keep the raw YAML so /start re-compiles it identically.
    import yaml as _yaml
    text = pc if isinstance(pc, str) else _yaml.safe_dump(pc, sort_keys=False)
    # DERIVED FROM A BUNDLE: the editor can say the text came from a bundled
    # config (body.bundle + body.config_name). Then its paths still mean files
    # inside that bundle, and its runs group as "<config> (edited)": turning the
    # knobs never loses the data they run on.
    source = None
    if isinstance(body, dict) and body.get("bundle"):
        from ..runtime import bundles as _bundles
        bid, cname = str(body["bundle"]), str(body.get("config_name") or "")
        found = _bundles.config_text(bid, cname)
        if found is None:
            raise HTTPException(status_code=400,
                                detail=f"bundle {bid!r} has no config {cname!r} to derive from; install it first, "
                                       f"or upload without naming a bundle")
        source = {"bundle": bid, "config_name": cname, "base_dir": str(_bundles.bundle_dir(bid)),
                  "edited": found[0].strip() != text.strip()}
    return await activate_probe_config(request, text, source=source)


async def activate_probe_config(request: Request, text: str, *, source: dict | None = None) -> dict:
    """Make `text` the ACTIVE ProbeConfig: compile (400 on errors), lint, remember
    the text and where it came from, hot-swap into a running pod of the same
    structure. `source` is {bundle, config_name, base_dir} for a config out of an
    inquisition bundle (its refs then mean files inside that bundle) and None for
    a plain upload. Both doors end here, so a config behaves the same whichever
    it came through."""
    from ..core.topology import load_probe_config, TopologyError
    try:
        topo = load_probe_config(text, base_dir=(source or {}).get("base_dir"))
    except TopologyError as e:
        raise HTTPException(status_code=400, detail={
            "stage": "compile", "errors": e.errors, "warnings": e.warnings})

    # Reachability lint: can these questions actually be ANSWERED by the corpus
    # they'll be graded against? An expectation the seed never contains is
    # unanswerable at any fusion setting, and on the dashboard it looks exactly
    # like a retrieval failure. Catch it here, before a single container starts.
    # Best-effort: a missing/unreadable seed file must not 500 the validate - the
    # topology still compiled, and that's what this endpoint promises.
    lint_payload = None
    try:
        from ..core.resolve import resolve_plan
        from ..core.linters.plan import lint_plan
        plan = resolve_plan(topo)
        rep = lint_plan(topo, plan)
        lint_payload = {
            "ok": rep.ok,
            "checked": rep.checked,
            "errors": rep.errors,
            "warnings": rep.warnings,
            "notes": rep.notes,
            "multihop": [{"query": q, "expects": c, "holder": h} for q, c, h in rep.multihop],
            "unbridged": [{"query": q, "expects": c, "holder": h} for q, c, h in rep.unbridged],
            # AMBIGUOUS: the expectation EXISTS and IS reachable, and the query still
            # cannot single it out -- more than k other documents match just as well.
            # The store retrieves perfectly and scores near zero, which on a dashboard
            # is indistinguishable from a dead store, a broken embedder, and a missing
            # hop. We chased all three for eleven hours before the rows gave it up.
            "ambiguous": [{"query": q, "expects": c, "kind": h, "rivals": n}
                          for q, c, h, n in rep.ambiguous],
            # UNREACHABLE: the question DECLARES the traversal depth it needs, and no
            # config this ProbeConfig can run goes that deep. It will score ZERO in
            # every row of every sweep, and flat rows read as a retrieval CEILING.
            "unreachable": [{"query": q, "needs": n, "max": m}
                            for q, n, m in rep.unreachable],
        }
    except Exception as exc:                       # noqa: BLE001
        lint_payload = {"ok": None, "skipped": f"could not lint: {exc}"}

    # Persist the raw YAML so /start re-compiles it identically, and its source.
    request.app.state.probe_config_text = text
    request.app.state.probe_config_source = dict(source) if source else None
    from ..runtime.docker_env import save_active_config
    # a bundled choice survives a restart (an edited text travels with it); a plain upload forgets it
    save_active_config(source, text if (source or {}).get("edited") else None)

    # HOT-SWAP: if a topology is already running and the new config asks for the
    # SAME containers, don't make the operator tear down and reseed just to change
    # knobs. Regrades run LIVE (/configure -> /search -> grade) against running
    # containers, and seeds/questions are read at eval time - only STRUCTURE
    # (names/ports/flags/wiring/version pins) is baked into the pod. Rebuilding +
    # reseeding 2500 items to widen `rrf_k` by one value costs an hour and buys
    # nothing. Same structure -> swap the knobs into the live topology and say so.
    hot = None
    running = getattr(request.app.state, "compiled_topology", None)
    if running is not None and getattr(request.app.state, "topology_state", None):
        from ..core.topology import structure_signature
        if structure_signature(running) == structure_signature(topo):
            running.corpus_regrades = topo.corpus_regrades
            running.questions_ref = topo.questions_ref
            running.default_loci_seed = topo.default_loci_seed
            running.default_memory_seed = topo.default_memory_seed
            # WHERE THE CONFIG CAME FROM RIDES TOO. The refs above are file names, and
            # a file name means a file under the bundle the config came out of. A swap
            # to another bundle (or a newer pack of the same one) kept the old bundle's
            # folder as that base and the old bundle's name on the pod, so the eval read
            # the OLD pack's question file under the name the new config has for it and
            # the ledger filed the run under the old bundle (3 Dec 2026: a repacked set
            # with twice the questions scored the first pack's 48, and nothing said so).
            # The pod's saved identity takes the new text as well, or a restart and an
            # adopt would go back to the config the pod was started on.
            running.base_dir = topo.base_dir
            _src_of = source or {}
            request.app.state.topology_state.update({
                "bundle": _src_of.get("bundle"), "config_name": _src_of.get("config_name"),
                "base_dir": _src_of.get("base_dir"), "config_edited": bool(_src_of.get("edited"))})
            try:
                from ..runtime.docker_env import load_topology_state, save_topology_state
                save_topology_state({**(load_topology_state() or {}), **request.app.state.topology_state,
                                     "probe_config_text": text})
            except Exception as exc:      # noqa: BLE001 - the swap stands; only what a restart remembers is lost
                logger.warning("could not keep the swapped config with the pod's saved state: %s", exc)
            # PER-CORPUS AND PER-NODE FIELDS TOO. The line above swaps only the
            # TOP-LEVEL CorpusRegrades -- but per-corpus sets live on each
            # ResolvedCorpus.regrades, and per-node Seed/Questions on the node
            # objects, and none of those were touched. So a config that scopes its
            # regrades per corpus (the recommended layout for the big fans) hot-swapped
            # "successfully" while replacing nothing the operator changed: the sweep
            # kept running the sets baked in at pod start, which reads exactly like
            # "regrades are baked into the container." structure_signature EXCLUDES
            # these fields precisely so they can swap -- excluding them from the
            # signature and then not swapping them was the worst of both.
            _own = 0
            _unset: list[str] = []          # knobs a corpus's new Config no longer names
            _new_c = {c.name: c for c in topo.corpus}
            for _rc in running.corpus:
                _src = _new_c.get(_rc.name)
                if _src is None:
                    continue
                _rc.regrades = _src.regrades
                _rc.questions_ref = _src.questions_ref
                # Config too. Adding the field without adding it HERE made `Config:`
                # a silent no-op on a running pod: the banner said "hot-swapped" and
                # the corpus kept booting knobs. Caught by a regrade whose `current`
                # row read n_results=10 against a Config that declared 30 -- the
                # sweep was measuring a config nobody had chosen.
                _was = set(getattr(_rc, "config", None) or {})
                _rc.config = getattr(_src, "config", {}) or {}
                # /configure is CUMULATIVE: a knob the new Config stopped naming keeps
                # the value the container was last given. A swap cannot un-set it (only
                # the container knows its own default), so it is said.
                _gone = sorted(_was - set(_rc.config))
                if _gone:
                    _unset.append(f"{_rc.name}: {', '.join(_gone)}")
                # Each member's own Weight / Floor / HabitFloor as well: a value set on
                # the Stores entry lives on the store, not in Config, and stayed at what
                # the pod was started with.
                _new_s = {s.name: s for s in _src.stores}
                for _s in _rc.stores:
                    _n = _new_s.get(_s.name)
                    if _n is not None:
                        _s.weight, _s.floor, _s.habit_floor = _n.weight, _n.floor, _n.habit_floor
                if _src.regrades:
                    _own += 1
            _new_n = {n.name: n for n in list(topo.loci) + list(topo.memory)}
            for _rn in list(running.loci) + list(running.memory):
                _src = _new_n.get(_rn.name)
                if _src is None:
                    continue
                # Non-structural per-node fields, generically: anything the signature
                # ignores must ride the swap, or it silently stays at boot-time values.
                for _f in ("seed", "questions_ref"):
                    if hasattr(_src, _f) and hasattr(_rn, _f):
                        setattr(_rn, _f, getattr(_src, _f))
            combos = sum(1 for _ in topo.corpus_regrades)
            # PUSH Config TO THE RUNNING CONTAINERS. The mounted corpus yaml is read
            # at container START, so an in-memory swap alone changes nothing a
            # container can see -- the knobs would only take effect after a Stop/Start,
            # which costs a full reseed. /configure is the same endpoint the live
            # regrade engine drives, so this is not a new mechanism, just the one that
            # already exists pointed at the boot config.
            _cfg_applied = 0
            _cfg_failed: list[str] = []
            # url_of lives on the app's topology_state (the same map the eval and
            # regrade routes read). `state` was a name borrowed from another function
            # and does not exist here -- and because the lookup sat OUTSIDE the try
            # below, the NameError escaped the per-corpus guard entirely and 500'd the
            # whole upload. A guard that the failing line sits outside of is not a
            # guard.
            _ts = getattr(request.app.state, "topology_state", None) or {}
            _urls = _ts.get("url_of") or {}
            # Arm the write_guard with the running topology's own URLs before pushing:
            # /configure is a mutating write, so it goes through the interlock like every
            # other write - and the containers we're configuring are exactly the ones this
            # topology owns. allow_targets clears+sets, so this scopes the unlock to this
            # pod. (write_guard is armed per-operation by eval/regrade; the hot-swap is its
            # own operation, so it arms its own.)
            from ..runtime.write_guard import allow_targets
            from ..runtime.regrade_live import push_config
            allow_targets(_urls.values())
            for _rc in running.corpus:
                _knobs = getattr(_rc, "config", None) or {}
                if not _knobs and not _rc.stores:
                    continue
                _url = _urls.get(_rc.name)
                if not _url:
                    _cfg_failed.append(f"{_rc.name} (no host URL - pod not running?)")
                    continue
                try:
                    # Delegate to the live layer: it resolves per-store knobs by KIND
                    # (loci_* -> every loci member, mem_* -> every memory member) exactly as
                    # the emitter and the sweep do, so hot-swap == boot == sweep. Keeping the
                    # POST there is also why routes/docker.py no longer imports httpx.
                    store_kinds = {s.name: s.kind for s in _rc.stores}
                    push_config(_url, _knobs, store_kinds, stores=_rc.stores)
                    _cfg_applied += 1
                except Exception as exc:      # noqa: BLE001 - report, never fail the swap
                    _cfg_failed.append(f"{_rc.name} ({type(exc).__name__})")
            _cfg_note = ""
            if _cfg_applied:
                _cfg_note = f", Config pushed to {_cfg_applied} corpus(es)"
            if _cfg_failed:
                # LOUD. A Config that silently failed to apply is the exact bug this
                # block exists to fix, and swallowing the failure would recreate it.
                _cfg_note += f" -- Config FAILED on {', '.join(_cfg_failed)}"
            if _unset:
                _cfg_note += (f" -- NOT UN-SET ({'; '.join(_unset)}): the new Config no longer names it, and "
                              f"the running container keeps the last value it was given. Name the value you "
                              f"want, or Stop and Start for the container's own default")
            hot = (f"hot-swapped into the RUNNING topology - {combos} top-level regrade "
                   f"set(s) + per-corpus sets on {_own} corpus(es){_cfg_note}, no restart, "
                   f"no reseed. Hit Regrades to roll them.")
        else:
            hot = ("structure CHANGED (nodes/ports/flags/wiring/versions) - the running "
                   "pod no longer matches this config. Stop and Start to rebuild.")

    return {"ok": True, "active": True, "warnings": topo.warnings, "lint": lint_payload,
            "hot_swap": hot, "bundle": (source or {}).get("bundle"),
            "config_name": (source or {}).get("config_name"), "edited": bool((source or {}).get("edited")),
            "summary": {
        "loci": [n.name for n in topo.loci],
        "memory": [n.name for n in topo.memory],
        "corpus": [c.name for c in topo.corpus]}}


@router.delete("/probeconfig")
async def clear_probeconfig(request: Request):
    """Clear the active ProbeConfig: nothing is active, /start falls back to the
    shipped example, and a bundle it came from is free to delete. A running pod
    keeps the config it was started with (it is compiled into the pod); Stop
    ends that. An uploaded text lived only in this process, so clearing it is
    the end of it; a bundled one can be activated again from its bundle."""
    from ..runtime.docker_env import save_active_config
    text = getattr(request.app.state, "probe_config_text", None)
    src = getattr(request.app.state, "probe_config_source", None) or {}
    cleared = None
    if text is not None:
        cleared = {"source": "bundle" if src.get("bundle") else "uploaded",
                   "bundle": src.get("bundle"), "config_name": src.get("config_name")}
    request.app.state.probe_config_text = None
    request.app.state.probe_config_source = None
    save_active_config(None)
    ts = getattr(request.app.state, "topology_state", None) or {}
    note = None
    if ts:
        note = (f"a pod is still running ({ts.get('project_name') or 'unnamed'}) with the config it was started "
                f"with; Stop it to end that"
                + (f" and free bundle {ts['bundle']}" if ts.get("bundle") else "") + ".")
    return {"ok": True, "cleared": cleared, "pod_running": bool(ts), "note": note}


@router.get("/probeconfig")
async def get_probeconfig(request: Request):
    """Return the active ProbeConfig YAML (uploaded if present, else the shipped
    example) PLUS its compiled summary (loci/memory/corpus names + warnings) so
    the UI can show the real topology. A broken active config still returns its
    yaml + the compile errors rather than 500-ing."""
    from ..core.topology import load_probe_config, TopologyError
    text = getattr(request.app.state, "probe_config_text", None)
    src = getattr(request.app.state, "probe_config_source", None) or {}
    if text is not None:
        source, active = ("bundle" if src.get("bundle") else "uploaded"), True
    else:
        default_pc = Path(__file__).resolve().parent.parent / "ProbeConfig.yml"
        text = default_pc.read_text(encoding="utf-8") if default_pc.exists() else ""
        source, active = "shipped-example", False
    result = {"active": active, "source": source, "yaml": text,
              "bundle": src.get("bundle"), "config_name": src.get("config_name"), "edited": bool(src.get("edited"))}
    if text.strip():
        try:
            topo = load_probe_config(text)
            result["summary"] = {
                "loci": [n.name for n in topo.loci],
                "memory": [n.name for n in topo.memory],
                "corpus": [c.name for c in topo.corpus],
            }
            result["warnings"] = topo.warnings
        except TopologyError as e:
            result["errors"] = e.errors
            result["warnings"] = e.warnings
    return result
