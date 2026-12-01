"""
seren_probe.progress - a tiny thread-safe registry for "how far along is this
store" during seed/eval, so the viewer can poll live X/Y counts.

WHY A SEPARATE ENDPOINT, NOT THE /eval/seed OR /eval/run RESPONSE.
Both routes run the actual work inside run_in_threadpool -- which BLOCKS the
HTTP request until the whole thing finishes. There is no response to poll for
progress on; the response IS the finished result. So progress has to live
somewhere the request handler can read WHILE a separate, still-running request
is doing the work: process-global state, guarded by a lock, read by a cheap
GET that returns instantly regardless of what the worker threads are doing.

NOT PERSISTED. This is ephemeral UI feedback, not eval data -- it resets on
every seed/eval run (clear_all()) and means nothing once the request that
populated it has returned. Never read this to decide anything about
correctness; read /eval/results for that.

ONE OPERATION AT A TIME, BY DESIGN. Like write_guard's allowlist, this is
process-global rather than per-request, because SerenProbe's whole model is
one topology, one operation in flight. A second concurrent seed/eval would
already be racing against the FIRST one's writes -- this registry does not
need to solve a problem the rest of the app doesn't either.
"""
from __future__ import annotations

import threading
import time

_lock = threading.Lock()
# When anything on the board last changed (monotonic clock; 0.0 = never). The
# MCP jobs read it to tell a run that is going from one that died between
# stores and left declared rows open: a corpus row can wait hours for its
# turn, so the question is whether the BOARD moves, not whether that row does.
_last_change = 0.0
# store_name -> {"phase": "seed"|"eval", "current": int, "total": int, "done": bool}
_state: dict[str, dict] = {}
# store_name -> that store's finished metrics snapshot, published as soon as its
# column is scored rather than at the end of the whole run.
_partials: dict[str, dict] = {}


def clear_all() -> None:
    """Wipe every row. Called at the START of /eval/seed and /eval/run so a
    stale row from a previous, unrelated run can never bleed into a new one."""
    with _lock:
        _touch()
        _state.clear()
        _partials.clear()


def detail(store: str, **fields) -> None:
    """Merge sub-unit progress into a store's row (regrade: which set is in flight
    and how far through its question pass it is).

    A regrade's X/Y counts COMBOS, and one combo is a full pass over every corpus
    question -- twelve minutes on a wide fan. So the coarse counter sits still for
    twelve minutes at a time, which is exactly the silence this registry exists to
    remove: 11/22 tells you where you are, not that anything is happening RIGHT NOW.
    This carries the inner counter, so the row has both a position and a pulse.

    Merged, not replaced, so a caller can set q_total once and bump q_done after.
    """
    with _lock:
        _touch()
        row = _state.get(store)
        if row is not None:
            row.setdefault("detail", {}).update(fields)


def publish(store: str, snapshot: dict) -> None:
    """Hand over ONE store's finished snapshot the moment it is scored.

    A topology eval is minutes-to-hours, and until now every column's result was
    held hostage to the slowest one -- typically All-scc, fanning 22 containers,
    dead last and serial. Loci columns finish in seconds and you could not see a
    single number until the whole run returned.

    Same registry, same lock, same ephemeral contract as the X/Y counters: this is
    UI feedback, NOT eval data. The authoritative result set is still the one
    /eval/run returns and caches in app.state, because only THAT one is complete
    and internally consistent. Read these to peek; read /eval/results to conclude.
    """
    with _lock:
        _touch()
        _partials[store] = dict(snapshot)


def partials() -> dict[str, dict]:
    """Every store scored SO FAR this run. Empty once nothing is running."""
    with _lock:
        return {name: dict(snap) for name, snap in _partials.items()}


def start(store: str, phase: str, total: int) -> None:
    """Declare a store's total BEFORE work begins, so X/Y has a denominator
    from the very first poll instead of flickering in a few seconds late."""
    with _lock:
        _touch()
        _state[store] = {"phase": phase, "current": 0, "total": max(0, int(total)), "done": False}


def bump(store: str, delta: int = 1) -> None:
    """Advance one store's counter. Cheap and lock-scoped tight -- called once
    per seeded item or per question scored, potentially thousands of times."""
    with _lock:
        _touch()
        row = _state.get(store)
        if row is not None:
            row["current"] += delta


def finish(store: str) -> None:
    """Mark a store done regardless of how it got there (success OR failure).
    A store that raises must still stop reporting X/Y<total forever -- a
    permanently-stuck row is worse than an honest 'this one errored out'.

    Reconcile current -> total too, not just the done flag. `done` is the source of
    truth, but a viewer that renders the X/Y RATIO (not the flag) would still show a
    bar frozen a notch short whenever bump accounting drifted below total for any
    reason -- e.g. a long-tier memory whose /short write returned no id, so its
    promote/delete units never bumped, leaving the bar stuck reading 'still seeding
    the last memory' long after it finished. Snapping current to total makes
    'finished' and 'full bar' the same thing, which is exactly what this function
    always meant by 'stop reporting X/Y<total forever'. Progress is ephemeral UI
    feedback, never correctness (see module header), so a failed store showing a
    full-but-done bar is fine -- its real outcome rides the re-raised error and the
    results table, not this counter."""
    with _lock:
        _touch()
        row = _state.get(store)
        if row is not None:
            row["done"] = True
            row["current"] = row["total"]


def snapshot() -> dict[str, dict]:
    """A plain-dict copy, safe to serialize straight to JSON."""
    with _lock:
        return {name: dict(row) for name, row in _state.items()}


def _touch() -> None:
    """Called under _lock by every writer."""
    global _last_change
    _last_change = time.monotonic()


def seconds_since_change() -> float | None:
    """How long the board has been still, or None if nothing has ever been
    written to it in this process."""
    with _lock:
        return None if not _last_change else time.monotonic() - _last_change
