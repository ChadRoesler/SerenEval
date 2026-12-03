"""
A config swapped into a RUNNING pod (routes/docker.activate_probe_config).

A pod's structure (its stores, ports, flags, wiring, pins) is baked into its
containers. Everything else in a ProbeConfig can change under it, and what
these hold is that everything else really does:

- the questions and seeds are read from the bundle the NEW config came out of,
  and the pod's record names that bundle, so the next run is filed under it
- the pod's saved state takes the new config, so a restart and an adopt come
  back to it and not to the config the pod was started on
- a value on a corpus's Stores entry (Weight, Floor, HabitFloor) reaches the
  container along with the corpus's Config
- a knob the new Config no longer names is said, since a swap cannot un-set it
- a config with other stores is not swapped in at all

No container: the pod is pretended, and what would be POSTed to a Callosum is
recorded instead.
"""
from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from seren_probe.app import create_app
from seren_probe.config import SerenProbeConfig
from seren_probe.core.resolve import resolve_plan
from seren_probe.core.topology import load_probe_config
from seren_probe.runtime import bundles, docker_env, regrade_live
from seren_probe.runtime.docker_env import configure_state_dir


@pytest.fixture(autouse=True)
def state_in_tmp(tmp_path, monkeypatch):
    monkeypatch.setenv("SEREN_PROBE_STATE_DIR", str(tmp_path / "state"))
    configure_state_dir("")
    yield tmp_path / "state"
    configure_state_dir("")


@pytest.fixture
def client():
    with TestClient(create_app(SerenProbeConfig())) as c:
        yield c


CONFIG = """ProbeConfig:
  StartingPort: 7520
  DefaultQuestions: questions.yaml
  DefaultLociSeed: loci.yaml
  DefaultMemorySeed: memory.yaml
  Loci:
    LociCount: 1
    LociConfigs: [{{Name: L, Port: {loci_port}}}]
  Memory:
    MemoryCount: 1
    MemoryConfigs: [{{Name: M, Port: 7525}}]
  Corpus:
    CorpusCount: 1
    CorpusConfigs:
      - Name: C
        Port: 7527
        Stores: [{loci_entry}, {{Store: M}}]
{config}"""

ONE_QUESTION = "- {asks: loci, query: what colour, expect_content: [blue]}\n"
TWO_QUESTIONS = ONE_QUESTION + "- {asks: corpus, query: what colour is the kettle, expect_content: [blue]}\n"


def _pack(tmp_path: Path, tag: str, *, questions: str = ONE_QUESTION, loci_entry: str = "{Store: L}",
          config: str = "", loci_port: int = 7521) -> str:
    """Pack and install one dataset; every pack carries the name `ds`, as a newer
    pack of the same bundle does. Returns its id."""
    d = tmp_path / f"ds-{tag}"
    d.mkdir()
    (d / "loci.yaml").write_text("- {key: colour, value: blue, why: the test}\n", encoding="utf-8")
    (d / "memory.yaml").write_text("- {content: the kettle whistled, ref: m1}\n", encoding="utf-8")
    (d / "questions.yaml").write_text(questions, encoding="utf-8")
    (d / "ProbeConfig.yml").write_text(
        CONFIG.format(loci_entry=loci_entry, config=config, loci_port=loci_port), encoding="utf-8")
    out = tmp_path / f"ds-{tag}.iqz"
    bundles.pack_dataset(d, out, name="ds", configs=bundles.discover_configs(d))
    return bundles.install_archive(out)["id"]


def _text(bid: str) -> str:
    return (bundles.bundle_dir(bid) / "ProbeConfig.yml").read_text(encoding="utf-8")


def _pod_up_on(app, bid: str, tmp_path: Path, monkeypatch) -> list:
    """Pretend a seeded pod is running on a bundle's config, as /docker/start
    leaves it. Returns the list every POST to a Callosum is recorded in."""
    base = str(bundles.bundle_dir(bid))
    topo = load_probe_config(_text(bid), base_dir=base)
    app.state.compiled_topology = topo
    app.state.probe_config_text = _text(bid)
    app.state.topology_state = {
        "project_name": "probe-test", "work_dir": str(tmp_path / "pod"), "seeded": True,
        "url_of": {n.name: f"http://127.0.0.1:{n.port}" for n in topo.loci + topo.memory + topo.corpus},
        "loci": ["L"], "memory": ["M"], "corpus": ["C"],
        "bundle": bid, "config_name": "default", "base_dir": base, "config_edited": False,
    }
    docker_env.save_topology_state({**app.state.topology_state, "probe_config_text": _text(bid)})
    posted: list = []
    monkeypatch.setattr(regrade_live, "_post",
                        lambda url, path, body, timeout=30.0: posted.append((url, path, body)) or {})
    return posted


def test_a_newer_pack_of_the_bundle_brings_its_own_questions_and_its_own_name(client, tmp_path, monkeypatch):
    first = _pack(tmp_path, "first")
    second = _pack(tmp_path, "second", questions=TWO_QUESTIONS)
    assert first != second
    _pod_up_on(client.app, first, tmp_path, monkeypatch)
    assert len(resolve_plan(client.app.state.compiled_topology).questions) == 1

    r = client.post(f"/bundles/{second}/activate", json={})
    assert r.status_code == 200 and "hot-swapped" in r.json()["hot_swap"], r.text

    running = client.app.state.compiled_topology
    assert running.base_dir == str(bundles.bundle_dir(second)), "refs mean files in the new pack"
    plan = resolve_plan(running)
    assert len(plan.questions) == 2, "the second pack's question file, not the first's under the same name"
    assert [q.query for q in plan.questions_by_store["C"]] == ["what colour is the kettle"]

    ts = client.app.state.topology_state
    assert (ts["bundle"], ts["config_name"], ts["base_dir"]) == (second, "default", str(bundles.bundle_dir(second))), \
        "the next run is filed under the pack it was asked from"
    assert ts["seeded"] is True and ts["project_name"] == "probe-test", "the pod itself is as it was"


def test_a_restart_comes_back_to_the_config_that_was_swapped_in(client, tmp_path, monkeypatch):
    first = _pack(tmp_path, "first")
    second = _pack(tmp_path, "second", config="        Config: {name_budget: 2}\n")
    _pod_up_on(client.app, first, tmp_path, monkeypatch)
    assert client.post(f"/bundles/{second}/activate", json={}).status_code == 200

    saved = docker_env.load_topology_state()
    assert saved["bundle"] == second and saved["base_dir"] == str(bundles.bundle_dir(second))
    assert saved["probe_config_text"] == _text(second) and "name_budget" in saved["probe_config_text"]
    assert saved["seeded"] is True and saved["url_of"]["C"] == "http://127.0.0.1:7527", "what an adopt needs is kept"


def test_a_members_own_values_reach_the_container_with_the_config(client, tmp_path, monkeypatch):
    first = _pack(tmp_path, "first")
    second = _pack(tmp_path, "second", loci_entry="{Store: L, Weight: 2.0, Floor: 0.2, HabitFloor: 1.0}",
                   config="        Config: {name_budget: 2, satellite_order: match}\n")
    posted = _pod_up_on(client.app, first, tmp_path, monkeypatch)
    r = client.post(f"/bundles/{second}/activate", json={})
    assert r.status_code == 200 and "Config pushed to 1 corpus" in r.json()["hot_swap"], r.text

    url, path, body = posted[-1]
    assert (url, path) == ("http://127.0.0.1:7527", "/configure")
    assert body["name_budget"] == 2 and body["satellite_order"] == "match"
    assert {s["name"]: s for s in body["stores"]} == {
        "L": {"name": "L", "weight": 2.0, "floor": 0.2, "habit_floor": 1.0},
        "M": {"name": "M", "weight": 1.0}}, "a floor nobody set is not sent: the container keeps its own"
    L = next(s for s in client.app.state.compiled_topology.corpus[0].stores if s.name == "L")
    assert (L.weight, L.floor, L.habit_floor) == (2.0, 0.2, 1.0), "and the running topology knows it"


def test_a_knob_the_new_config_dropped_is_said_because_it_cannot_be_unset(client, tmp_path, monkeypatch):
    first = _pack(tmp_path, "first", config="        Config: {name_budget: 2, satellite_order: match}\n")
    second = _pack(tmp_path, "second", config="        Config: {satellite_order: match}\n")
    _pod_up_on(client.app, first, tmp_path, monkeypatch)
    hot = client.post(f"/bundles/{second}/activate", json={}).json()["hot_swap"]
    assert "NOT UN-SET (C: name_budget)" in hot and "Stop and Start" in hot
    assert "NOT UN-SET" not in client.post(f"/bundles/{second}/activate", json={}).json()["hot_swap"], \
        "the same config again drops nothing"


def test_a_config_with_other_stores_is_not_swapped_in(client, tmp_path, monkeypatch):
    first = _pack(tmp_path, "first")
    other = _pack(tmp_path, "other", questions=TWO_QUESTIONS, loci_port=7522)
    posted = _pod_up_on(client.app, first, tmp_path, monkeypatch)
    r = client.post(f"/bundles/{other}/activate", json={})
    assert r.status_code == 200 and "structure CHANGED" in r.json()["hot_swap"]
    assert client.app.state.compiled_topology.base_dir == str(bundles.bundle_dir(first))
    assert client.app.state.topology_state["bundle"] == first, "the pod is still the first pack's pod"
    assert docker_env.load_topology_state()["bundle"] == first and posted == []
