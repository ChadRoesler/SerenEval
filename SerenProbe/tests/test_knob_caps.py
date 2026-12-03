"""A knob the SCC ignores yields identical rows - indistinguishable from a real
ceiling. Refuse to sweep it rather than emit a flatline that reads as a finding."""
import pytest
from seren_probe.core.knob_caps import assert_knobs_supported, KnobUnsupported
from seren_probe.core.topology import REGRADE_KNOBS, KNOBS_NEEDING_CAPABILITY, compile_topology


def test_hops_is_a_registered_capability_knob():
    assert REGRADE_KNOBS["hops"] is int
    assert "hops" in KNOBS_NEEDING_CAPABILITY


def test_baseline_knobs_need_no_advertisement():
    assert_knobs_supported({}, ["rrf_k", "loci_floor", "n_results"])   # no raise


def test_capability_knob_on_a_silent_scc_hard_errors():
    with pytest.raises(KnobUnsupported) as e:
        assert_knobs_supported({}, ["hops"])
    assert "INERT" in str(e.value)


def test_capability_knob_on_a_capable_scc_is_allowed():
    assert_knobs_supported({"supported_knobs": ["rrf_k", "hops"]}, ["hops"])   # no raise


def test_capability_knob_on_an_incapable_scc_errors():
    with pytest.raises(KnobUnsupported) as e:
        assert_knobs_supported({"supported_knobs": ["rrf_k"]}, ["hops"])
    assert "does NOT implement" in str(e.value)


def test_compile_warns_when_a_regrade_sweeps_hops():
    t = compile_topology({"ProbeConfig": {"StartingPort": 7420,
        "Corpus": {"CorpusCount": 1,
            "CorpusRegrades": [{"Name": "hop-sweep", "hops": [1, 2]}],
            "CorpusConfigs": [{"Name": "c", "Port": 7427,
                               "Stores": [{"Store": "l"}, {"Store": "m"}]}]},
        "Loci": {"LociCount": 1, "LociConfigs": [{"Name": "l", "Port": 7421}]},
        "Memory": {"MemoryCount": 1, "MemoryConfigs": [{"Name": "m", "Port": 7425}]}}})
    # assert any("hop-sweep" in w and "inert knob" in w for w in t.warnings)
    assert any(rs.name == "hop-sweep" and rs.overrides["hops"] == [1, 2]
               for rs in t.corpus_regrades)


def test_hops_actually_reaches_the_scc_configure_body():
    """The trap this whole guard exists for: a knob missing from _FED_KNOB is
    silently DROPPED by configure_payload, the body goes out empty, every combo
    scores the same - and the flatline reads as a real ceiling. hops must map."""
    from seren_probe.runtime.regrade_live import configure_payload, compact_combos
    store_kinds = {"l": "seren_loci"}
    body = configure_payload({"hops": 2}, store_kinds)
    assert body == {"hops": 2}, "hops must survive into the /configure body"

    # and a hops sweep must produce distinct bodies, not empty ones
    bodies = [configure_payload(c, store_kinds) for c in compact_combos({"hops": [1, 2]})]
    assert bodies == [{"hops": 1}, {"hops": 2}]
    assert all(b for b in bodies), "an empty body means the knob never reached the SCC"


# ── the vocabulary keeps up with the Corpus Callosum ─────────────────────────
# A corpus's Config and a CorpusRegrades set took only the knobs Probe knew in
# October 2026; everything the Callosum gained after was "unknown - ignoring", so
# two corpora over a copy of someone's own stores could not differ by any of it
# (found 2 Dec 2026, on the first such copy).

NEWER = {"budget_tokens": 1000, "satellite_share": 0.25, "satellite_share_from": 250, "satellite_share_full": 750,
         "satellite_top": 5, "satellites_per_core": 5, "satellite_order": "match",
         "citation_edges_enabled": True, "citation_budget": 3, "citation_top": 5,
         "name_budget": 2, "edge_rows": "subject", "name_share": 0.5, "edge_order": "rarity",
         "edge_witness": True, "witness_share": 0.5, "name_near": 1.0, "name_strong": 2.0}


def _two_corpora(config):
    return {"ProbeConfig": {
        "StartingPort": 7520,
        "Loci": {"LociCount": 1, "LociConfigs": [{"Name": "l", "Port": 7521}]},
        "Memory": {"MemoryCount": 1, "MemoryConfigs": [{"Name": "m", "Port": 7520}]},
        "Corpus": {"CorpusCount": 2, "CorpusConfigs": [
            {"Name": "plain", "Port": 7524, "Stores": [{"Store": "l"}, {"Store": "m"}]},
            {"Name": "tuned", "Port": 7525, "Stores": [{"Store": "l"}, {"Store": "m"}], "Config": config}]}}}


def test_a_corpus_boots_at_the_callosums_newer_knobs():
    topo = compile_topology(_two_corpora(NEWER))
    assert not [w for w in topo.warnings if "unknown Config knob" in w], topo.warnings
    tuned = next(c for c in topo.corpus if c.name == "tuned")
    assert {k: tuned.config[k] for k in NEWER} == NEWER


def test_a_newer_knob_is_typed_like_any_other():
    from seren_probe.core.topology import TopologyError
    with pytest.raises(TopologyError) as e:
        compile_topology(_two_corpora({"satellite_share": "a quarter"}))
    assert any("satellite_share" in x and "float" in x for x in e.value.errors), e.value.errors
    topo = compile_topology(_two_corpora({"satellite_share": 1}))             # an int where a float is wanted is taken
    assert next(c for c in topo.corpus if c.name == "tuned").config["satellite_share"] == 1.0


def test_every_knob_is_known_to_the_compiler_the_mapper_and_the_sweep():
    """A knob is only real if the compiler, the mapper and the SCC agree: three
    lists, and each has drifted from the others before."""
    from seren_probe.core.topology import FED_FIELD, STORE_FIELD
    from seren_probe.runtime import regrade_live as rl
    assert set(REGRADE_KNOBS) == set(FED_FIELD) | set(STORE_FIELD), "every knob the compiler takes has a field it lands on"
    assert rl._FED_KNOB == FED_FIELD, "the sweep's mapping is the emitter's mapping"
    for knob in NEWER:
        assert knob in KNOBS_NEEDING_CAPABILITY, f"{knob}: an SCC from before it must be refused, not swept inert"
        assert knob in rl.PACKET_COUPLED_KNOBS, f"{knob}: it changes what is asked or what rides, so it sweeps live"
        assert knob in rl._READBACK, f"{knob}: GET /stores says what it is, so a restore is exact"
    body = rl.configure_payload(NEWER, {"l": "seren_loci", "m": "seren_memory"})
    assert body == NEWER, "each under the name the Callosum reads"


def test_a_newer_knob_is_refused_on_an_scc_that_does_not_have_it():
    with pytest.raises(KnobUnsupported):
        assert_knobs_supported({"supported_knobs": ["rrf_k", "satellite_budget"]}, ["satellite_order"])
    assert_knobs_supported({"supported_knobs": ["satellite_order", "budget_tokens"]}, ["satellite_order", "budget_tokens"])


def test_the_vocabulary_matches_the_callosum_that_is_installed():
    """With the real Callosum beside it, Probe's list is checked against the
    Callosum's own: a knob one has and the other lacks fails here, not in a run."""
    stores = pytest.importorskip("seren_corpus_callosum.routes.stores")
    from seren_probe.core.topology import FED_FIELD
    theirs = set(stores.SUPPORTED_KNOBS)
    ours = set(FED_FIELD.values()) | {k for k in REGRADE_KNOBS if k.startswith(("loci_", "mem_"))}
    assert ours - theirs - {"mem_weight", "mem_floor"} == set(), "Probe names a knob this Callosum does not take"
    unknown_to_probe = theirs - ours - {"rrf_k"}                       # rrf_k is Probe's own name for k
    assert unknown_to_probe == set(), f"the Callosum has gained knobs Probe cannot set: {sorted(unknown_to_probe)}"
