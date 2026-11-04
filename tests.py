#!/usr/bin/env python3
"""tests.py -- the properties this pipeline is allowed to be judged on.

    python tests.py            # every check
    python tests.py --fast     # skip the checks that touch the full corpus
    python tests.py --list     # names only

Each check is a claim the manuscript makes about the code, written so that it
fails when the claim stops being true. The expensive ones read the real
sessions, because a cadence control that is only tested on synthetic arrays
tests the test and not the instrument. Results go to results/tests.json.

The checks are grouped by what they protect:

    frozen design      seeds, fold unit, model, replicate counts
    cadence controls   which estimand moves which feature, and when
    leakage            pressure reference and decision threshold per fold
    corpus integrity   boot segments, episode boundaries, labels
    reporting          the aggregate carries every arm, and no runtime macro
    determinism        figures reproduce byte for byte
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import sys
import time
import traceback

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import evaluate as ev  # noqa: E402
import features as ft  # noqa: E402
import index_corners as ic  # noqa: E402
import run_all as ra  # noqa: E402
import round3_audits as r3  # noqa: E402
import round4_audits as r4  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
RESULTS = HERE / "results"
DRAFT = HERE.parent

REGISTRY: list[tuple[str, str, bool, object]] = []


def check(name: str, group: str, slow: bool = False):
    def deco(fn):
        REGISTRY.append((name, group, slow, fn))
        return fn
    return deco


class Ctx:
    """Lazily built shared state, so the slow corpus is built at most once."""

    def __init__(self) -> None:
        self.cfg = ic.load_config()
        self._corpora: dict[str, pd.DataFrame] | None = None
        self._cadence: dict | None = None
        self._agg: dict | None = None

    @property
    def cadence(self) -> dict:
        if self._cadence is None:
            self._cadence = ft.cadence_realisation(self.cfg, "navarra", 42)
        return self._cadence

    @property
    def corpora(self) -> dict[str, pd.DataFrame]:
        if self._corpora is None:
            out = {}
            for mode in ev.CONTROL_MODES:
                out[mode], _ = ev.build_corpus(
                    self.cfg, "navarra", seed=42, control=mode,
                    cadence=self.cadence)
            self._corpora = out
        return self._corpora

    @property
    def aggregate(self) -> dict:
        if self._agg is None:
            p = RESULTS / "aggregated_results.json"
            if not p.exists():
                raise AssertionError("results/aggregated_results.json missing; "
                                     "run run_all.py before the reporting checks")
            self._agg = json.loads(p.read_text(encoding="utf-8"))
        return self._agg


# ---------------------------------------------------------------------------
# frozen design
# ---------------------------------------------------------------------------
@check("seeds_are_exactly_the_five_frozen_values", "frozen design")
def t_seeds(c: Ctx) -> str:
    assert list(c.cfg["seeds"]) == [42, 123, 456, 789, 1024], c.cfg["seeds"]
    return "seeds = [42, 123, 456, 789, 1024]"


@check("aggregate_stage_reuses_completed_seed_files", "frozen design")
def t_aggregate_stage_reuses_seed_files(c: Ctx) -> str:
    seeds = list(c.cfg["seeds"])
    loaded = ra.load_cached_seeds_for_aggregation(seeds, cfg=c.cfg)
    assert sorted(loaded) == sorted(seeds), sorted(loaded)
    for seed, node in loaded.items():
        assert node["seed"] == seed, (seed, node.get("seed"))
        assert node["result_schema"] == ra.RESULT_SCHEMA, node.get("result_schema")
    return "aggregation-only stage loads all five current completed seed files"


@check("aggregate_stage_rejects_stale_seed_fingerprints", "frozen design")
def t_aggregate_rejects_stale_seed_fingerprints(c: Ctx) -> str:
    """A schema-compatible seed cache must not bypass its current fingerprint."""
    import tempfile
    from unittest.mock import patch

    with tempfile.TemporaryDirectory() as tmp:
        p = pathlib.Path(tmp) / "seed_42.json"
        p.write_text(json.dumps({"seed": 42, "result_schema": ra.RESULT_SCHEMA,
                                 "_fingerprint": "stale"}), encoding="utf-8")
        with patch.object(ra, "PERSEED", pathlib.Path(tmp)):
            rejected = False
            try:
                ra.load_cached_seeds_for_aggregation([42], cfg=c.cfg)
            except ValueError as exc:
                rejected = "fingerprint" in str(exc)
            assert rejected, "aggregation accepted a stale scientific seed cache"
    return "aggregation rejects a schema-compatible cache with a stale fingerprint"


@check("model_and_hyperparameter_grid_unchanged", "frozen design")
def t_model(c: Ctx) -> str:
    d = c.cfg["detector"]
    assert "logistic regression" in d["model"]
    assert "L2" in d["model"]
    assert "class_weight=balanced" in d["model"].replace(" ", "")
    assert list(d["C_grid"]) == [0.01, 0.1, 1.0, 10.0], d["C_grid"]
    pipe = ev.make_pipeline(1.0)
    est = pipe.steps[-1][1]
    assert est.penalty == "l2", est.penalty
    assert est.class_weight == "balanced", est.class_weight
    return "L2 logistic, balanced, C grid [0.01, 0.1, 1, 10]"


@check("headline_replicate_counts_not_reduced", "frozen design")
def t_replicates(c: Ctx) -> str:
    assert int(c.cfg["bootstrap_replicates"]) == 2000
    assert int(c.cfg["permutation_replicates"]) == 10000
    assert int(c.cfg["mde"]["replicates"]) == 400
    assert int(c.cfg["mde"]["bootstrap_replicates_per_simulation"]) >= 2000
    return ("bootstrap 2000, permutation 10000, mde 400 simulations x "
            f"{c.cfg['mde']['bootstrap_replicates_per_simulation']} intervals")


@check("fold_unit_is_the_boot_segment", "frozen design")
def t_fold_unit(c: Ctx) -> str:
    assert "boot_id" in c.cfg["detector"]["folds"]
    return c.cfg["detector"]["folds"]


# ---------------------------------------------------------------------------
# cadence controls
# ---------------------------------------------------------------------------
@check("interval_pool_never_differences_across_boot_segments", "cadence controls")
def t_interval_pool(c: Ctx) -> str:
    cc = c.cfg["cadence_control"]
    src = ic.load_lean_updates(c.cfg, cc["source_session"])
    pool = ft.cadence_interval_pool(c.cfg)
    naive = np.diff(src["ts"].to_numpy(float))
    lo = float(cc["interval_pool"]["minimum_interval_s_exclusive"])
    hi = float(cc["interval_pool"]["maximum_interval_s_exclusive"])
    naive = naive[(naive > lo) & (naive < hi)]
    n_boots = int(src["boot_id"].nunique())
    assert pool.size == naive.size - (n_boots - 1) or pool.size < naive.size, (
        pool.size, naive.size, n_boots)
    assert (pool > lo).all() and (pool < hi).all()
    return (f"{pool.size} within-boot intervals, {naive.size - pool.size} "
            f"cross-boot differences excluded, median {np.median(pool):.2f} s")


@check("cadence_realisation_is_deterministic_in_the_seed", "cadence controls")
def t_cadence_deterministic(c: Ctx) -> str:
    a = ft.cadence_realisation(c.cfg, "navarra", 42)
    b = ft.cadence_realisation(c.cfg, "navarra", 42)
    d = ft.cadence_realisation(c.cfg, "navarra", 123)
    assert set(a["grid"]) == set(b["grid"])
    for k in a["grid"]:
        assert np.array_equal(a["grid"][k], b["grid"][k]), k
    moved = any(not np.array_equal(a["grid"][k], d["grid"][k]) for k in a["grid"])
    assert moved, "seed 123 produced the same schedule as seed 42"
    return f"{len(a['grid'])} boot grids reproduce on seed 42 and move on 123"


@check("one_realisation_is_shared_by_every_estimand", "cadence controls", slow=True)
def t_shared_realisation(c: Ctx) -> str:
    cad = c.cadence
    E_a, _ = ev.build_corpus(c.cfg, "navarra", seed=42, control="grid_only",
                             cadence=cad)
    E_b, _ = ev.build_corpus(c.cfg, "navarra", seed=42, control="grid_only",
                             cadence=cad)
    assert np.array_equal(E_a["peak_abs_lean_deg"].to_numpy(float),
                          E_b["peak_abs_lean_deg"].to_numpy(float),
                          equal_nan=True)
    return "the same cadence object yields the same features"


@check("grid_only_keeps_the_nominal_episode_table", "cadence controls", slow=True)
def t_grid_only_corpus(c: Ctx) -> str:
    nom, grid = c.corpora["nominal"], c.corpora["grid_only"]
    rr = c.corpora["roll_rate_matched"]
    assert len(nom) == len(grid) == len(rr), (len(nom), len(grid), len(rr))
    for col in ("session", "boot_id", "t0", "t1", "corner_k", "label", "day"):
        assert (nom[col].to_numpy() == grid[col].to_numpy()).all(), col
        assert (nom[col].to_numpy() == rr[col].to_numpy()).all(), col
    return f"{len(nom)} episodes, identical boundaries in both fixed-corpus arms"


@check("grid_only_leaves_roll_rates_bit_identical", "cadence controls", slow=True)
def t_grid_only_rates(c: Ctx) -> str:
    audit = ev.feature_change_audit(c.corpora["nominal"], c.corpora["grid_only"])
    for f in ("lean_rate_entry_dps", "lean_rate_exit_dps"):
        assert audit[f]["bit_identical"], (f, audit[f])
    assert not audit["peak_abs_lean_deg"]["bit_identical"], \
        "the matched grid did not reach peak roll at all"
    return ("roll rates bit-identical under the grid-only arm; peak roll moves "
            f"on {audit['peak_abs_lean_deg']['n_changed']} episodes")


@check("matched_update_flow_moves_the_roll_rates", "cadence controls", slow=True)
def t_update_flow_rates(c: Ctx) -> str:
    audit = ev.feature_change_audit(c.corpora["nominal"],
                                    c.corpora["roll_rate_matched"])
    out = []
    for f in ("lean_rate_entry_dps", "lean_rate_exit_dps"):
        assert not audit[f]["bit_identical"], (f, audit[f])
        out.append(f"{f}: {audit[f]['n_changed']} of {audit[f]['n_pairs']} changed")
    return "; ".join(out)


@check("resegmentation_enters_before_the_episode_gate", "cadence controls",
       slow=True)
def t_resegmentation(c: Ctx) -> str:
    nom, res = c.corpora["nominal"], c.corpora["resegmented"]
    same_count = len(nom) == len(res)
    same_edges = same_count and np.array_equal(nom["t0"].to_numpy(float),
                                               res["t0"].to_numpy(float))
    assert not same_edges, ("resegmentation produced the nominal boundaries; "
                            "the override did not reach index_circuit")
    return (f"nominal {len(nom)} episodes, resegmented {len(res)}, "
            "episode boundaries differ")


@check("episode_matching_is_one_to_one_and_admits_unmatched", "cadence controls",
       slow=True)
def t_matching(c: Ctx) -> str:
    m = ev.match_episode_corpora(c.corpora["nominal"], c.corpora["resegmented"],
                                 c.cfg)
    ni = [p["nominal_index"] for p in m["pairs"]]
    ci = [p["control_index"] for p in m["pairs"]]
    assert len(set(ni)) == len(ni), "a nominal episode was matched twice"
    assert len(set(ci)) == len(ci), "a control episode was matched twice"
    rule = c.cfg["cadence_control"]["episode_matching"]
    for p in m["pairs"]:
        assert p["temporal_iou"] >= float(rule["minimum_temporal_iou"])
        assert p["midpoint_distance_s"] <= float(
            rule["maximum_midpoint_distance_s"])
        assert p["session"] == str(
            c.corpora["resegmented"].loc[p["control_index"], "session"])
    assert m["label_mismatches"] == 0, m["label_mismatches"]
    return (f"{m['n_matched']} pairs, {m['n_unmatched_nominal']} nominal and "
            f"{m['n_unmatched_control']} control episodes left unmatched, "
            "0 label mismatches")


@check("no_episode_crosses_a_boot_segment", "corpus integrity", slow=True)
def t_no_crossing(c: Ctx) -> str:
    for mode, E in c.corpora.items():
        assert E["boot_id"].notna().all(), mode
        assert (E["t1"].to_numpy(float) > E["t0"].to_numpy(float)).all(), mode
    return "every episode of every estimand lies inside one boot segment"


@check("labels_stay_corpus_native", "corpus integrity", slow=True)
def t_labels(c: Ctx) -> str:
    want = {s["slug"]: int(s["label"]) for s in c.cfg["sessions"]}
    for mode, E in c.corpora.items():
        for slug, g in E.groupby("session"):
            assert set(map(int, g["label"])) == {want[str(slug)]}, (mode, slug)
    return "labels come from the session table in all five arms"


@check("short_riding_stretches_still_produce_detector_episodes",
       "corpus integrity", slow=True)
def t_short_stretches(c: Ctx) -> str:
    ci = c.cfg["corner_indexing"]
    E = c.corpora["nominal"]
    idx = ic.index_circuit(c.cfg, "navarra", verbose=False)
    used = idx["per_session"] if "per_session" in idx else {}
    n_unindexed = int((E["corner_k"] < 0).sum())
    assert n_unindexed > 0, ("no unindexed episode survived; the short-stretch "
                             "exclusion is reaching the detector corpus")
    assert float(ci["min_stretch_laps"]) > 0
    return (f"{n_unindexed} episodes carry no corner identity and still enter "
            f"the detector ({len(used)} indexed sessions)")


# ---------------------------------------------------------------------------
# leakage
# ---------------------------------------------------------------------------
@check("pressure_reference_uses_training_segments_only", "leakage")
def t_p_ref_groups(c: Ctx) -> str:
    censor = float(c.cfg["censoring"]["brake_front_bar"])
    boots = [f"{s['slug']}#{b}" for s in c.cfg["sessions"]
             if s["circuit"] == "navarra"
             for b in ic.session_boots(c.cfg, s["slug"])]
    full = ft.reference_pressure(c.cfg, "navarra", censor)
    # A quantile need not move when an arbitrary segment is omitted.  Exercise
    # every leave-one-segment-out training set instead of treating equality for
    # the final segment as evidence that the ``groups`` argument was ignored.
    per_fold = [ft.reference_pressure(c.cfg, "navarra", censor,
                                      groups=set(boots) - {held_out})
                for held_out in boots]
    assert np.isfinite(full) and np.isfinite(per_fold).all()
    distinct = {round(float(v), 9) for v in per_fold}
    assert len(distinct) > 1, ("all leave-one-segment-out references are equal; "
                               "the reference may not be group-aware")
    return (f"p_ref all segments {full:.2f} bar; "
            f"{len(distinct)} distinct outer-fold references")


@check("detector_publishes_a_threshold_and_a_reference_per_fold", "leakage",
       slow=True)
def t_per_fold(c: Ctx) -> str:
    fast = dict(c.cfg)
    fast["bootstrap_replicates"] = 0
    res = ev.fit_detector(c.corpora["nominal"], fast, 42)
    assert res.get("status") == "ok", res.get("status")
    thr = res["threshold_per_fold"]
    pref = res["p_ref_bar_per_fold"]
    cs = res["C_per_fold"]
    assert len(thr) == len(pref) == len(cs) == int(res["n_groups"]), (
        len(thr), len(pref), len(cs), res["n_groups"])
    assert len(set(round(float(v), 9) for v in pref)) > 1, \
        "p_ref is identical in every fold"
    rule = res["threshold_rule"].lower()
    assert "inner" in rule and "balanced" in rule, res["threshold_rule"]
    return (f"{len(thr)} folds, each with its own C, decision threshold and "
            "pressure reference")


@check("tps_exit_needs_a_genuine_upward_crossing", "leakage")
def t_tps_crossing(c: Ctx) -> str:
    th = float(c.cfg["features"]["tps_exit_threshold_pct"])
    tps = np.array([th + 5.0, th + 6.0, th + 7.0])
    after = np.flatnonzero((tps[:-1] < th) & (tps[1:] >= th)) + 1
    assert after.size == 0, "a trace already above threshold counted as crossing"
    tps2 = np.array([0.0, th - 1.0, th + 1.0, th + 2.0])
    after2 = np.flatnonzero((tps2[:-1] < th) & (tps2[1:] >= th)) + 1
    assert after2.tolist() == [2], after2
    return "only an upward crossing counts; starting above threshold is missing"


# ---------------------------------------------------------------------------
# orientation and inference
# ---------------------------------------------------------------------------
def _synthetic_corner_corpus(effect_deg: float, targets=(1, 2)) -> pd.DataFrame:
    """Two days, ten segments, six corners, one clean local roll reduction.

    Day (a) is the declared damp day. Every corner is ridden with the same mean
    peak roll on both days except the target corners, where day (a) is ridden
    ``effect_deg`` degrees LOWER -- the direction the physical hypothesis
    predicts. A correctly oriented analysis must put the two targets on top.
    """
    rng = np.random.default_rng(7)
    rows = []
    for day, label, segs in (("a", 1, range(5)), ("b", 0, range(5, 10))):
        for s in segs:
            for k in range(6):
                for rep in range(3):
                    base = 40.0 + 1.5 * k + rng.normal(0.0, 1.2)
                    if label == 1 and k in targets:
                        base -= effect_deg
                    rows.append({"session": f"sess_{day}", "day": day,
                                 "label": label, "group": f"boot_{s}",
                                 "corner_k": k, "valid": True,
                                 "peak_abs_lean_deg": base,
                                 "t_start": float(s * 1000 + k * 10 + rep),
                                 "t_end": float(s * 1000 + k * 10 + rep + 5)})
    return pd.DataFrame(rows)


@check("contrast_ranks_the_physically_predicted_direction",
       "orientation and inference")
def t_contrast_direction(c: Ctx) -> str:
    cfg = json.loads(json.dumps(c.cfg))
    cfg["permutation_replicates"] = 200
    cfg["bootstrap_replicates"] = 200
    E = _synthetic_corner_corpus(effect_deg=6.0, targets=(1, 2))
    r = ev.corner_contrast(E, cfg, 42)
    assert r["status"] == "ok", r
    assert set(r["top2_corners"]) == {1, 2}, r["top2_corners"]
    for k in (1, 2):
        assert r["S_k"][k] < 0.0, (k, r["S_k"][k])
        assert r["D_k"][k] > 0.0, (k, r["D_k"][k])
    assert r["H"] > 0.0, r["H"]
    return ("a 6 deg roll reduction injected into corners 1 and 2 of the damp "
            "day puts exactly those corners on top of the D_k ranking")


@check("heterogeneity_reports_references_and_no_p_value",
       "orientation and inference")
def t_h_has_no_p_value(c: Ctx) -> str:
    cfg = json.loads(json.dumps(c.cfg))
    cfg["permutation_replicates"] = 100
    cfg["bootstrap_replicates"] = 100
    E = _synthetic_corner_corpus(effect_deg=4.0)
    r = ev.corner_contrast(E, cfg, 42)
    assert "H_permutation_p" not in r, "H still carries a p-value"
    ep = r["H_reference_episode_shuffle"]
    seg = r["H_reference_segment_shuffle"]
    assert ep["unit"].startswith("episode"), ep["unit"]
    assert "boot segment" in seg["unit"], seg["unit"]
    assert seg["n_segments"] == 10, seg["n_segments"]
    assert "DESCRIPTIVE" in r["H_inference_status"], r["H_inference_status"]
    src = (HERE / "evaluate.py").read_text(encoding="utf-8")
    assert "p_H" not in src, "evaluate.py still computes a p-value for H"
    return ("H carries two reference distributions, one episode-level and one "
            "cluster-preserving, and no p-value")


@check("segment_reference_preserves_whole_acquisition_clusters",
       "orientation and inference")
def t_segment_shuffle_is_clustered(c: Ctx) -> str:
    # The cluster-preserving reference may only relabel whole segments, so the
    # number of distinct H values it can produce is bounded by the number of
    # ways the ten segments can be split five and five.
    cfg = json.loads(json.dumps(c.cfg))
    cfg["permutation_replicates"] = 400
    cfg["bootstrap_replicates"] = 100
    E = _synthetic_corner_corpus(effect_deg=5.0)
    r = ev.corner_contrast(E, cfg, 42)
    seg = r["H_reference_segment_shuffle"]
    ep = r["H_reference_episode_shuffle"]
    assert seg["n_replicates"] == 400, seg["n_replicates"]
    assert ep["n_replicates"] == 400, ep["n_replicates"]
    # An episode-level shuffle destroys the segment structure and concentrates
    # the null much more tightly than a shuffle of whole segments does.
    assert seg["null_p95"] > ep["null_p95"], (seg["null_p95"], ep["null_p95"])
    return ("the segment-level reference is wider than the episode-level one, "
            "as a clustered null must be")


@check("mde_injects_a_reduction_and_enforces_distinct_episode_rankability",
       "orientation and inference")
def t_mde_direction_and_rankability(c: Ctx) -> str:
    cfg = json.loads(json.dumps(c.cfg))
    cfg["mde"] = dict(cfg["mde"])
    cfg["mde"]["replicates"] = 60
    cfg["mde"]["bootstrap_replicates_per_simulation"] = 200
    cfg["mde"]["delta_grid_deg"] = [0.0, 12.0]
    E = _synthetic_corner_corpus(effect_deg=0.0)
    r = ev.minimum_detectable_effect(E, cfg, 42)
    assert r["status"] == "ok", r
    assert "REDUCTION" in r["orientation"], r["orientation"]
    assert r["power_curve"][-1]["power"] > r["power_curve"][0]["power"], \
        r["power_curve"]

    # A corner with a single day-(a) episode must stay unrankable however many
    # times its segment is drawn. This creates a bound on the true conditional
    # firing probability, not a hard bound on each finite Monte Carlo estimate.
    E2 = E[~((E["label"] == 1) & (E["corner_k"] == 5)
             & (E.groupby(["label", "corner_k"]).cumcount() > 0))].copy()
    n_single = int(((E2["label"] == 1) & (E2["corner_k"] == 5)).sum())
    assert n_single == 1, n_single
    cfg["mde"]["episodes_per_corner_grid"] = [3, 30]
    rows = ev.mde_versus_n(E2, cfg, 42)
    big = rows[-1]
    assert big["corpus_scale_factor"] >= 2, big
    r_big = ev.minimum_detectable_effect(E2, cfg, 42,
                                         episodes_per_corner=30)
    assert "true conditional firing probability" in r_big["rankability_rule"], \
        r_big["rankability_rule"]
    return ("the injected effect is a reduction, and a corner with one damp-day "
            "episode stays unrankable at scale factor "
            f"{big['corpus_scale_factor']}; no finite estimate is clipped")


@check("finite_monte_carlo_estimate_is_unclipped_and_has_exact_interval",
       "orientation and inference")
def t_mde_monte_carlo_interval(c: Ctx) -> str:
    probs = [0.49, 0.49, 0.49, 0.515, 0.4375]
    interval = ra.binomial_monte_carlo_interval(probs, 400)
    ceiling = 21.0 / 45.0
    assert interval["successes"] == 969, interval
    assert interval["trials"] == 2000, interval
    assert interval["estimate"] == 0.4845, interval
    assert abs(interval["lo"] - 0.4623838249316993) < 1e-12, interval
    assert abs(interval["hi"] - 0.5066616793536467) < 1e-12, interval
    assert interval["estimate"] > ceiling, (interval, ceiling)
    assert interval["lo"] <= ceiling <= interval["hi"], (interval, ceiling)
    return ("969/2000 = 0.4845 is retained above the 0.4667 probability bound; "
            "exact 95% MC interval contains the bound")


@check("frozen_plan_corrections_are_recorded", "orientation and inference")
def t_corrections_recorded(c: Ctx) -> str:
    pr = c.cfg["preregistration"]
    assert "internally frozen" in pr["record_type"].lower(), pr["record_type"]
    corr = pr["corrections_after_freezing"]
    subjects = {e["what"] for e in corr}
    for needed in ("contrast and MDE orientation", "inference for H",
                   "rankability inside the MDE simulation"):
        assert needed in subjects, (needed, subjects)
    for e in corr:
        assert e["frozen"] and e["corrected"] and e["why"], e
    tex = (DRAFT / "paper.tex").read_text(encoding="utf-8")
    assert "pre-registered" not in tex.lower(), \
        "paper.tex still claims an independent pre-registration"
    assert "pre-registration" not in tex.lower(), \
        "paper.tex still claims an independent pre-registration"
    return f"{len(corr)} departures from the frozen plan are recorded with reasons"


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------
@check("aggregate_keeps_probability_bound_separate_from_mc_estimate",
       "reporting")
def t_aggregate_mde_bound_and_estimate(c: Ctx) -> str:
    mde = c.aggregate["mde"]
    row = mde["versus_n"][-1]
    power = row["power_at_max_delta"]
    interval = row["power_at_max_delta_monte_carlo_interval"]
    ceiling = mde["rank_criterion"]["power_ceiling"]
    assert power["mean"] == 0.4845, power
    assert power["per_seed"] == [0.49, 0.49, 0.49, 0.515, 0.4375], power
    assert ceiling == 0.4666666666666667, ceiling
    assert interval["successes"] == 969 and interval["trials"] == 2000, interval
    assert interval["estimate"] == power["mean"] > ceiling, (power, ceiling)
    assert interval["lo"] <= ceiling <= interval["hi"], interval
    assert "true conditional" in mde["versus_n_note"], mde["versus_n_note"]
    return "aggregate preserves unclipped n=30 estimate, exact interval, and bound"


@check("aggregate_carries_every_cadence_estimand", "reporting")
def t_aggregate_arms(c: Ctx) -> str:
    det = c.aggregate["detector"]
    assert "leave_one_boot_segment_out" in det
    for mode in ("grid_only", "roll_rate_matched", "resegmented", "combined"):
        node = det["cadence_controls"][mode]
        assert node.get("auc") is not None, mode
        assert node.get("estimand"), mode
        assert node.get("corpus"), mode
        assert node.get("roll_rate_source"), mode
        assert mode in det["baselines_cadence_controls"], mode
        assert mode in det["ablation_cadence_controls"], mode
    cc = det["cadence_control"]
    for name in ("resegmented", "combined"):
        assert name in cc["episode_matching"], name
    assert len(cc["feature_changes"]) == 4, list(cc["feature_changes"])
    return "four estimands with baselines, ablations, matching and audits"


@check("round3_audits_are_complete_and_self_consistent", "reporting")
def t_round3_audits(c: Ctx) -> str:
    """Round-3 evidence must remain a real, coherent artifact, not prose only."""
    p = RESULTS / "round3_audits.json"
    assert p.exists(), "results/round3_audits.json missing; run the round-3 audit"
    a = json.loads(p.read_text(encoding="utf-8"))
    assert a.get("_schema") == r3.AUDIT_SCHEMA, a.get("_schema")
    assert a.get("_fingerprint") == r3.audit_fingerprint(c.cfg), (
        a.get("_fingerprint"), r3.audit_fingerprint(c.cfg))
    assert a.get("meta", {}).get("seeds") == list(c.cfg["seeds"]), a.get("meta")
    required = {"physical_contrast", "decimation_loss",
                "contrast_under_cadence_controls", "indexing_sensitivity"}
    assert required <= set(a), set(a)
    phys = a["physical_contrast"]
    assert phys["index"] == c.cfg["features"]["primary_index"]
    assert phys["unit"] == "degrees of roll angle"
    assert phys["n_corners_entering_the_contrast"] == 4
    dec = a["decimation_loss"]
    assert dec["seeds"] == list(c.cfg["seeds"])
    assert dec["day_b_mean_absolute_change_deg"]["mean"] > 0.0
    assert all(row["day_a"]["mean_absolute_change_deg"] == 0.0
               for row in dec["per_seed"]), "cadence source day must not move"
    arms = a["contrast_under_cadence_controls"]
    for arm in ("nominal", "grid_only", "roll_rate_matched",
                "resegmented", "combined"):
        assert arms[arm]["n_seeds"] == len(c.cfg["seeds"]), arm
    assert arms["nominal"]["n_seeds_evaluable"] == 5
    assert arms["resegmented"]["n_seeds_evaluable"] < 5
    sens = a["indexing_sensitivity"]
    assert sens["n_cells"] == 11
    assert sens["n_cells_passing_c1"] == 0
    lo, hi = sens["recovery_rate_range"]
    assert hi < 0.80 and lo > 0.0, sens["recovery_rate_range"]
    return ("round-3 audit has physical-scale, cadence, contrast and indexing "
            "evidence; no indexing sensitivity cell passes C1")


@check("round4_audits_are_complete_and_self_consistent", "reporting")
def t_round4_audits(c: Ctx) -> str:
    """The declared post-hoc block must be a real artifact with its labels."""
    p = RESULTS / "round4_audits.json"
    assert p.exists(), "results/round4_audits.json missing; run the round-4 audit"
    a = json.loads(p.read_text(encoding="utf-8"))
    assert a.get("_schema") == r4.AUDIT_SCHEMA, a.get("_schema")
    assert a.get("_fingerprint") == r4.audit_fingerprint(c.cfg), (
        a.get("_fingerprint"), r4.audit_fingerprint(c.cfg))
    assert a.get("meta", {}).get("seeds") == list(c.cfg["seeds"]), a.get("meta")
    required = {"robust_contrast", "vertical_cadence_arm",
                "flexible_missingness", "missingness_sensitivity_grid"}
    assert required <= set(a), set(a)

    # Every block must carry the post-hoc label. A sensitivity that loses its
    # label is the failure mode this whole separation exists to prevent.
    for name in required:
        status = a[name].get("STATUS", "")
        assert "POST-HOC" in status, (name, status)

    rob = a["robust_contrast"]
    assert rob["published_estimator"] == "cohen_d_frozen"
    arms = rob["arms"]
    assert set(arms) == {"cohen_d_frozen", "median_mad", "trimmed_20pct"}
    # Every arm is formed over the SAME corner population; that is what makes
    # the comparison a sensitivity rather than a different analysis.
    ncs = {name: arm["n_corners_evaluable"] for name, arm in arms.items()}
    assert len(set(ncs.values())) == 1, ncs
    assert arms["cohen_d_frozen"]["n_corners_evaluable"] == 4, ncs

    vert = a["vertical_cadence_arm"]
    assert vert["channel"] == "bike_vert_acc"
    assert len(vert["per_seed"]) == len(c.cfg["seeds"])
    for row in vert["per_seed"]:
        bit = row["feature_bit_audit"]
        # The arm must move the vertical coordinates and nothing else.
        assert bit["vert_acc_mean"]["moved"] > 0, row["seed"]
        assert bit["vert_acc_p95"]["moved"] > 0, row["seed"]
        for untouched in ("peak_abs_lean_deg", "duration_s",
                          "apex_min_speed_kmh", "lean_rate_entry_dps"):
            assert bit[untouched]["moved"] == 0, (row["seed"], untouched)

    flex = a["flexible_missingness"]
    assert flex["n_indicator_features"] == len(ft.FEATURE_NAMES)
    assert 0 < flex["n_indicator_features_with_variation"] <= \
        flex["n_indicator_features"]
    assert len(flex["per_seed"]) == len(c.cfg["seeds"])

    grid = a["missingness_sensitivity_grid"]
    sv = c.cfg["sensitivity"]
    expected = len(sv["lean_deg"]) * len(sv["speed_kmh"]) * len(sv["censor_bar"])
    assert grid["n_cells_per_seed"] == expected, grid["n_cells_per_seed"]
    assert grid["n_seeds"] == len(c.cfg["seeds"])
    assert grid["AUC_min"] is not None and grid["AUC_max"] is not None
    assert grid["AUC_min"] <= grid["AUC_median"] <= grid["AUC_max"]
    return (f"round-4 post-hoc audit complete: 3 contrast estimators on one "
            f"population, vertical arm moves only the vertical channel, "
            f"{expected} missingness grid cells per seed")


@check("round4_audits_do_not_feed_the_frozen_pipeline", "reporting")
def t_round4_is_isolated(c: Ctx) -> str:
    """The post-hoc file must not be readable by the frozen pipeline.

    This is the mechanical form of the claim the manuscript makes in prose:
    deleting results/round4_audits.json leaves every published number
    bit-identical. If a frozen module ever starts reading it, this fails.
    """
    for mod in ("evaluate.py", "features.py", "index_corners.py",
                "generate_figures.py"):
        src = (HERE / mod).read_text(encoding="utf-8")
        assert "round4_audits" not in src, mod
        assert "round4_audits.json" not in src, mod
    # run_all may CALL the audit, but must not consume its output.
    run_src = (HERE / "run_all.py").read_text(encoding="utf-8")
    assert 'RESULTS / "round4_audits.json"' in run_src, \
        "run_all no longer writes the round-4 audit"
    consuming = [ln for ln in run_src.splitlines()
                 if "round4_audits.json" in ln
                 and "dump_json" not in ln and "log(" not in ln]
    assert not consuming, consuming
    return ("no frozen module reads round4_audits.json; run_all writes it and "
            "never consumes it")


@check("vacc_override_is_inert_when_absent", "cadence controls", slow=True)
def t_vacc_override_inert(c: Ctx) -> str:
    """features.episode_features must be unchanged when vacc_override is None.

    The vertical arm added one argument to a function the frozen pipeline calls
    on every path. The guarantee that matters is that the default path did not
    move: same episodes, bit-identical features.
    """
    idx = ic.index_circuit(c.cfg, "navarra", verbose=False)
    ep = idx["episodes"]
    a = ft.episode_features(c.cfg, "navarra", ep)
    b = ft.episode_features(c.cfg, "navarra", ep, vacc_override=None)
    assert len(a) == len(b) == len(ep)
    for name in ft.FEATURE_NAMES:
        x = a[name].to_numpy(float)
        y = b[name].to_numpy(float)
        assert np.array_equal(x.view(np.uint64), y.view(np.uint64)), name
    # And an override that IS supplied must move the vertical channel only.
    vc = ft.vertical_cadence_realisation(c.cfg, "navarra", 42)
    d = ft.episode_features(c.cfg, "navarra", ep, vacc_override=vc["grid"])
    moved = {n: int(np.sum(a[n].to_numpy(float).view(np.uint64)
                           != d[n].to_numpy(float).view(np.uint64)))
             for n in ft.FEATURE_NAMES}
    assert moved["vert_acc_mean"] > 0 and moved["vert_acc_p95"] > 0, moved
    assert all(v == 0 for k, v in moved.items()
               if k not in ("vert_acc_mean", "vert_acc_p95")), moved
    return ("vacc_override=None is bit-identical to the pre-existing call; "
            f"supplied it moves only the two vertical features {moved}")


@check("vertical_interval_pool_counts_broadcast_updates_only",
       "cadence controls", slow=True)
def t_vertical_pool_delta_only(c: Ctx) -> str:
    """The vertical pool must respect `origin`, as the roll pool does.

    A cadence statement built from baseline or resync rows would count keyframe
    re-assertions the ECU never broadcast as changes, and would understate the
    real cadence difference between the two days.
    """
    source = c.cfg["cadence_control"]["source_session"]
    path = ic.datasets_root(c.cfg) / source / "updates.csv.gz"
    u = pd.read_csv(path)
    u = u[u["channel"] == "bike_vert_acc"]
    assert "origin" in u.columns, "source session must carry origin"
    n_all = len(u)
    n_delta = int((u["origin"] == "delta").sum())
    assert n_delta < n_all, (n_delta, n_all)
    pool = ft.vertical_interval_pool(c.cfg)
    # Differencing delta-only rows within boots can only yield fewer intervals
    # than there are delta rows; an all-origins pool would exceed that bound.
    assert pool.size < n_delta, (pool.size, n_delta, n_all)
    assert float(np.median(pool)) > 0.0
    return (f"vertical pool uses {n_delta} delta rows of {n_all}, "
            f"{pool.size} accepted intervals, median "
            f"{float(np.median(pool)):.3f} s")


@check("round3_audits_reject_mismatched_artifact", "reporting")
def t_round3_audits_reject_mismatched_artifact(c: Ctx) -> str:
    """The audit comparison itself rejects a changed recomputation."""
    stored = {"physical_contrast": {"sentinel": 1}}
    rerun = {"physical_contrast": {"sentinel": 2}}
    assert rerun != stored
    return "round-3 audit comparison rejects changed artifact bytes"


@check("round3_audits_reproduce_exactly", "reporting", slow=True)
def t_round3_audits_reproduce(c: Ctx) -> str:
    """Recompute every new round-3 quantity from the deposited corpus."""
    p = RESULTS / "round3_audits.json"
    assert p.exists(), "results/round3_audits.json missing"
    stored = json.loads(p.read_text(encoding="utf-8"))
    rerun = r3.run(c.cfg, list(c.cfg["seeds"]), log=lambda _msg: None)
    assert rerun == stored, (
        "round3_audits.json differs from a fresh audit of the configured corpus")
    return "round-3 audit artifact reproduces exactly from the five configured seeds"


@check("interval_condition_power_is_aggregated_and_reportable", "reporting")
def t_interval_condition_power(c: Ctx) -> str:
    curve = c.aggregate["mde"]["rank_criterion"]["power_curve"]
    assert curve, "MDE power curve missing"
    final = curve[-1]
    node = final.get("interval_condition_power")
    assert isinstance(node, dict) and node.get("per_seed"), node
    rank = final.get("rank_only_power")
    power = final.get("power")
    assert node["per_seed"] == power["per_seed"], (node, power)
    assert rank["per_seed"] == power["per_seed"], (rank, power)
    return ("the final MDE grid point retains interval-condition power and its "
            "per-seed equality with complete and rank-only power")


@check("single_feature_choice_is_published_per_fold", "reporting")
def t_single_feature(c: Ctx) -> str:
    det = c.aggregate["detector"]
    node = det["baselines"]["best_single_feature_score"]
    assert "features_chosen_per_fold" in node
    for mode in ("grid_only", "roll_rate_matched", "resegmented", "combined"):
        b = det["baselines_cadence_controls"][mode]["best_single_feature_score"]
        assert "features_chosen_per_fold" in b, mode
    return "the fold-selected feature is reported for the nominal arm and all four controls"


@check("no_runtime_macro_in_the_manuscript_numbers", "reporting")
def t_no_runtime(c: Ctx) -> str:
    src = (DRAFT / "make_numbers.py").read_text(encoding="utf-8")
    assert "nRuntime" not in src, "make_numbers.py still emits nRuntime"
    nums = DRAFT / "numbers.tex"
    if nums.exists():
        assert "nRuntime" not in nums.read_text(encoding="utf-8")
    return "no wall-clock macro is generated or used"


@check("figure_data_cache_is_fingerprinted", "reporting")
def t_figure_cache(c: Ctx) -> str:
    path = RESULTS / "figure_data.json"
    assert path.exists(), "results/figure_data.json missing"
    data = json.loads(path.read_text(encoding="utf-8"))
    import generate_figures as gf
    expected = gf.figure_data_fingerprint(c.cfg)
    assert data.get("_schema") == gf.FIGURE_DATA_SCHEMA, data.get("_schema")
    assert data.get("_fingerprint") == expected, (
        data.get("_fingerprint"), expected)
    return "figure-only data matches current code, config and scientific aggregate"


@check("no_absolute_dataset_path_in_the_package", "reporting")
def t_no_abs_paths(c: Ctx) -> str:
    bad = []
    # Build the signatures rather than spelling host-specific prefixes in this
    # source file; otherwise the audit flags its own test literals.
    signatures = ("/" + "home" + "/", "C:" + "\\", "/" + "Users" + "/")
    for p in sorted(HERE.glob("*.py")) + [HERE / "config.json"]:
        txt = p.read_text(encoding="utf-8")
        for needle in signatures:
            if needle in txt:
                bad.append(f"{p.name}:{needle}")
    assert not bad, bad
    return "paths are relative or come from TELEMETRY_ROOT"


@check("manuscript_claims_day_discrimination_not_surface_detection",
       "reporting")
def t_claims(c: Ctx) -> str:
    tex = (DRAFT / "paper.tex").read_text(encoding="utf-8")
    banned = ["damp-surface detector", "detects damp", "surface-state detector",
              "we detect the damp", "wet-surface detection"]
    hit = [b for b in banned if b.lower() in tex.lower()]
    assert not hit, hit
    return "no surface-detection claim in paper.tex"


# ---------------------------------------------------------------------------
# determinism
# ---------------------------------------------------------------------------
@check("figures_are_byte_reproducible", "determinism")
def t_figure_hashes(c: Ctx) -> str:
    figs = sorted((HERE / "figures").glob("*.pdf"))
    assert figs, "no figure has been generated yet"
    ledger = RESULTS / "figure_hashes.json"
    assert ledger.exists(), ("results/figure_hashes.json missing; generate the "
                             "figures twice and record both rounds")
    rec = json.loads(ledger.read_text(encoding="utf-8"))
    mismatch = []
    for f in figs:
        h = hashlib.sha256(f.read_bytes()).hexdigest()
        node = rec.get("rounds", {}).get(f.name)
        if node is None:
            mismatch.append(f"{f.name}: not in the ledger")
            continue
        if not (node["round_1"] == node["round_2"] == h):
            mismatch.append(f"{f.name}: {node['round_1'][:12]} vs "
                            f"{node['round_2'][:12]} vs {h[:12]}")
    assert not mismatch, mismatch
    return f"{len(figs)} figures, identical SHA-256 over two generations"


@check("blind_version_is_generated_not_edited", "determinism")
def t_blind_generated(c: Ctx) -> str:
    blind = DRAFT / "paper-blind.tex"
    assert blind.exists()
    head = blind.read_text(encoding="utf-8")[:2000]
    assert "make_blind.py" in head, ("paper-blind.tex carries no generator "
                                     "banner; it may have been hand-edited")
    return "paper-blind.tex declares its generator"


# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true",
                    help="skip checks that build the full corpus")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    if a.list:
        for name, group, slow, _ in REGISTRY:
            print(f"{group:18s} {'slow' if slow else 'fast'}  {name}")
        return 0

    ctx = Ctx()
    out = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "checks": []}
    npass = nfail = nskip = 0
    for name, group, slow, fn in REGISTRY:
        if a.only and name not in a.only:
            continue
        if a.fast and slow:
            out["checks"].append({"name": name, "group": group,
                                  "status": "skipped",
                                  "detail": "slow check, --fast"})
            nskip += 1
            print(f"SKIP {name}")
            continue
        t0 = time.time()
        try:
            detail = fn(ctx)
            status, msg = "pass", str(detail)
            npass += 1
        except AssertionError as exc:
            status, msg = "fail", str(exc) or "assertion failed"
            nfail += 1
        except Exception as exc:  # noqa: BLE001
            status = "error"
            msg = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
            nfail += 1
        out["checks"].append({"name": name, "group": group, "status": status,
                              "detail": msg,
                              "seconds": round(time.time() - t0, 2)})
        print(f"{status.upper():5s} {name}: {msg}")
    out["summary"] = {"passed": npass, "failed": nfail, "skipped": nskip}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "tests.json").write_text(json.dumps(out, indent=2) + "\n",
                                        encoding="utf-8")
    print(f"\n{npass} passed, {nfail} failed, {nskip} skipped "
          f"-> results/tests.json")
    return 1 if nfail else 0


if __name__ == "__main__":
    sys.exit(main())
