#!/usr/bin/env python3
"""round3_audits.py -- the quantities round 3 asked for and the package did not print.

Three audits, all computed from the same corpus the manuscript already uses and
none of them requiring new data:

  physical_contrast
      The corner contrast in DEGREES. The manuscript reports S_k and D_k in
      pooled within-corner standard deviations only, so a domain reader cannot
      judge whether a standardised 5.1 is a plausible dew effect or an
      implausible one. Per corner and per day: the mean and the standard
      deviation of the peak roll angle, the raw between-day difference
      A_k = m_k^a - m_k^b, and the pooled within-corner s_k that standardises
      it. Deterministic: no RNG enters.

  decimation_loss
      How much of the peak roll angle of the fast day is lost when its roll
      stream is read at the slow day's update cadence. This is the quantity that
      decides whether the published corner ranking is a statement about riding
      or about sampling. Reported per seed over the five frozen seeds, because
      the decimation schedule is a draw, with the mean and the p95 of the
      absolute loss and the per-corner means.

  contrast_under_cadence_controls
      The corner contrast, H, its two reference exceedance fractions and the
      released top-two corners recomputed under the cadence-control arms, so
      that the contrast branch is audited by the same transformations the
      detector branch already is. The aggregate already carries these under
      contrast.navarra_cadence_controls; what is added here is the side-by-side
      table the manuscript needs and the corner-count of each arm.

  indexing_sensitivity
      The sweep round 3 found missing: the three corner-indexing parameters that
      the frozen plan fixed by convention -- the phase tolerance, the minimum
      autocorrelation peak and the fundamental-peak fraction -- varied one at a
      time around their frozen values, reporting the template recovery rate, the
      lap-sequence monotonicity, the C1 gate outcome, the number of evaluable
      corners, H and the released pair. The stage that failed its gate is the
      stage whose parameters were never swept, which is the wrong way round.

Written by ``run_all.py`` into ``results/round3_audits.json``. The artifact
carries a source-code/configuration fingerprint and is regenerated with the main
aggregate, rather than being a hand-maintained supplement. Nothing here changes a
published number of the main pipeline; it adds quantities that were computed and
discarded, or never computed.
"""
from __future__ import annotations

import hashlib
import json
import pathlib

import numpy as np
import pandas as pd

import evaluate as ev
import features as ft
import index_corners as ic

HERE = pathlib.Path(__file__).resolve().parent
AUDIT_SCHEMA = 1


def audit_fingerprint(cfg: dict) -> str:
    """Fingerprint every scientific input used by this standalone audit."""
    h = hashlib.sha256()
    for module in ("round3_audits.py", "evaluate.py", "features.py",
                   "index_corners.py"):
        h.update((HERE / module).read_bytes())
    h.update(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode())
    return h.hexdigest()


def physical_contrast(E: pd.DataFrame, cfg: dict) -> dict:
    """Per-corner, per-day peak roll in degrees, with the raw difference."""
    idxn = cfg["features"]["primary_index"]
    minn = int(cfg["contrast"]["min_episodes_per_corner_per_day"])
    D = E[E["valid"] & (E["corner_k"] >= 0)].copy()
    rows = {}
    for k, g in D.groupby("corner_k"):
        a = g.loc[g["day"] == "a", idxn].dropna().to_numpy(float)
        b = g.loc[g["day"] == "b", idxn].dropna().to_numpy(float)
        if a.size == 0 or b.size == 0:
            continue
        sd = None
        if a.size >= 2 and b.size >= 2:
            sd = float(np.sqrt(((a.size - 1) * a.var(ddof=1)
                                + (b.size - 1) * b.var(ddof=1))
                               / max(a.size + b.size - 2, 1)))
        rows[str(int(k))] = {
            "n_day_a": int(a.size),
            "n_day_b": int(b.size),
            "mean_deg_day_a": float(a.mean()),
            "mean_deg_day_b": float(b.mean()),
            "sd_deg_day_a": float(a.std(ddof=1)) if a.size >= 2 else None,
            "sd_deg_day_b": float(b.std(ddof=1)) if b.size >= 2 else None,
            "raw_difference_deg": float(a.mean() - b.mean()),
            "pooled_within_corner_sd_deg": sd,
            "enters_the_contrast": bool(a.size >= minn and b.size >= minn),
        }
    evaluable = [v for v in rows.values() if v["enters_the_contrast"]]
    return {
        "index": idxn,
        "unit": "degrees of roll angle",
        "min_episodes_per_corner_per_day": minn,
        "per_corner": rows,
        "n_corners_reported": len(rows),
        "n_corners_entering_the_contrast": len(evaluable),
        "largest_absolute_raw_difference_deg": (
            max(abs(v["raw_difference_deg"]) for v in evaluable)
            if evaluable else None),
        "median_pooled_within_corner_sd_deg": (
            float(np.median([v["pooled_within_corner_sd_deg"] for v in evaluable
                             if v["pooled_within_corner_sd_deg"] is not None]))
            if evaluable else None),
        "note": ("A_k = mean day (a) minus mean day (b) of the peak roll angle "
                 "in corner k, in degrees, beside the pooled within-corner "
                 "standard deviation that turns it into S_k. Day (a) is the "
                 "declared damp day. Deterministic: episode extraction, corner "
                 "indexing and these statistics involve no RNG."),
    }


def decimation_loss(cfg: dict, seeds: list[int]) -> dict:
    """Peak-roll loss, in degrees, from reading day (b) at day (a)'s cadence.

    The grid-only arm replaces the day-(b) roll grid with a sample-and-hold of a
    synthetic update schedule drawn from the day-(a) interval pool, which is
    exactly the comparison asked for. Peak roll of day (a) cannot move, because
    day (a) is the source of the pool and is not decimated; the audit records
    that identity rather than assuming it.
    """
    idxn = cfg["features"]["primary_index"]
    per_seed = []
    for seed in seeds:
        cad = ft.cadence_realisation(cfg, "navarra", int(seed))
        E, _ = ev.build_corpus(cfg, "navarra", seed=int(seed), control="nominal")
        G, _ = ev.build_corpus(cfg, "navarra", seed=int(seed),
                               control="grid_only", cadence=cad)
        if len(E) != len(G) or not (E.index == G.index).all():
            raise ValueError("grid_only must keep the nominal episode table")
        native = E[idxn].to_numpy(float)
        decim = G[idxn].to_numpy(float)
        delta = decim - native
        entry = {"seed": int(seed)}
        for day in ("a", "b"):
            m = (E["day"] == day).to_numpy()
            d = delta[m]
            finite = np.isfinite(d)
            entry[f"day_{day}"] = {
                "n_episodes": int(m.sum()),
                "mean_signed_change_deg": float(np.mean(d[finite])),
                "mean_absolute_change_deg": float(np.mean(np.abs(d[finite]))),
                "p95_absolute_change_deg": float(
                    np.percentile(np.abs(d[finite]), 95)),
                "max_absolute_change_deg": float(np.max(np.abs(d[finite]))),
                "n_episodes_unchanged": int(np.sum(d[finite] == 0.0)),
            }
        per_corner = {}
        for k, g in E[E["corner_k"] >= 0].groupby("corner_k"):
            sel = g.index
            dd = (G.loc[sel, idxn].to_numpy(float)
                  - E.loc[sel, idxn].to_numpy(float))
            days = E.loc[sel, "day"].to_numpy()
            mb = days == "b"
            if not mb.any():
                continue
            per_corner[str(int(k))] = {
                "n_day_b_episodes": int(mb.sum()),
                "mean_signed_change_deg_day_b": float(np.mean(dd[mb])),
                "mean_absolute_change_deg_day_b": float(np.mean(np.abs(dd[mb]))),
            }
        entry["per_corner_day_b"] = per_corner
        per_seed.append(entry)

    def across(path: str) -> dict:
        vals = [e["day_b"][path] for e in per_seed]
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals)),
                "min": float(np.min(vals)), "max": float(np.max(vals)),
                "per_seed": [float(v) for v in vals]}

    return {
        "index": idxn,
        "unit": "degrees of roll angle",
        "construction": (
            "the day-(b) roll trace is replaced by a sample-and-hold of a "
            "synthetic update schedule whose intervals are drawn from the "
            "day-(a) pool, which is the grid-only cadence estimand; the loss is "
            "the decimated peak minus the native peak, per episode"),
        "seeds": [int(s) for s in seeds],
        "per_seed": per_seed,
        "day_b_mean_signed_change_deg": across("mean_signed_change_deg"),
        "day_b_mean_absolute_change_deg": across("mean_absolute_change_deg"),
        "day_b_p95_absolute_change_deg": across("p95_absolute_change_deg"),
        "reading": (
            "day (a) is the cadence source and is never decimated, so its peak "
            "roll is bit-identical by construction; the whole of the reported "
            "change falls on day (b). A mean absolute change of this size on "
            "day (b) alone, against a between-day contrast of the same order, "
            "is why the corner ranking cannot be read as a statement about "
            "riding without the cadence arms beside it."),
    }


def contrast_under_cadence_controls(cfg: dict, seeds: list[int]) -> dict:
    """H, its references and the released pair under every cadence arm."""
    arms = ("nominal", "grid_only", "roll_rate_matched", "resegmented",
            "combined")
    collected: dict[str, list[dict]] = {a: [] for a in arms}
    for seed in seeds:
        cad = ft.cadence_realisation(cfg, "navarra", int(seed))
        for arm in arms:
            E, _ = ev.build_corpus(cfg, "navarra", seed=int(seed), control=arm,
                                   cadence=None if arm == "nominal" else cad)
            c = ev.corner_contrast(E, cfg, int(seed))
            if c.get("status") != "ok":
                collected[arm].append({"status": c.get("status"),
                                       "reason": c.get("reason"),
                                       "n_corners_evaluable":
                                           c.get("n_corners_evaluable")})
                continue
            collected[arm].append({
                "status": "ok",
                "H": float(c["H"]),
                "n_corners_evaluable": int(c["n_corners_evaluable"]),
                "top2_corners": [int(x) for x in c["top2_corners"]],
                "reference_episode_shuffle_exceedance": float(
                    c["H_reference_episode_shuffle"]["exceedance_fraction"]),
                "reference_segment_shuffle_exceedance": float(
                    c["H_reference_segment_shuffle"]["exceedance_fraction"]),
                "D_k": {str(k): float(v) for k, v in c["D_k"].items()},
            })
    out = {}
    for arm, rows in collected.items():
        ok = [r for r in rows if r.get("status") == "ok"]
        summary = {
            "n_seeds": len(rows),
            "n_seeds_evaluable": len(ok),
            "per_seed": rows,
        }
        for field in ("H", "n_corners_evaluable",
                      "reference_episode_shuffle_exceedance",
                      "reference_segment_shuffle_exceedance"):
            vals = [r[field] for r in ok]
            summary[field] = ({"mean": float(np.mean(vals)),
                               "std": float(np.std(vals)),
                               "min": float(np.min(vals)),
                               "max": float(np.max(vals)),
                               "per_seed": [float(v) for v in vals]}
                              if vals else None)
        pairs = [tuple(r["top2_corners"]) for r in ok]
        summary["released_pair_is_stable_across_seeds"] = (
            bool(pairs) and len(set(pairs)) == 1)
        summary["released_pairs"] = [list(p) for p in pairs]
        out[arm] = summary
    out["reading"] = (
        "The contrast branch under the same four acquisition transformations "
        "the detector branch is audited with. The resegmented and combined arms "
        "rebuild the episode corpus, so in several seeds fewer than three "
        "corners carry the three episodes per day the contrast requires and the "
        "statistic is not evaluable at all; that failure is itself the result. "
        "H is not comparable across arms with different corner counts: read "
        "each H against its own references and its own n_corners_evaluable.")
    return out


def indexing_sensitivity(cfg: dict, seed: int = 42) -> dict:
    """One-at-a-time sweep of the corner-indexing parameters.

    Each cell re-runs indexing, episode extraction, the C1 gate arithmetic and
    the contrast. The detector is not refitted: this sweep exists to show how
    the stage that failed its gate responds to the conventions it was given, and
    the detector does not depend on corner identity.
    """
    base = cfg["corner_indexing"]
    grid = {
        "phase_tolerance_fraction": [0.04, 0.06, 0.08, 0.10],
        "min_acf_peak": [0.10, 0.15, 0.20, 0.25],
        "fundamental_fraction": [0.70, 0.80, 0.90],
    }
    csens = dict(cfg)
    csens["permutation_replicates"] = int(
        cfg.get("sensitivity", {}).get("permutation_replicates", 2000))
    csens["bootstrap_replicates"] = 0
    cells = []
    for param, values in grid.items():
        for value in values:
            c = dict(csens)
            c["corner_indexing"] = dict(base)
            c["corner_indexing"][param] = float(value)
            idx = ic.index_circuit(c, "navarra", verbose=False)
            gate = idx.get("gate", {})
            ep = idx["episodes"]
            E = ft.episode_features(c, "navarra", ep)
            E["_circuit"] = "navarra"
            E["_control"] = "nominal"
            con = ev.corner_contrast(E, c, int(seed))
            cells.append({
                "parameter": param,
                "value": float(value),
                "is_frozen_value": bool(
                    abs(float(value) - float(base[param])) < 1e-12),
                "recovery_rate": gate.get("recovery_rate"),
                "lap_sequence_monotonicity": gate.get("lap_sequence_monotonicity"),
                "gate_passed": gate.get("gate_passed"),
                "n_episodes": int(len(E)),
                "n_indexed": int((E["corner_k"] >= 0).sum()),
                "contrast_status": con.get("status"),
                "n_corners_evaluable": con.get("n_corners_evaluable"),
                "H": con.get("H"),
                "top2_corners": con.get("top2_corners"),
            })
    passed = [c for c in cells if c["gate_passed"]]
    recoveries = [c["recovery_rate"] for c in cells
                  if c["recovery_rate"] is not None]
    pairs = [tuple(c["top2_corners"]) for c in cells if c.get("top2_corners")]
    return {
        "seed": int(seed),
        "frozen_values": {k: float(base[k]) for k in grid},
        "grid": grid,
        "cells": cells,
        "n_cells": len(cells),
        "n_cells_passing_c1": len(passed),
        "recovery_rate_range": ([float(min(recoveries)), float(max(recoveries))]
                                if recoveries else None),
        "released_pair_counts": {
            "|".join(str(x) for x in p): pairs.count(p) for p in sorted(set(pairs))
        },
        "replicate_reduction": {
            "permutation_replicates": csens["permutation_replicates"],
            "bootstrap_replicates": 0,
            "why": ("secondary sweep; no interval and no reference exceedance "
                    "fraction from this sweep is reported as a headline "
                    "quantity"),
        },
        "reading": (
            "One-at-a-time variation around the frozen conventions of the "
            "corner-indexing stage. The C1 gate outcome, not the contrast, is "
            "the quantity of interest: if no setting in a reasonable "
            "neighbourhood recovers corner identity, the failure is a property "
            "of the corpus rather than of the thresholds that were chosen."),
    }


def run(cfg: dict, seeds: list[int], log=print) -> dict:
    log("round-3 audits: physical contrast in degrees")
    E, _ = ev.build_corpus(cfg, "navarra", seed=int(seeds[0]), control="nominal")
    phys = physical_contrast(E, cfg)
    log("round-3 audits: decimation loss of the primary index")
    dec = decimation_loss(cfg, seeds)
    log("round-3 audits: contrast under the cadence-control arms")
    arms = contrast_under_cadence_controls(cfg, seeds)
    log("round-3 audits: corner-indexing parameter sweep")
    isens = indexing_sensitivity(cfg, seed=int(seeds[0]))
    return {
        "_schema": AUDIT_SCHEMA,
        "_fingerprint": audit_fingerprint(cfg),
        "meta": {
            "seeds": [int(seed) for seed in seeds],
            "primary_index": cfg["features"]["primary_index"],
            "source": "round3_audits.py",
        },
        "physical_contrast": phys,
        "decimation_loss": dec,
        "contrast_under_cadence_controls": arms,
        "indexing_sensitivity": isens,
    }
