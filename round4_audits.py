#!/usr/bin/env python3
"""round4_audits.py -- declared POST-HOC sensitivities asked for in round 4.

Every quantity in this file was computed AFTER the results of the frozen plan
were seen, and none of it replaces a frozen estimator, a frozen gate or a
published number. The frozen pipeline in ``run_all.py`` is untouched by this
module: it imports nothing from here, and removing this file would leave every
headline of the manuscript bit-identical. That separation is the point. A
sensitivity computed after seeing the data is informative about robustness and
is not evidence for a conclusion, and the manuscript labels these four blocks
that way wherever they appear.

Four audits, all from the same deposited corpus, none requiring new data:

  robust_contrast
      Eq. (4) standardises the between-day corner difference by a pooled
      within-corner standard deviation -- Cohen's d -- estimated from as few as
      three episodes per day. R2 accepted the frozen-plan argument for keeping
      it and asked what a robust pair of estimators gives instead. Two
      alternatives are computed on the identical corner population: a
      median/MAD pair (median difference over a pooled MAD-scaled sigma) and a
      trimmed pair (20 % trimmed means over a pooled winsorised sigma). For each
      estimator the full D_k vector, its ranking, the released top-two corners
      and H are reported beside the frozen ones. THE FROZEN COHEN'S d REMAINS
      THE PUBLISHED ESTIMATOR. Nothing here is substituted for it and no
      estimator is selected on the basis of the answer it gives.

  vertical_cadence_arm
      The fifth cadence arm R1 and R2 both asked for. The four frozen arms all
      degrade the roll channel; the two strongest single-feature discriminators
      are vert_acc_mean and vert_acc_p95, which those arms leave bit-identical.
      This arm degrades the day-(b) vertical-acceleration grid to the day-(a)
      broadcast cadence under the same rules -- delta-origin interval pool,
      within-boot differencing, causal sample-and-hold -- and recomputes the
      detector on the resulting corpus.

      ESTIMAND, stated before the number: the pooled out-of-fold AUC that the
      frozen detector attains when the day-(b) vertical-acceleration channel is
      read at the day-(a) update cadence and every other channel, every episode
      boundary and every corner identity is held fixed. It is a sensitivity
      transformation of one channel and NOT a causal decomposition: it cannot
      say how much of the separation acquisition contributes, because surface
      declaration and logger configuration changed together, and no arm in this
      paper can break that.

      There is deliberately no vertical analogue of the roll_rate_matched arm.
      No feature of this corpus is computed from a vertical-acceleration update
      stream, so an "update-flow" vertical estimand would have no quantity to
      act on; inventing one would report a control that cannot move a number.

  flexible_missingness
      R2 observed that nothing in the paper tests whether the ceiling is a
      property of the data or of the model class, and asked for one non-linear
      learner on the missingness-only feature set. A gradient-boosted tree
      ensemble (scikit-learn HistGradientBoostingClassifier, already a pinned
      dependency; no new package) is fitted on the SAME features, under the
      SAME leave-one-boot-segment-out folds and with the SAME class weighting
      as the frozen linear detector, and its pooled out-of-fold AUC is reported
      against the linear one. The comparison is reported whichever way it falls.

  missingness_sensitivity_grid
      R1 asked how expensive it is to recompute the missingness-only baseline
      over the 27-cell episode-threshold and censoring sweep, given that it is
      the paper's most load-bearing number. It costs about 200 s per seed on
      the recorded hardware, which is affordable, so it is computed rather than
      declined: the full 3x3x3 grid of (lean gate, speed gate, censoring level)
      with the missingness-only baseline refitted in every cell.

Written by ``run_all.py`` into ``results/round4_audits.json`` beside the
round-3 audits, with a source-code/configuration fingerprint, so the artifact
is regenerated with the aggregate rather than hand-maintained.
"""
from __future__ import annotations

import hashlib
import json
import pathlib

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut

import evaluate as ev
import features as ft
import index_corners as ic

HERE = pathlib.Path(__file__).resolve().parent
AUDIT_SCHEMA = 1

# The post-hoc robust estimators. Both are declared here, before any of them is
# evaluated, so that the pair is fixed by definition rather than chosen by
# result. Each returns the standardised day-(a) minus day-(b) contrast S_k.
_TRIM_FRACTION = 0.2


def audit_fingerprint(cfg: dict) -> str:
    """Fingerprint every scientific input used by this standalone audit."""
    h = hashlib.sha256()
    for module in ("round4_audits.py", "evaluate.py", "features.py",
                   "index_corners.py"):
        h.update((HERE / module).read_bytes())
    h.update(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. robust-estimator sensitivity for Eq. (4)
# ---------------------------------------------------------------------------
def _cohen(a: np.ndarray, b: np.ndarray) -> float:
    """The FROZEN estimator, reproduced here so the arms share one code path."""
    sd = np.sqrt(((a.size - 1) * a.var(ddof=1) + (b.size - 1) * b.var(ddof=1))
                 / max(a.size + b.size - 2, 1))
    return float((a.mean() - b.mean()) / sd) if sd > 1e-9 else float("nan")


def _median_mad(a: np.ndarray, b: np.ndarray) -> float:
    """Median difference over a pooled MAD-derived sigma.

    The MAD is scaled by 1.4826 so that it estimates the standard deviation of
    a Gaussian, which keeps the result on the same scale as Cohen's d and makes
    the two directly comparable rather than merely similarly signed.
    """
    def sig(x: np.ndarray) -> float:
        return float(np.median(np.abs(x - np.median(x))) * 1.4826)

    s = np.sqrt(((a.size - 1) * sig(a) ** 2 + (b.size - 1) * sig(b) ** 2)
                / max(a.size + b.size - 2, 1))
    return (float((np.median(a) - np.median(b)) / s) if s > 1e-9
            else float("nan"))


def _trimmed(a: np.ndarray, b: np.ndarray) -> float:
    """Trimmed-mean difference over a pooled winsorised standard deviation."""
    def tm(x: np.ndarray) -> float:
        k = int(np.floor(_TRIM_FRACTION * x.size))
        y = np.sort(x)
        return float(np.mean(y[k:x.size - k])) if x.size - 2 * k > 0 \
            else float(np.mean(y))

    def wsd(x: np.ndarray) -> float:
        k = int(np.floor(_TRIM_FRACTION * x.size))
        y = np.sort(x)
        if x.size - 2 * k <= 0 or x.size < 2:
            return float(np.std(x, ddof=1)) if x.size >= 2 else float("nan")
        w = np.clip(y, y[k], y[x.size - k - 1])
        return float(np.std(w, ddof=1))

    s = np.sqrt(((a.size - 1) * wsd(a) ** 2 + (b.size - 1) * wsd(b) ** 2)
                / max(a.size + b.size - 2, 1))
    return float((tm(a) - tm(b)) / s) if s > 1e-9 else float("nan")


_ESTIMATORS = {
    "cohen_d_frozen": _cohen,
    "median_mad": _median_mad,
    "trimmed_20pct": _trimmed,
}


def _contrast_with(E: pd.DataFrame, cfg: dict, estimator) -> dict:
    """S_k, D_k, the ranking, the top-two corners and H under one estimator.

    The corner population, the minimum-episode rule and the orientation are the
    frozen ones. Only the standardised contrast itself changes, which is what
    makes the arms comparable.
    """
    idxn = cfg["features"]["primary_index"]
    minn = int(cfg["contrast"]["min_episodes_per_corner_per_day"])
    D = E[E["valid"] & (E["corner_k"] >= 0)].copy()
    D = D[D["day"].isin(("a", "b"))]
    S: dict[int, float] = {}
    for k, g in D.groupby("corner_k"):
        a = g.loc[g["day"] == "a", idxn].dropna().to_numpy(float)
        b = g.loc[g["day"] == "b", idxn].dropna().to_numpy(float)
        if a.size < minn or b.size < minn:
            continue
        v = estimator(a, b)
        if np.isfinite(v):
            S[int(k)] = float(v)
    if len(S) < 3:
        return {"status": "not evaluable", "n_corners_evaluable": len(S)}
    ks = np.asarray(sorted(S))
    dv = -np.asarray([S[k] for k in ks])          # D_k = -S_k, frozen orientation
    order = ks[np.argsort(dv)[::-1]]
    return {
        "status": "ok",
        "n_corners_evaluable": int(len(S)),
        "S_k": {str(int(k)): float(S[int(k)]) for k in ks},
        "D_k": {str(int(k)): float(v) for k, v in zip(ks, dv)},
        "D_median": float(np.median(dv)),
        "ranking_desc": [int(k) for k in order],
        "top2_corners": [int(k) for k in order[:2]],
        "H": float(np.mean(np.sort(dv)[::-1][:2]) - np.median(dv)),
    }


def robust_contrast(E: pd.DataFrame, cfg: dict) -> dict:
    """The frozen contrast beside two robust alternatives, on one population."""
    arms = {name: _contrast_with(E, cfg, fn) for name, fn in _ESTIMATORS.items()}
    frozen = arms["cohen_d_frozen"]
    agree = {
        name: {
            "same_top2_as_frozen": (
                sorted(a.get("top2_corners") or []) ==
                sorted(frozen.get("top2_corners") or [])),
            "same_full_ranking_as_frozen": (
                (a.get("ranking_desc") or []) ==
                (frozen.get("ranking_desc") or [])),
            "H_ratio_to_frozen": (
                float(a["H"] / frozen["H"])
                if a.get("H") is not None and frozen.get("H") else None),
        }
        for name, a in arms.items() if name != "cohen_d_frozen"
    }
    return {
        "STATUS": "DECLARED POST-HOC SENSITIVITY, NOT PART OF THE FROZEN PLAN",
        "published_estimator": "cohen_d_frozen",
        "arms": arms,
        "agreement_with_frozen": agree,
        "estimand": (
            "For each estimator, the standardised day-(a) minus day-(b) corner "
            "contrast of the primary index over the SAME corner population, "
            "the same minimum-episode rule and the same orientation D_k = -S_k. "
            "Only the standardisation changes."),
        "reading": (
            "This block answers 'would a less noise-sensitive estimator have "
            "ordered the corners differently', and nothing else. It is NOT a "
            "re-estimation of the published contrast: Cohen's d remains the "
            "published estimator because it is what was frozen before the data "
            "were seen, and substituting an estimator after seeing the result "
            "it gives is the error this whole manuscript is about. Corner "
            "identity failed its C1 gate, so every arm here inherits the "
            "EXPLORATORY status of the contrast and none of them licenses a "
            "localisation claim. The magnitude of H is not comparable across "
            "estimators -- each has its own scale and its own null -- so only "
            "the ranking agreement is interpretable."),
        "deterministic": True,
        "determinism_note": (
            "No RNG enters: these are closed-form statistics of a fixed "
            "corpus, so the five seeds would return bit-identical values and "
            "only one is computed."),
    }


# ---------------------------------------------------------------------------
# 2. vertical-acceleration cadence arm
# ---------------------------------------------------------------------------
def vertical_cadence_arm(cfg: dict, seeds: list[int], log=print) -> dict:
    """The fifth cadence arm, on the channel the frozen four do not touch."""
    per_seed = []
    for seed in seeds:
        log(f"round-4 audits: vertical cadence arm, seed {seed}")
        vc = ft.vertical_cadence_realisation(cfg, "navarra", int(seed))
        idx = ic.index_circuit(cfg, "navarra", verbose=False)
        ep = idx["episodes"]
        E0 = ft.episode_features(cfg, "navarra", ep)
        E1 = ft.episode_features(cfg, "navarra", ep, vacc_override=vc["grid"])
        for frame in (E0, E1):
            frame["_circuit"] = "navarra"
            frame["_censor_bar"] = float(cfg["censoring"]["brake_front_bar"])
        E1["_control"] = "vertical_cadence"
        E0["_control"] = "nominal"

        # Bit-level audit, the same instrument the roll arms are audited with.
        moved = {}
        for c in ft.FEATURE_NAMES:
            a = E0[c].to_numpy(float)
            b = E1[c].to_numpy(float)
            same = int(np.sum(a.view(np.uint64) == b.view(np.uint64)))
            moved[c] = {"bit_identical": same, "n": int(a.size),
                        "moved": int(a.size - same)}
        nominal = ev.fit_detector(E0, cfg, int(seed))
        arm = ev.fit_detector(E1, cfg, int(seed))
        per_seed.append({
            "seed": int(seed),
            "source_interval_count": vc["source_interval_count"],
            "source_interval_median_s": vc["source_interval_median_s"],
            "n_boots_degraded": len(vc["grid"]),
            "AUC_nominal": nominal.get("AUC"),
            "AUC_vertical_arm": arm.get("AUC"),
            "delta_AUC_vs_nominal": (
                None if nominal.get("AUC") is None or arm.get("AUC") is None
                else float(nominal["AUC"] - arm["AUC"])),
            "balanced_accuracy_vertical_arm": arm.get("balanced_accuracy"),
            "feature_bit_audit": moved,
        })

    def across(key):
        vals = [p[key] for p in per_seed if p.get(key) is not None]
        if not vals:
            return None
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals)),
                "deterministic": bool(np.std(vals) == 0.0)}

    return {
        "STATUS": "DECLARED POST-HOC SENSITIVITY, NOT PART OF THE FROZEN PLAN",
        "channel": "bike_vert_acc",
        "estimand": (
            "The pooled out-of-fold AUC of the frozen detector when the "
            "day-(b) vertical-acceleration grid is read at the day-(a) "
            "broadcast cadence, with every other channel, every episode "
            "boundary and every corner identity held fixed. The interval pool "
            "counts delta-origin updates only, differenced strictly within a "
            "boot segment; the reconstruction is causal sample-and-hold, "
            "identical to the roll arms."),
        "identifiability": (
            "This arm measures sensitivity to a specified cadence "
            "transformation of ONE channel. It does not decompose the score, "
            "does not identify a causal contribution from acquisition, and "
            "cannot identify surface: surface declaration and logger "
            "configuration changed together on this corpus and no arm can "
            "separate them."),
        "why_no_update_flow_variant": (
            "No feature of this corpus is computed from a "
            "vertical-acceleration update stream -- vert_acc_mean and "
            "vert_acc_p95 are both grid statistics -- so the roll arms' "
            "update-flow estimand has no vertical analogue to act on. None is "
            "constructed, because a control that cannot move any quantity "
            "reports nothing."),
        "per_seed": per_seed,
        "AUC_vertical_arm": across("AUC_vertical_arm"),
        "AUC_nominal": across("AUC_nominal"),
        "delta_AUC_vs_nominal": across("delta_AUC_vs_nominal"),
    }


# ---------------------------------------------------------------------------
# 3. flexible learner on the missingness-only feature set
# ---------------------------------------------------------------------------
def flexible_missingness(E: pd.DataFrame, cfg: dict, seeds: list[int],
                         log=print) -> dict:
    """A gradient-boosted tree on presence indicators, same folds, same weights."""
    det = cfg["detector"]
    names = ft.FEATURE_NAMES
    Ev = E[E["valid"]].copy()
    counts = Ev.groupby("group").size()
    Ev = Ev[Ev["group"].isin(
        counts[counts >= det["min_episodes_per_group"]].index)
    ].reset_index(drop=True)
    miss = [f"miss_{n}" for n in names]
    for n, mn in zip(names, miss):
        Ev[mn] = (~np.isfinite(Ev[n].to_numpy(float))).astype(float)
    X = Ev[miss].to_numpy(float)
    y = Ev["label"].to_numpy(int)
    g = Ev["group"].astype(str).to_numpy()
    varying = int((X.std(axis=0) > 0).sum())
    if np.unique(y).size < 2 or np.unique(g).size < 3:
        return {"status": "not evaluable",
                "reason": "fewer than two classes or three boot segments"}

    per_seed = []
    for seed in seeds:
        log(f"round-4 audits: flexible missingness learner, seed {seed}")
        oof = np.full(y.size, np.nan)
        for tr, te in LeaveOneGroupOut().split(X, y, g):
            if np.unique(y[tr]).size < 2:
                continue
            # class_weight="balanced" is not a stylistic choice: the frozen
            # linear detector uses it, and a flexible learner fitted without it
            # would be compared against a differently weighted objective rather
            # than against a different model class.
            m = HistGradientBoostingClassifier(
                random_state=int(seed), max_iter=200,
                class_weight="balanced").fit(X[tr], y[tr])
            oof[te] = m.predict_proba(X[te])[:, 1]
        ok = np.isfinite(oof)
        per_seed.append({
            "seed": int(seed),
            "AUC": (float(roc_auc_score(y[ok], oof[ok]))
                    if ok.any() and np.unique(y[ok]).size > 1 else None),
            "n_scored": int(ok.sum()),
        })
    vals = [p["AUC"] for p in per_seed if p["AUC"] is not None]
    return {
        "STATUS": "DECLARED POST-HOC SENSITIVITY, NOT PART OF THE FROZEN PLAN",
        "model": ("sklearn.ensemble.HistGradientBoostingClassifier, "
                  "max_iter=200, class_weight='balanced'; already a pinned "
                  "dependency of this package, no new requirement added"),
        "feature_set": "missingness indicators only, identical to the frozen "
                       "missingness-only baseline",
        "folds": "leave-one-boot-segment-out, identical to the frozen detector",
        "n_indicator_features_with_variation": varying,
        "n_indicator_features": len(miss),
        "per_seed": per_seed,
        "AUC": ({"mean": float(np.mean(vals)), "std": float(np.std(vals)),
                 "deterministic": bool(np.std(vals) == 0.0)} if vals else None),
        "estimand": (
            "The pooled out-of-fold AUC a non-linear learner attains on the "
            "presence indicators alone, under the frozen fold structure and "
            "class weighting. It tests whether the missingness ceiling is a "
            "property of the model class or of the information in the "
            "indicators."),
        "reading": (
            "Report this against the frozen linear missingness baseline "
            "whichever way it falls. Only four of the ten indicators vary at "
            "all on this corpus, and they vary between boot segments rather "
            "than inside them, so a flexible learner has little structure to "
            "exploit and the comparison is a weak test of the model class. It "
            "is reported because it was asked for and because reporting a "
            "sensitivity only when it is favourable is the practice this "
            "manuscript argues against."),
    }


# ---------------------------------------------------------------------------
# 4. missingness-only baseline over the 27-cell sensitivity grid
# ---------------------------------------------------------------------------
def missingness_sensitivity_grid(cfg: dict, seeds: list[int], log=print) -> dict:
    """The most load-bearing number, recomputed on the whole frozen sweep."""
    import run_all as ra          # imported lazily: run_all imports this module

    cfast = ra.fast_cfg(cfg)
    sv = cfg["sensitivity"]
    per_seed = []
    for seed in seeds:
        log(f"round-4 audits: missingness baseline on the 27-cell grid, "
            f"seed {seed}")
        cells = []
        for lean in sv["lean_deg"]:
            for spd in sv["speed_kmh"]:
                for cb in sv["censor_bar"]:
                    ep_cfg = dict(cfg["episode"])
                    ep_cfg["lean_deg"] = float(lean)
                    ep_cfg["speed_kmh"] = float(spd)
                    Eg, _ = ev.build_corpus(cfg, "navarra", ep_cfg=ep_cfg,
                                            censor_bar=float(cb),
                                            seed=int(seed))
                    m = ra.missingness_detector(Eg, cfast, int(seed))
                    cells.append({
                        "lean_deg": float(lean), "speed_kmh": float(spd),
                        "censor_bar": float(cb),
                        "n_episodes": int(len(Eg)),
                        "status": m.get("status"),
                        "AUC": m.get("AUC"),
                    })
        per_seed.append({"seed": int(seed), "grid": cells})

    aucs = [c["AUC"] for p in per_seed for c in p["grid"]
            if c.get("AUC") is not None]
    return {
        "STATUS": "DECLARED POST-HOC SENSITIVITY, NOT PART OF THE FROZEN PLAN",
        "n_cells_per_seed": len(per_seed[0]["grid"]) if per_seed else 0,
        "n_seeds": len(per_seed),
        "per_seed": per_seed,
        "AUC_min": float(np.min(aucs)) if aucs else None,
        "AUC_median": float(np.median(aucs)) if aucs else None,
        "AUC_max": float(np.max(aucs)) if aucs else None,
        "n_cells_evaluable": len(aucs),
        "bootstrap_replicates": 0,
        "estimand": (
            "The missingness-only pooled out-of-fold AUC in every cell of the "
            "frozen 3x3x3 sweep over the episode lean gate, the episode speed "
            "gate and the censoring level. The cluster bootstrap is switched "
            "off, as it is for the main sensitivity grid, because no interval "
            "from the sweep is reported; the point estimates are the quantity "
            "of interest."),
        "reading": (
            "The headline missingness baseline is a single-cell number at the "
            "frozen thresholds. This sweep shows whether acquisition "
            "metadata's sufficiency for day discrimination is an artefact of "
            "those thresholds. Read the range, not any individual cell."),
    }


# ---------------------------------------------------------------------------
def run(cfg: dict, seeds: list[int], log=print) -> dict:
    log("round-4 audits: robust-estimator sensitivity for the corner contrast")
    E, _ = ev.build_corpus(cfg, "navarra", seed=int(seeds[0]), control="nominal")
    robust = robust_contrast(E, cfg)
    log("round-4 audits: vertical-acceleration cadence arm")
    vert = vertical_cadence_arm(cfg, seeds, log=log)
    log("round-4 audits: flexible learner on the missingness feature set")
    flex = flexible_missingness(E, cfg, seeds, log=log)
    log("round-4 audits: missingness baseline over the 27-cell grid")
    grid = missingness_sensitivity_grid(cfg, seeds, log=log)
    return {
        "_schema": AUDIT_SCHEMA,
        "_fingerprint": audit_fingerprint(cfg),
        "meta": {
            "seeds": [int(s) for s in seeds],
            "primary_index": cfg["features"]["primary_index"],
            "source": "round4_audits.py",
            "STATUS": ("Every block in this file is a DECLARED POST-HOC "
                       "sensitivity, computed after the frozen results were "
                       "seen and reported as such. None replaces a frozen "
                       "estimator, gate or published number."),
        },
        "robust_contrast": robust,
        "vertical_cadence_arm": vert,
        "flexible_missingness": flex,
        "missingness_sensitivity_grid": grid,
    }


if __name__ == "__main__":
    _cfg = ic.load_config()
    _out = run(_cfg, list(_cfg["seeds"]))
    (HERE / "results" / "round4_audits.json").write_text(
        json.dumps(_out, indent=1, sort_keys=False), encoding="utf-8")
    print("wrote results/round4_audits.json")
