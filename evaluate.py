#!/usr/bin/env python3
"""evaluate.py -- the three designs of the frozen protocol.

D2  Detector, the core. A regularised logistic regression on per-episode
    sub-limit indices, folds = boot segments (leave-one-boot-segment-out), the
    decision threshold chosen inside the training folds only. It is reported as
    DAY discrimination and never as surface detection: with one damp day in the
    corpus, day and surface are the same factor. Baselines: majority class, the
    best single-feature threshold, permuted features, permuted day labels at the
    segment level, and -- the one that matters here -- a detector built from the
    MISSINGNESS PATTERN alone, which tests whether channel presence can support
    day discrimination without any recorded physical value. It does not identify
    a causal contribution from logger configuration or from the ride.

D1  Corner-matched contrast, exploratory. S_k per corner, its cluster-bootstrap
    interval, the full published ranking, the top two corners as an exploratory
    prediction, and the heterogeneity statistic H against its within-corner
    permutation null.

D3  Controls. The same H on the Talavera same-day pair, and -- because corner
    indexing does not transfer to Talavera -- a substitute false-positive
    control built by splitting the September day into two pseudo-days at the
    same circuit, where no surface change exists by construction.

Also: the minimum detectable effect for the original rank criterion, and the
sensitivity of everything to the episode thresholds and to the censoring level.
"""
from __future__ import annotations

import json
import math
import pathlib
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import features as ft
import index_corners as ic

warnings.filterwarnings("ignore", category=ConvergenceWarning)
HERE = pathlib.Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def make_pipeline(C: float) -> Pipeline:
    return Pipeline([
        ("imp", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("sc", StandardScaler()),
        ("lr", LogisticRegression(penalty="l2", C=C, class_weight="balanced",
                                  solver="lbfgs", max_iter=5000)),
    ])


def balanced_accuracy(y: np.ndarray, pred: np.ndarray) -> float:
    pos = y == 1
    neg = ~pos
    if not pos.any() or not neg.any():
        return float("nan")
    return float(0.5 * (pred[pos].mean() + (1 - pred[neg]).mean()))


def best_threshold(y: np.ndarray, p: np.ndarray) -> float:
    grid = np.unique(np.round(p, 4))
    if grid.size < 2:
        return 0.5
    best, thr = -1.0, 0.5
    for t in grid:
        b = balanced_accuracy(y, (p >= t).astype(int))
        if np.isfinite(b) and b > best:
            best, thr = b, float(t)
    return thr


def cluster_bootstrap(groups: np.ndarray, stat, n_rep: int, seed: int
                      ) -> tuple[float, float, np.ndarray]:
    """Resample whole boot segments with replacement. The boot segment is the
    unit of independence: episodes inside one are the same lap sequence."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    idx_by_g = {g: np.flatnonzero(groups == g) for g in uniq}
    vals = []
    for _ in range(n_rep):
        pick = rng.choice(uniq, size=uniq.size, replace=True)
        idx = np.concatenate([idx_by_g[g] for g in pick])
        v = stat(idx)
        if np.isfinite(v):
            vals.append(v)
    if not vals:
        return float("nan"), float("nan"), np.asarray([])
    v = np.asarray(vals)
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)), v


def reliability(y: np.ndarray, p: np.ndarray, bins: int) -> list[dict]:
    edges = np.linspace(0.0, 1.0, bins + 1)
    out = []
    for i in range(bins):
        m = (p >= edges[i]) & (p < edges[i + 1] if i < bins - 1 else p <= 1.0)
        out.append({"bin_lo": float(edges[i]), "bin_hi": float(edges[i + 1]),
                    "n": int(m.sum()),
                    "mean_predicted": float(p[m].mean()) if m.any() else None,
                    "observed_frequency": float(y[m].mean()) if m.any() else None})
    return out


# ---------------------------------------------------------------------------
# corpus assembly and cadence-control estimands
# ---------------------------------------------------------------------------
CONTROL_MODES = ("nominal", "grid_only", "roll_rate_matched",
                 "resegmented", "combined")


def build_corpus(
        cfg: dict, circuit: str, ep_cfg: dict | None = None,
        censor_bar: float | None = None, seed: int = 42,
        control: str = "nominal", cadence: dict | None = None
        ) -> tuple[pd.DataFrame, dict]:
    """Build one explicitly named cadence-control estimand.

    ``grid_only`` and ``roll_rate_matched`` retain nominal episodes.
    ``resegmented`` and ``combined`` pass the matched roll grid into the complete
    indexing pass before any episode boundary exists.  One supplied ``cadence``
    object should be reused across all variants for a seed.
    """
    if control not in CONTROL_MODES:
        raise ValueError(f"unknown control {control!r}; expected {CONTROL_MODES}")
    needs_cadence = control != "nominal"
    if needs_cadence and cadence is None:
        cadence = ft.cadence_realisation(cfg, circuit, seed)
    grid = cadence["grid"] if needs_cadence and cadence is not None else None
    updates = (cadence["updates"] if control in ("roll_rate_matched", "combined")
               and cadence is not None else None)
    index_grid = grid if control in ("resegmented", "combined") else None
    idx = ic.index_circuit(cfg, circuit, ep_cfg=ep_cfg, verbose=False,
                           lean_override=index_grid)
    ep = idx["episodes"]
    if not len(ep):
        return ep, idx
    feature_grid = grid if needs_cadence else None
    E = ft.episode_features(cfg, circuit, ep, censor_bar=censor_bar,
                            lean_override=feature_grid,
                            lean_update_override=updates)
    E["_circuit"] = circuit
    E["_censor_bar"] = float(
        cfg["censoring"]["brake_front_bar"] if censor_bar is None else censor_bar)
    E["_control"] = control
    return E, idx


def corpus_diagnostics(E: pd.DataFrame, cfg: dict) -> dict:
    """Counts and duration summaries before and after detector eligibility."""
    if not len(E):
        return {"total": 0, "status": "empty"}
    valid = E[E["valid"]].copy()
    counts = valid.groupby("group").size()
    retained = sorted(map(str, counts[counts >=
        cfg["detector"]["min_episodes_per_group"]].index))
    kept = valid[valid["group"].isin(retained)]

    def counts_of(frame: pd.DataFrame) -> dict:
        return {
            "total": int(len(frame)),
            "by_day": {str(k): int(v) for k, v in frame.groupby("day").size().items()},
            "by_label": {str(int(k)): int(v) for k, v in
                         frame.groupby("label").size().items()},
            "by_session": {str(k): int(v) for k, v in
                           frame.groupby("session").size().items()},
        }

    duration = E["duration_s"].to_numpy(float)
    return {
        **counts_of(E),
        "indexed": int((E["corner_k"] >= 0).sum()),
        "unindexed": int((E["corner_k"] < 0).sum()),
        "valid": counts_of(valid),
        "detector_retained": counts_of(kept),
        "retained_groups": retained,
        "n_retained_groups": int(len(retained)),
        "duration_s": {
            "mean": float(np.mean(duration)),
            "median": float(np.median(duration)),
            "min": float(np.min(duration)),
            "max": float(np.max(duration)),
        },
    }


def match_episode_corpora(nominal: pd.DataFrame, control: pd.DataFrame,
                           cfg: dict) -> dict:
    """Deterministic one-to-one temporal matching with permitted unmatched rows."""
    rule = cfg["cadence_control"]["episode_matching"]
    candidates = []
    for ni, n in nominal.iterrows():
        csub = control[(control["session"] == n["session"])
                       & (control["boot_id"] == n["boot_id"])
                       & (control["sign"] == n["sign"])]
        for ci, c in csub.iterrows():
            inter = max(0.0, min(float(n["t1"]), float(c["t1"]))
                        - max(float(n["t0"]), float(c["t0"])))
            union = max(float(n["t1"]), float(c["t1"])) \
                - min(float(n["t0"]), float(c["t0"]))
            iou = inter / union if union > 0 else 0.0
            midpoint = abs((float(n["t0"]) + float(n["t1"])) / 2.0
                           - (float(c["t0"]) + float(c["t1"])) / 2.0)
            if (iou >= float(rule["minimum_temporal_iou"])
                    and midpoint <= float(rule["maximum_midpoint_distance_s"])):
                candidates.append((-iou, midpoint, int(ni), int(ci)))
    used_n, used_c, pairs = set(), set(), []
    for neg_iou, midpoint, ni, ci in sorted(candidates):
        if ni in used_n or ci in used_c:
            continue
        used_n.add(ni)
        used_c.add(ci)
        n, c = nominal.loc[ni], control.loc[ci]
        pairs.append({
            "nominal_index": ni, "control_index": ci,
            "temporal_iou": float(-neg_iou),
            "midpoint_distance_s": float(midpoint),
            "session": str(n["session"]), "boot_id": int(n["boot_id"]),
            "day": str(n["day"]), "label_nominal": int(n["label"]),
            "label_control": int(c["label"]), "sign": float(n["sign"]),
            "duration_nominal_s": float(n["duration_s"]),
            "duration_control_s": float(c["duration_s"]),
            "duration_delta_s": float(c["duration_s"] - n["duration_s"]),
        })
    by_day = {}
    for day in sorted(set(map(str, nominal["day"])) | set(map(str, control["day"]))):
        mn = sum(p["day"] == day for p in pairs)
        by_day[day] = {
            "nominal": int((nominal["day"].astype(str) == day).sum()),
            "control": int((control["day"].astype(str) == day).sum()),
            "matched": int(mn),
        }
    delta = np.asarray([p["duration_delta_s"] for p in pairs], float)
    return {
        "rule": rule,
        "n_nominal": int(len(nominal)), "n_control": int(len(control)),
        "n_matched": int(len(pairs)),
        "n_unmatched_nominal": int(len(nominal) - len(used_n)),
        "n_unmatched_control": int(len(control) - len(used_c)),
        "unmatched_nominal_indices": sorted(set(map(int, nominal.index)) - used_n),
        "unmatched_control_indices": sorted(set(map(int, control.index)) - used_c),
        "label_mismatches": int(sum(p["label_nominal"] != p["label_control"]
                                    for p in pairs)),
        "by_day": by_day,
        "matched_duration_delta_s": {
            "mean": float(delta.mean()) if delta.size else None,
            "median": float(np.median(delta)) if delta.size else None,
            "mean_absolute": float(np.mean(np.abs(delta))) if delta.size else None,
            "min": float(delta.min()) if delta.size else None,
            "max": float(delta.max()) if delta.size else None,
        },
        "pairs": pairs,
    }


def feature_change_audit(nominal: pd.DataFrame, control: pd.DataFrame,
                         matching: dict | None = None) -> dict:
    """Exact and numerical feature equality over fixed or explicitly matched rows."""
    if matching is None:
        if len(nominal) != len(control):
            raise ValueError("fixed-corpus feature audit requires equal row counts")
        pairs = list(zip(nominal.index, control.index))
    else:
        pairs = [(p["nominal_index"], p["control_index"])
                 for p in matching["pairs"]]
    out = {}
    for name in ft.FEATURE_NAMES:
        a = np.asarray([nominal.loc[i, name] for i, _ in pairs], float)
        b = np.asarray([control.loc[j, name] for _, j in pairs], float)
        same_nan = np.isnan(a) & np.isnan(b)
        value_equal = (a == b) | same_nan
        bits_equal = a.astype(np.float64, copy=False).view(np.uint64) \
            == b.astype(np.float64, copy=False).view(np.uint64)
        finite = np.isfinite(a) & np.isfinite(b)
        abs_delta = np.abs(b[finite] - a[finite])
        out[name] = {
            "n_pairs": int(len(pairs)),
            "n_bit_identical": int(bits_equal.sum()),
            "n_value_identical_treating_nan_equal": int(value_equal.sum()),
            "n_changed": int((~value_equal).sum()),
            "bit_identical": bool(bits_equal.all()),
            "value_identical_treating_nan_equal": bool(value_equal.all()),
            "n_finite_pairs": int(finite.sum()),
            "mean_absolute_change": (float(abs_delta.mean())
                                     if abs_delta.size else None),
            "max_absolute_change": (float(abs_delta.max())
                                    if abs_delta.size else None),
        }
    return out


# ---------------------------------------------------------------------------
# D2 -- the detector
# ---------------------------------------------------------------------------
def _feature_matrix(E: pd.DataFrame, names: list[str], cfg: dict,
                    training_groups: set[str]) -> tuple[np.ndarray, float | None]:
    """Build features using only training-fold pressure normalisation.

    TBI and its missingness flag depend on ``p_ref``.  They are therefore
    reconstructed for every inner and outer training split.  All other feature
    coordinates were formed without corpus-level fitted quantities.
    """
    needs_tbi = ("tbi_censored" in names or "miss_tbi_censored" in names)
    p_ref = None
    tbi = None
    if needs_tbi:
        circuit_values = E["_circuit"].dropna().unique()
        censor_values = E["_censor_bar"].dropna().unique()
        if circuit_values.size != 1 or censor_values.size != 1:
            raise ValueError("detector corpus must have one circuit and censor level")
        p_ref = ft.reference_pressure(
            cfg, str(circuit_values[0]), float(censor_values[0]), training_groups)
        fc = cfg["features"]["tbi"]
        tbi = np.asarray([
            ft.trail_braking_index(
                np.asarray(row["_tbi_t"], float),
                np.asarray(row["_tbi_pressure"], float),
                np.asarray(row["_tbi_lean"], float),
                float(p_ref), kappa_p=float(fc["kappa_p"]),
                gamma=float(fc["gamma"]))
            for _, row in E.iterrows()
        ], float)
    columns = []
    for name in names:
        if name == "tbi_censored":
            columns.append(tbi)
        elif name == "miss_tbi_censored":
            columns.append((~np.isfinite(tbi)).astype(float))
        else:
            columns.append(E[name].to_numpy(float))
    return np.column_stack(columns), p_ref


def fit_detector(E: pd.DataFrame, cfg: dict, seed: int,
                 feature_names: list[str] | None = None) -> dict:
    det = cfg["detector"]
    names = feature_names or ft.FEATURE_NAMES
    E = E[E["valid"]].copy()
    counts = E.groupby("group").size()
    keep = counts[counts >= det["min_episodes_per_group"]].index
    E = E[E["group"].isin(keep)].reset_index(drop=True)
    y = E["label"].to_numpy(int)
    g = E["group"].astype(str).to_numpy()
    if np.unique(y).size < 2 or np.unique(g).size < 3:
        return {"status": "not evaluable",
                "reason": "fewer than two classes or three boot segments"}

    logo = LeaveOneGroupOut()
    oof = np.full(y.size, np.nan)
    pred_oof = np.full(y.size, np.nan)
    thr_folds, C_folds, p_ref_folds = [], [], []
    dummy = np.zeros((len(E), 1), float)
    matrix_cache: dict[tuple[str, ...], tuple[np.ndarray, float | None]] = {}

    def matrix(groups: set[str]) -> tuple[np.ndarray, float | None]:
        key = tuple(sorted(groups))
        if key not in matrix_cache:
            matrix_cache[key] = _feature_matrix(E, names, cfg, set(key))
        return matrix_cache[key]

    for tr, te in logo.split(dummy, y, g):
        if np.unique(y[tr]).size < 2:
            continue
        gi = g[tr]
        # Inner OOF scores serve two roles: selecting C and fixing this outer
        # fold's decision threshold. Neither quantity sees outer training in-sample
        # predictions or the held-out outer fold.
        bestC, bestA, best_inner = det["C_grid"][0], -1.0, None
        for C in det["C_grid"]:
            inner = np.full(tr.size, np.nan)
            for itr, ite in LeaveOneGroupOut().split(dummy[tr], y[tr], gi):
                if np.unique(y[tr][itr]).size < 2:
                    continue
                fit_groups = set(map(str, gi[itr]))
                Xall, _ = matrix(fit_groups)
                m = make_pipeline(C).fit(Xall[tr[itr]], y[tr][itr])
                inner[ite] = m.predict_proba(Xall[tr[ite]])[:, 1]
            inner_ok = np.isfinite(inner)
            if inner_ok.sum() < 4 or np.unique(y[tr][inner_ok]).size < 2:
                continue
            score = roc_auc_score(y[tr][inner_ok], inner[inner_ok])
            if score > bestA:
                bestA, bestC, best_inner = score, C, inner.copy()
        fit_groups = set(map(str, g[tr]))
        X_outer, p_ref = matrix(fit_groups)
        model = make_pipeline(bestC).fit(X_outer[tr], y[tr])
        if best_inner is None:
            threshold = 0.5
        else:
            inner_ok = np.isfinite(best_inner)
            threshold = best_threshold(y[tr][inner_ok], best_inner[inner_ok])
        thr_folds.append(float(threshold))
        C_folds.append(bestC)
        p_ref_folds.append(p_ref)
        oof[te] = model.predict_proba(X_outer[te])[:, 1]
        pred_oof[te] = (oof[te] >= threshold).astype(int)

    ok = np.isfinite(oof) & np.isfinite(pred_oof)
    y_o, p_o, g_o = y[ok], oof[ok], g[ok]
    pred = pred_oof[ok].astype(int)

    def _auc(idx):
        yy = y_o[idx]
        return roc_auc_score(yy, p_o[idx]) if np.unique(yy).size == 2 else np.nan

    def _ba(idx):
        return balanced_accuracy(y_o[idx], pred[idx])

    def _br(idx):
        return brier_score_loss(y_o[idx], p_o[idx]) if np.unique(y_o[idx]).size == 2 else np.nan

    nb = cfg["bootstrap_replicates"]
    auc_lo, auc_hi, _ = cluster_bootstrap(g_o, _auc, nb, seed)
    ba_lo, ba_hi, _ = cluster_bootstrap(g_o, _ba, nb, seed + 1)
    br_lo, br_hi, _ = cluster_bootstrap(g_o, _br, nb, seed + 2)

    return {
        "status": "ok",
        "n_episodes": int(y_o.size),
        "n_episodes_positive": int((y_o == 1).sum()),
        "n_groups": int(np.unique(g_o).size),
        "groups": sorted(set(map(str, np.unique(g_o)))),
        "threshold_per_fold": thr_folds,
        "threshold_rule": "maximise balanced accuracy on inner OOF scores within each outer training set",
        "C_per_fold": C_folds,
        "p_ref_bar_per_fold": p_ref_folds,
        "p_ref_rule": "Q95 of censored braking pressure from outer training boot segments only",
        "AUC": float(roc_auc_score(y_o, p_o)),
        "AUC_ci95": [auc_lo, auc_hi],
        "balanced_accuracy": balanced_accuracy(y_o, pred),
        "balanced_accuracy_ci95": [ba_lo, ba_hi],
        "brier": float(brier_score_loss(y_o, p_o)),
        "brier_ci95": [br_lo, br_hi],
        "reliability": reliability(y_o, p_o, det["reliability_bins"]),
        "oof": p_o, "y": y_o, "g": g_o,
        "kept_index": np.flatnonzero(ok), "episodes": E,
    }


def _eligible(E: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    det = cfg["detector"]
    Ev = E[E["valid"]].copy()
    counts = Ev.groupby("group").size()
    return Ev[Ev["group"].isin(
        counts[counts >= det["min_episodes_per_group"]].index)
        ].reset_index(drop=True)


def single_feature_score_baseline(E: pd.DataFrame, cfg: dict) -> dict:
    """Best one-dimensional continuous score, chosen inside each training fold.

    The feature, its direction, its fold-local pressure reference and its
    imputation value are all fixed on the outer training set, so the reported
    AUC is an out-of-fold quantity and the per-fold selection is a result in its
    own right: a coordinate that wins every fold is the one carrying the
    separation.
    """
    names = ft.FEATURE_NAMES
    Ev = _eligible(E, cfg)
    y = Ev["label"].to_numpy(int)
    g = Ev["group"].astype(str).to_numpy()
    if np.unique(y).size < 2 or np.unique(g).size < 3:
        return {"status": "not evaluable",
                "reason": "fewer than two classes or three boot segments"}
    logo = LeaveOneGroupOut()
    oof = np.full(y.size, np.nan)
    chosen: list[str] = []
    dummy = np.zeros((len(Ev), 1), float)
    for tr, te in logo.split(dummy, y, g):
        if np.unique(y[tr]).size < 2:
            continue
        X, _ = _feature_matrix(Ev, names, cfg, set(map(str, g[tr])))
        best, bn = -1.0, names[0]
        for j, nm in enumerate(names):
            v = X[tr][:, j]
            finite = np.isfinite(v)
            if finite.sum() < 5 or np.unique(y[tr][finite]).size < 2:
                continue
            score = roc_auc_score(y[tr][finite], v[finite])
            score = max(score, 1 - score)
            if score > best:
                best, bn = score, nm
        chosen.append(bn)
        j = names.index(bn)
        med = np.nanmedian(X[tr][:, j])
        v_tr = np.where(np.isfinite(X[tr][:, j]), X[tr][:, j], med)
        sign = 1.0 if roc_auc_score(y[tr], v_tr) >= 0.5 else -1.0
        v_te = np.where(np.isfinite(X[te][:, j]), X[te][:, j], med)
        oof[te] = sign * v_te
    ok = np.isfinite(oof)
    if not ok.any() or np.unique(y[ok]).size < 2:
        return {"status": "not evaluable",
                "reason": "no scored fold carries both classes"}
    return {
        "status": "ok",
        "AUC": float(roc_auc_score(y[ok], oof[ok])),
        "features_chosen_per_fold": chosen,
        "feature_selection_counts": {nm: int(chosen.count(nm))
                                     for nm in sorted(set(chosen))},
        "n_folds_scored": int(len(chosen)),
        "feature_selected_in_every_fold": (
            chosen[0] if chosen and len(set(chosen)) == 1 else None),
        "note": "one continuous feature score; feature, direction, TBI reference "
                "and imputation value are fixed on each outer training set",
    }


def detector_baselines(E: pd.DataFrame, cfg: dict, seed: int, nominal: dict
                       ) -> dict:
    names = ft.FEATURE_NAMES
    Ev = _eligible(E, cfg)
    y = Ev["label"].to_numpy(int)
    g = Ev["group"].to_numpy()
    rng = np.random.default_rng(seed)
    out: dict = {}

    maj = int(np.bincount(y).argmax())
    out["majority_class"] = {
        "AUC": 0.5,
        "balanced_accuracy": balanced_accuracy(y, np.full(y.size, maj)),
        "brier": float(np.mean((y - y.mean()) ** 2)),
        "note": "predicts the majority class for every episode",
    }

    one_feature = single_feature_score_baseline(Ev, cfg)
    out["best_single_feature_score"] = one_feature
    out["best_single_feature_threshold"] = dict(
        one_feature,
        compatibility_note="legacy key; this is a continuous score, not a binary threshold classifier")

    # Features permuted across episodes. TBI source arrays move with their row so
    # fold-local pressure normalisation does not silently undo its permutation.
    aucs = []
    for _ in range(20):
        perm = rng.permutation(len(Ev))
        assigned = {n: Ev[n].to_numpy()[perm] for n in names}
        for n in ("_tbi_t", "_tbi_pressure", "_tbi_lean"):
            assigned[n] = Ev[n].to_numpy(dtype=object)[perm]
        r = fit_detector(Ev.assign(**assigned), cfg, seed)
        if r.get("status") == "ok":
            aucs.append(r["AUC"])
    out["permuted_features"] = {
        "AUC_mean": float(np.mean(aucs)) if aucs else None,
        "AUC_std": float(np.std(aucs)) if aucs else None,
        "n_repeats": len(aucs),
        "note": "feature rows shuffled across episodes; the label structure is "
                "untouched",
    }

    # day label permuted at the boot-segment level: the honest null, because the
    # label is constant inside a segment and segments are the unit of sampling
    uniq_g = np.unique(g)
    lab_by_g = {gg: int(y[g == gg][0]) for gg in uniq_g}
    base = np.asarray([lab_by_g[gg] for gg in uniq_g])
    aucs = []
    for _ in range(50):
        perm = rng.permutation(base)
        mapping = dict(zip(uniq_g, perm))
        Ep = Ev.assign(label=[mapping[gg] for gg in g])
        if np.unique(Ep["label"]).size < 2:
            continue
        r = fit_detector(Ep, cfg, seed)
        if r.get("status") == "ok":
            aucs.append(r["AUC"])
    out["permuted_day_labels_by_segment"] = {
        "AUC_mean": float(np.mean(aucs)) if aucs else None,
        "AUC_std": float(np.std(aucs)) if aucs else None,
        "AUC_p95": float(np.percentile(aucs, 95)) if aucs else None,
        "n_repeats": len(aucs),
        "p_value": (float(np.mean(np.asarray(aucs) >= nominal["AUC"]))
                    if aucs and nominal.get("AUC") else None),
        "note": "day labels permuted over whole boot segments; this is the null "
                "the cluster structure actually allows",
    }

    # Missingness alone. TBI missingness is rebuilt fold-wise by _feature_matrix;
    # its placeholder exists only to satisfy the dataframe schema.
    miss_names = [f"miss_{n}" for n in names]
    Em = Ev.copy()
    for n, mn in zip(names, miss_names):
        Em[mn] = (~np.isfinite(Ev[n].to_numpy(float))).astype(float)
    if Em[miss_names].to_numpy().std(axis=0).max() > 0:
        rm = fit_detector(Em, cfg, seed, feature_names=miss_names)
        out["missingness_only"] = {
            k: rm[k] for k in ("AUC", "AUC_ci95", "balanced_accuracy", "brier")
            if k in rm}
        out["missingness_only"]["note"] = (
            "the detector is given ONLY which features are missing, not their "
            "values; its score shows that channel presence suffices for day "
            "discrimination, but does not identify whether the pattern arose "
            "from logger configuration, behaviour, or another day-level change")
    else:
        out["missingness_only"] = {"status": "no missingness variation"}
    return out


def feature_ablation(E: pd.DataFrame, cfg: dict, seed: int, nominal_auc: float
                     ) -> dict:
    out = {"leave_one_feature_out": {}, "single_feature_auc": {}}
    for nm in ft.FEATURE_NAMES:
        sub = [n for n in ft.FEATURE_NAMES if n != nm]
        r = fit_detector(E, cfg, seed, feature_names=sub)
        out["leave_one_feature_out"][nm] = {
            "AUC_without": r.get("AUC"),
            "delta_AUC": (None if r.get("AUC") is None
                          else float(nominal_auc - r["AUC"])),
        }
        r1 = fit_detector(E, cfg, seed, feature_names=[nm])
        out["single_feature_auc"][nm] = r1.get("AUC")
    return out


def per_corner_evidence(res: dict) -> dict:
    E = res["episodes"].iloc[res["kept_index"]].copy()
    E["model_score"] = res["oof"]
    out = {}
    for k, g in E[E["corner_k"] >= 0].groupby("corner_k"):
        a = g[g["label"] == 1]
        b = g[g["label"] == 0]
        auc = None
        if len(a) >= 2 and len(b) >= 2:
            auc = float(roc_auc_score(g["label"], g["model_score"]))
        out[int(k)] = {"n_day_a": int(len(a)), "n_day_b": int(len(b)),
                       "mean_model_score_day_a": (float(a["model_score"].mean())
                                                  if len(a) else None),
                       "mean_model_score_day_b": (float(b["model_score"].mean())
                                                  if len(b) else None),
                       "within_corner_auc": auc}
    vals = [v["within_corner_auc"] for v in out.values()
            if v["within_corner_auc"] is not None]
    return {"per_corner": out,
            "n_corners_with_both_days": len(vals),
            "within_corner_auc_spread": (
                {"min": float(np.min(vals)), "median": float(np.median(vals)),
                 "max": float(np.max(vals))} if vals else None),
            "interpretation": (
                "evidence spread evenly over corners is evidence that the "
                "detector learned the day, not a localised surface state")}


# ---------------------------------------------------------------------------
# D1 -- corner-matched contrast
# ---------------------------------------------------------------------------
def corner_contrast(E: pd.DataFrame, cfg: dict, seed: int,
                    pos_days: tuple[str, ...] = ("a",),
                    neg_days: tuple[str, ...] = ("b",),
                    index_name: str | None = None,
                    min_per_corner: int | None = None) -> dict:
    con = cfg["contrast"]
    idxn = index_name or cfg["features"]["primary_index"]
    minn = min_per_corner or con["min_episodes_per_corner_per_day"]
    D = E[E["valid"] & (E["corner_k"] >= 0)].copy()
    D = D[D["day"].isin(pos_days + neg_days)]
    D["pos"] = D["day"].isin(pos_days).astype(int)

    S, detail = {}, {}
    for k, g in D.groupby("corner_k"):
        a = g.loc[g["pos"] == 1, idxn].dropna().to_numpy(float)
        b = g.loc[g["pos"] == 0, idxn].dropna().to_numpy(float)
        detail[int(k)] = {"n_pos": int(a.size), "n_neg": int(b.size)}
        if a.size < minn or b.size < minn:
            continue
        sd = np.sqrt(((a.size - 1) * a.var(ddof=1) + (b.size - 1) * b.var(ddof=1))
                     / max(a.size + b.size - 2, 1))
        if not np.isfinite(sd) or sd <= 1e-9:
            continue
        S[int(k)] = float((a.mean() - b.mean()) / sd)
    if len(S) < 3:
        return {"status": "not evaluable",
                "reason": f"only {len(S)} corners carry at least {minn} episodes "
                          "on both sides of the contrast",
                "n_corners_evaluable": len(S), "per_corner_counts": detail,
                "index": idxn, "min_per_corner": minn}

    ks = np.asarray(sorted(S))
    sv = np.asarray([S[k] for k in ks])

    # ORIENTATION. S_k is the day-(a) minus day-(b) contrast of the primary
    # index, which is peak roll angle. The physical hypothesis stated in the
    # manuscript is that a rider who perceives reduced grip leans LESS, so a
    # locally damp corner of day (a) moves S_k DOWNWARD, not upward. The frozen
    # plan ranked S_k descending and looked for the two largest, which searches
    # the opposite tail; the analysis plan was internally frozen but wrong on
    # this point, and the direction is corrected here rather than preserved.
    # The oriented score is the sign-flipped contrast,
    #     D_k = (m_b - m_a) / s_k = -S_k,
    # so that a larger D_k means a larger local roll REDUCTION on the declared
    # damp day. Ranking, the two released corners, H, its null and the minimum
    # detectable effect are all formed on D_k. S_k is still published unchanged,
    # with its interval, so that a reader can recover either orientation.
    dv = -sv
    order = ks[np.argsort(dv)[::-1]]
    H = float(np.mean(np.sort(dv)[::-1][:2]) - np.median(dv))

    # cluster bootstrap of every S_k, resampling boot segments
    groups = D["group"].to_numpy()
    nb = cfg["bootstrap_replicates"]
    ci = {}
    for k in ks:
        m = D["corner_k"].to_numpy() == k
        sub = D[m]

        def _s(idx, sub=sub, idxn=idxn):
            gg = sub.iloc[idx]
            a = gg.loc[gg["pos"] == 1, idxn].dropna().to_numpy(float)
            b = gg.loc[gg["pos"] == 0, idxn].dropna().to_numpy(float)
            if a.size < 2 or b.size < 2:
                return np.nan
            sd = np.sqrt(((a.size - 1) * a.var(ddof=1) + (b.size - 1) * b.var(ddof=1))
                         / max(a.size + b.size - 2, 1))
            return (a.mean() - b.mean()) / sd if sd > 1e-9 else np.nan

        lo, hi, _ = cluster_bootstrap(sub["group"].to_numpy(), _s, nb, seed + int(k))
        ci[int(k)] = [lo, hi]

    # Reference distributions for H, and why neither of them is a test.
    #
    # The day label was not assigned episode by episode. Every episode inside
    # one boot segment carries the same day, the same logger configuration and
    # one contiguous stretch of riding, and every segment inside one day carries
    # the same declared surface. The exchangeable unit at which the label was
    # actually set is therefore the DAY, and the corpus holds exactly two of
    # them, so no randomisation distribution of the label exists: with two
    # assignment units the smallest attainable two-sided level is 1/2. The
    # frozen plan shuffled the label between episodes within a corner, which
    # treats strongly dependent observations as independent and yields
    # anticonservative tail areas. That shuffle is kept because it is what was
    # frozen, but it is reported as a REFERENCE DISTRIBUTION and no longer as a
    # p-value, and a second reference that preserves whole boot segments is
    # reported beside it so the cost of the independence assumption is visible.
    rng = np.random.default_rng(seed)
    nperm = cfg["permutation_replicates"]
    vals = D[idxn].to_numpy(float)
    kk = D["corner_k"].to_numpy()
    pp = D["pos"].to_numpy()
    gg_all = D["group"].astype(str).to_numpy()

    def _H_of(labels: np.ndarray) -> float:
        sv_r = []
        for k in ks:
            m = kk == k
            a = vals[m & (labels == 1)]
            b = vals[m & (labels == 0)]
            a = a[np.isfinite(a)]
            b = b[np.isfinite(b)]
            if a.size < 2 or b.size < 2:
                sv_r.append(np.nan)
                continue
            sd = np.sqrt(((a.size - 1) * a.var(ddof=1)
                          + (b.size - 1) * b.var(ddof=1))
                         / max(a.size + b.size - 2, 1))
            sv_r.append((a.mean() - b.mean()) / sd if sd > 1e-9 else np.nan)
        dv_r = -np.asarray(sv_r, float)
        dv_r = dv_r[np.isfinite(dv_r)]
        if dv_r.size < 3:
            return float("nan")
        return float(np.mean(np.sort(dv_r)[::-1][:2]) - np.median(dv_r))

    # (i) episode-level shuffle within corner -- the frozen one, invalid as a test
    Hs = np.empty(nperm)
    for r in range(nperm):
        pp_s = pp.copy()
        for k in ks:
            m = kk == k
            pp_s[m] = rng.permutation(pp[m])
        Hs[r] = _H_of(pp_s)
    Hs = Hs[np.isfinite(Hs)]
    exc_ep = (float((1 + np.sum(Hs >= H)) / (1 + Hs.size))
              if Hs.size else float("nan"))

    # (ii) cluster-preserving shuffle: whole boot segments keep their episodes
    #      and exchange the day label among themselves. This respects the
    #      dependence unit, but it still does not randomise the surface, which
    #      was set once per day, so it is a reference and not a test either.
    seg_ids = np.asarray(sorted(set(gg_all.tolist())))
    seg_label = np.asarray([int(pp[gg_all == g][0]) for g in seg_ids])
    Hs_seg = np.empty(nperm)
    for r in range(nperm):
        lab_s = rng.permutation(seg_label)
        mapping = {g: int(v) for g, v in zip(seg_ids, lab_s)}
        pp_s = np.asarray([mapping[g] for g in gg_all], int)
        Hs_seg[r] = _H_of(pp_s)
    n_seg_finite = int(np.isfinite(Hs_seg).sum())
    Hs_seg = Hs_seg[np.isfinite(Hs_seg)]
    exc_seg = (float((1 + np.sum(Hs_seg >= H)) / (1 + Hs_seg.size))
               if Hs_seg.size else float("nan"))

    return {
        "status": "ok",
        "index": idxn,
        "min_per_corner": minn,
        "n_corners_evaluable": int(ks.size),
        "n_corners_template": int(E["corner_k"].max() + 1),
        "S_k": {int(k): float(S[k]) for k in ks},
        "S_k_ci95": ci,
        "D_k": {int(k): float(-S[k]) for k in ks},
        "orientation": (
            "D_k = -S_k = (m_b - m_a)/s_k is the oriented roll-reduction score: "
            "a larger D_k means the declared damp day was ridden with LESS peak "
            "roll in corner k, which is the direction the stated physical "
            "hypothesis predicts. Ranking, the released corners and H are "
            "formed on D_k; S_k is published unchanged so either orientation "
            "can be recovered."),
        "ranking_desc": [int(k) for k in order],
        "top2_corners": [int(order[0]), int(order[1])],
        "S_median": float(np.median(sv)),
        "D_median": float(np.median(dv)),
        "H": H,
        "H_inference_status": (
            "DESCRIPTIVE. The day label is constant within a boot segment and "
            "within a day, and the corpus holds two days, so no valid "
            "randomisation distribution of the surface label exists. The two "
            "exceedance fractions below are reference distributions, not "
            "p-values, and no inferential claim is made from them."),
        "H_reference_episode_shuffle": {
            "exceedance_fraction": exc_ep,
            "null_mean": float(np.mean(Hs)) if Hs.size else None,
            "null_p95": float(np.percentile(Hs, 95)) if Hs.size else None,
            "n_replicates": int(Hs.size),
            "unit": "episode within corner",
            "validity": ("assumes episodes are exchangeable within a corner, "
                         "which the acquisition design violates; retained "
                         "because it is what the frozen plan specified, and "
                         "reported as anticonservative"),
        },
        "H_reference_segment_shuffle": {
            "exceedance_fraction": exc_seg,
            "null_mean": float(np.mean(Hs_seg)) if Hs_seg.size else None,
            "null_p95": (float(np.percentile(Hs_seg, 95))
                         if Hs_seg.size else None),
            "n_replicates": int(Hs_seg.size),
            "n_replicates_finite": n_seg_finite,
            "n_segments": int(seg_ids.size),
            "unit": "whole boot segment, day label exchanged between segments",
            "validity": ("preserves the dependence unit, but the surface state "
                         "was set once per day rather than per segment, so it "
                         "is still not a randomisation test of the surface"),
        },
        "per_corner_counts": detail,
    }


def rank_criterion_fires(S: dict, target: tuple[int, int], k_top: int) -> bool:
    """Does the criterion fire for ``target``?  ``S`` holds S_k, so the ranking
    is formed on the oriented score D_k = -S_k: a damp corner is expected to be
    ridden with LESS roll, i.e. with the most NEGATIVE S_k."""
    order = sorted(S, key=lambda k: -S[k], reverse=True)[:k_top]
    return sum(1 for t in target if t in order) >= 2


# ---------------------------------------------------------------------------
# minimum detectable effect
# ---------------------------------------------------------------------------
def _mde_group_tensors(D: pd.DataFrame, ks: list[int], idxn: str
                       ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-boot-segment sufficient statistics of the primary index.

    Returns ``(TA, TB, is_a, is_b)``.  ``TA[i, j]`` holds the count, sum and sum
    of squares contributed by boot segment ``i`` to corner ``ks[j]`` on day (a),
    and is identically zero for a day-(b) segment; ``TB`` is its day-(b) twin.
    A boot segment belongs to exactly one day, so the two tensors have disjoint
    support and a resample expressed as segment counts maps onto both by one
    matrix product.  Nothing here changes the estimand: the contrast of any
    multiset of whole segments is a function of these statistics alone.
    """
    kpos = {int(k): j for j, k in enumerate(ks)}
    groups = sorted(map(str, D["group"].unique()))
    gpos = {g: i for i, g in enumerate(groups)}
    TA = np.zeros((len(groups), len(ks), 3), float)
    TB = np.zeros((len(groups), len(ks), 3), float)
    is_a = np.zeros(len(groups), bool)
    is_b = np.zeros(len(groups), bool)
    grp = D["group"].astype(str).to_numpy()
    cor = D["corner_k"].to_numpy(int)
    lab = D["label"].to_numpy(int)
    val = D[idxn].to_numpy(float)
    for i in range(val.size):
        j = kpos.get(int(cor[i]))
        if j is None or not np.isfinite(val[i]):
            continue
        row = gpos[grp[i]]
        T = TA if lab[i] == 1 else TB
        (is_a if lab[i] == 1 else is_b)[row] = True
        T[row, j, 0] += 1.0
        T[row, j, 1] += val[i]
        T[row, j, 2] += val[i] * val[i]
    return TA, TB, is_a, is_b


def _contrasts_from_stats(SA: np.ndarray, SB: np.ndarray) -> np.ndarray:
    """Standardised day-(a) minus day-(b) contrast per corner, from statistics.

    ``SA`` and ``SB`` are ``(..., n_corners, 3)`` arrays of count, sum and sum of
    squares.  The formula is the one frozen in ``corner_contrast``: difference of
    means over the pooled within-corner standard deviation.  A corner with fewer
    than two episodes on either side, or with no within-corner spread, returns
    NaN and drops out of the ranking exactly as it does there.
    """
    na, sa, qa = SA[..., 0], SA[..., 1], SA[..., 2]
    nb, sb, qb = SB[..., 0], SB[..., 1], SB[..., 2]
    with np.errstate(invalid="ignore", divide="ignore"):
        ma = sa / na
        mb = sb / nb
        va = (qa - sa * sa / na) / (na - 1.0)
        vb = (qb - sb * sb / nb) / (nb - 1.0)
        sd = np.sqrt(np.maximum(
            ((na - 1.0) * va + (nb - 1.0) * vb)
            / np.maximum(na + nb - 2.0, 1.0), 0.0))
        c = (ma - mb) / sd
    bad = (na < 2) | (nb < 2) | ~np.isfinite(sd) | (sd <= 1e-9) | ~np.isfinite(c)
    return np.where(bad, np.nan, c)


def _inject(T: np.ndarray, cols: np.ndarray, delta: float) -> np.ndarray:
    """Shift the day-(a) index of selected corners by ``delta``, exactly.

    Adding a constant to every affected episode changes the count not at all,
    the sum by ``n * delta`` and the sum of squares by ``2 * delta * sum +
    n * delta**2``.  Applying it to the statistics is algebraically identical to
    applying it to the episodes and then recomputing them.
    """
    if delta == 0.0 or not cols.size:
        return T
    out = T.copy()
    n = out[..., cols, 0]
    s = out[..., cols, 1]
    out[..., cols, 2] = out[..., cols, 2] + 2.0 * delta * s + n * delta * delta
    out[..., cols, 1] = s + n * delta
    return out


def minimum_detectable_effect(E: pd.DataFrame, cfg: dict, seed: int,
                              episodes_per_corner: int | None = None) -> dict:
    """Power of the COMPLETE frozen criterion: rank AND interval.

    One simulation resamples whole boot segments with replacement within each
    day, injects a roll REDUCTION of ``delta`` degrees into every day-(a)
    episode of two corners drawn at random, and then asks both questions the
    frozen plan asks: do the two target corners rank among the highest
    ``rank_criterion_k`` of the oriented score D_k = -S_k, and does each
    target's cluster-bootstrap percentile interval exclude the median oriented
    contrast of the remaining corners. A simulation counts only when both hold.

    The injected sign is negative on the raw index because the stated physical
    hypothesis is that a rider who perceives reduced grip leans less; the
    ranking is formed on D_k for the same reason. Both were positive in the
    frozen plan, which searched the wrong tail, and both are corrected here.

    The interval is the same cluster bootstrap ``corner_contrast`` runs, at the
    configured ``mde.bootstrap_replicates_per_simulation``, resampling the
    simulated segments without stratifying by day -- which is what
    ``cluster_bootstrap`` does on the real corpus, so the simulated criterion and
    the reported one are the same criterion.

    The arithmetic is carried on per-segment sufficient statistics rather than on
    materialised episode tables. That is an exact reformulation, not an
    approximation or a reduction of the replicate counts: a resample is a vector
    of segment counts, and the contrast of a resample is a function of the
    counts times those statistics.

    ``episodes_per_corner`` labels a hypothetical larger corpus: the number of
    segments drawn per day is multiplied by the integer factor that brings the
    median corner to about that many day-(a) episodes. It adds sampling, never
    new independent riding, and the realised pool is unchanged.
    """
    mde = cfg["mde"]
    con = cfg["contrast"]
    idxn = cfg["features"]["primary_index"]
    rng = np.random.default_rng(seed)
    D = E[E["valid"] & (E["corner_k"] >= 0) & E[idxn].notna()].copy()
    a_all = D[D["label"] == 1]
    b_all = D[D["label"] == 0]
    ks = sorted(int(k) for k in set(a_all["corner_k"]) & set(b_all["corner_k"]))
    if len(ks) < 4:
        return {"status": "not evaluable",
                "reason": f"only {len(ks)} corners are populated on both days; "
                          "the rank criterion needs a ranking to sit in",
                "n_corners": len(ks)}
    n_a_real = int(np.median([max(int((a_all["corner_k"] == k).sum()), 1)
                              for k in ks]))
    n_b = int(np.median([max(int((b_all["corner_k"] == k).sum()), 1)
                         for k in ks]))
    scale = 1
    if episodes_per_corner:
        scale = max(1, int(math.ceil(float(episodes_per_corner) / max(n_a_real, 1))))
    n_a = n_a_real * scale

    TA, TB, is_a, is_b = _mde_group_tensors(D, ks, idxn)
    K = len(ks)
    ia = np.flatnonzero(is_a)
    ib = np.flatnonzero(is_b)
    if ia.size < 2 or ib.size < 2:
        return {"status": "not evaluable",
                "reason": "fewer than two boot segments on one of the two days",
                "n_corners": K}
    FA = TA.reshape(TA.shape[0], K * 3)
    FB = TB.reshape(TB.shape[0], K * 3)
    m_a, m_b = ia.size * scale, ib.size * scale
    p_a = np.full(ia.size, 1.0 / ia.size)
    p_b = np.full(ib.size, 1.0 / ib.size)
    nboot = int(mde["bootstrap_replicates_per_simulation"])
    k_top = int(con["rank_criterion_k"])
    nrep = int(mde["replicates"])

    def resample_counts() -> np.ndarray:
        counts = np.zeros(TA.shape[0], float)
        counts[ia] = rng.multinomial(m_a, p_a)
        counts[ib] = rng.multinomial(m_b, p_b)
        return counts

    def nested_counts(counts: np.ndarray, reps: int) -> np.ndarray:
        total = counts.sum()
        return rng.multinomial(int(total), counts / total, size=reps).astype(float)

    # Distinct-episode masks. A resample that draws one segment twice copies its
    # episodes; a corner whose realised day-(a) pool holds a single episode then
    # shows two identical values, a within-corner variance of exactly zero and a
    # pooled standard deviation supplied entirely by the other day. The corner
    # re-enters the ranking on duplicated information, which is how the earlier
    # code violated the distinct-episode rankability rule. A corner is rankable
    # here only when the resample contains at least two DISTINCT episodes on each
    # day, which no amount of resampling can manufacture. This rule bounds the
    # true conditional firing probability at every scale. A finite Monte Carlo
    # proportion may exceed that probability bound through simulation error.
    CA = TA[..., 0]
    CB = TB[..., 0]
    MIN_DISTINCT = 2.0

    def distinct_mask(counts_2d: np.ndarray) -> np.ndarray:
        hit = (counts_2d > 0).astype(float)
        return (hit @ CA >= MIN_DISTINCT) & (hit @ CB >= MIN_DISTINCT)

    curve = []
    mde_deg = None
    for delta in mde["delta_grid_deg"]:
        rank_fires = interval_fires = fires = 0
        for _ in range(nrep):
            target = np.sort(rng.choice(K, size=2, replace=False))
            counts = resample_counts()
            # The hypothesis is LESS roll on the declared damp day, so the
            # injected effect is a reduction of the raw index on day (a).
            SA = _inject((counts @ FA).reshape(K, 3), target, -float(delta))
            SB = (counts @ FB).reshape(K, 3)
            S = _contrasts_from_stats(SA, SB)
            S = np.where(distinct_mask(counts[None, :])[0], S, np.nan)
            # The ranking is formed on the oriented score D_k = -S_k.
            Dk = -S
            valid = np.flatnonzero(np.isfinite(Dk))
            rank_ok = False
            if valid.size >= k_top:
                order = valid[np.argsort(Dk[valid])[::-1]][:k_top]
                rank_ok = bool(np.isin(target, order).all())
            if not rank_ok:
                continue
            rank_fires += 1
            other = [Dk[j] for j in valid if j not in set(target.tolist())]
            if not other:
                continue
            reference = float(np.median(other))
            nc = nested_counts(counts, nboot)
            BA = _inject((nc @ FA).reshape(nboot, K, 3), target, -float(delta))
            BB = (nc @ FB).reshape(nboot, K, 3)
            D_boot = -_contrasts_from_stats(BA, BB)
            D_boot = np.where(distinct_mask(nc), D_boot, np.nan)
            ok = True
            for j in target:
                v = D_boot[:, j]
                v = v[np.isfinite(v)]
                if v.size < 20:
                    ok = False
                    break
                lo, hi = np.percentile(v, [2.5, 97.5])
                if lo <= reference <= hi:
                    ok = False
                    break
            if ok:
                interval_fires += 1
                fires += 1
        power = fires / nrep
        curve.append({"delta_deg": float(delta), "power": float(power),
                      "rank_only_power": rank_fires / nrep,
                      "interval_condition_power": interval_fires / nrep})
        if mde_deg is None and power >= mde["power"]:
            mde_deg = float(delta)
    sd_ref = float(np.nanstd(b_all[idxn].to_numpy(float)))
    return {
        "status": "ok", "index": idxn,
        "episodes_per_corner_day_a": int(n_a),
        "episodes_per_corner_day_a_realised": int(n_a_real),
        "episodes_per_corner_day_b": int(n_b),
        "corpus_scale_factor": int(scale),
        "episodes_per_corner_scenario_note": (
            "a scenario with more episodes per corner is produced by drawing "
            "corpus_scale_factor times as many boot segments from the SAME "
            "realised pool; it adds sampling, not independent riding"),
        "n_corners": K, "n_segments_day_a": int(ia.size),
        "n_segments_day_b": int(ib.size),
        "power_curve": curve, "mde_deg": mde_deg,
        "mde_standardised": (None if mde_deg is None or sd_ref <= 0
                             else float(mde_deg / sd_ref)),
        "reference_sd_deg": sd_ref,
        "criterion": (f"both target corners rank among the highest {k_top} of "
                      "the oriented score D_k = -S_k AND each target's "
                      "cluster-bootstrap 95 percent interval excludes the "
                      "median oriented contrast of the remaining corners"),
        "orientation": (
            "the injected effect is a roll REDUCTION of delta degrees on the "
            "declared damp day, and the ranking is formed on D_k = -S_k, "
            "because the stated physical hypothesis is that reduced grip is "
            "ridden with less peak roll"),
        "rankability_rule": (
            "a corner enters the ranking of a simulated sample only when that "
            "sample contains at least two DISTINCT episodes of the corner on "
            "each day; duplicating one segment does not create within-corner "
            "information, so a corner with a single realised day-(a) episode "
            "stays unrankable at every scale factor. This bounds the true "
            "conditional firing probability, not each finite Monte Carlo "
            "estimate of that probability"),
        "resampling_unit": "boot segment, sampled with replacement within day",
        "interval_resampling_unit": (
            "boot segment of the simulated sample, sampled with replacement "
            "without stratifying by day, as in evaluate.cluster_bootstrap"),
        "bootstrap_replicates_per_simulation": nboot,
        "replicates": nrep,
        "power_target": mde["power"],
    }


def mde_versus_n(E: pd.DataFrame, cfg: dict, seed: int) -> list[dict]:
    """The same complete criterion under larger clustered resamples.

    Each entry states the scale factor actually applied, because the grid asks
    for episode counts and the resampling unit is the boot segment: the attained
    count is the realised median times an integer factor, not the requested
    number.

    This is NOT prospective campaign sizing. Every scenario draws from the same
    realised segments and the same two days, so it answers what the criterion
    would do with more episodes OF THE KIND ALREADY RECORDED, under the same
    corner population and the same unrankable corners. Sizing a campaign
    requires new independent day clusters, which no resample of this corpus can
    supply.
    """
    out = []
    for n in cfg["mde"]["episodes_per_corner_grid"]:
        r = minimum_detectable_effect(E, cfg, seed, episodes_per_corner=int(n))
        curve = r.get("power_curve") or []
        out.append({"episodes_per_corner_requested": int(n),
                    "episodes_per_corner_attained_day_a":
                        r.get("episodes_per_corner_day_a"),
                    "corpus_scale_factor": r.get("corpus_scale_factor"),
                    "mde_deg": r.get("mde_deg"),
                    "power_at_max_delta": (curve[-1]["power"] if curve else None),
                    "status": r.get("status")})
    return out
