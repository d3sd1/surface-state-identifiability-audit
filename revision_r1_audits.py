#!/usr/bin/env python3
"""revision_r1_audits.py -- analyses added in response to the first-round review.

Every block below answers a specific reviewer request and is computed on the
nominal corpus with the frozen detector unchanged. Nothing here replaces a
number produced by run_all.py; the output is written to
results/revision_r1_audits.json and read by make_numbers.py.

Blocks
    counts            continuity segments and episodes per class among the
                      segments the detector retains; riding time and lap count
                      per day; longest episodes with their largest roll-update gap
    exact_label_perm  all C(n_seg, n_pos) segment-level relabellings, each with
                      the complete nested detector refitted
    paired_folds      one model per (day-a segment, day-b segment) pair, trained
                      on the remaining segments, so every held-out fold contains
                      both classes and the AUC is computed on a common score scale
    missingness       each presence indicator with its prevalence per day and per
                      segment, its mechanism, and the AUC of each mechanism group
    staleness         detector refitted after removing episodes whose roll
                      channel was not updated for more than a fixed gap
    restricted        detector on features whose cadence does not differ between
                      days (no roll-derived and no vertical-acceleration feature)
    brake             uncensored brake distribution per day; detector and
                      trail-braking index at the uncensored level
    wheel_delay       speed-ratio feature recomputed under front/rear time shifts
    indexing          phase-tolerance sweep, recovery per day, template source,
                      and per-lap decomposition into omissions, repeated
                      identities and order violations
    vertical_cadence  matched-update missingness change: which indicators move
"""
from __future__ import annotations

import itertools
import json
import pathlib
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import evaluate as ev
import features as ft
import index_corners as ic

HERE = pathlib.Path(__file__).resolve().parent
SEED = 42
STALE_GAP_S = 2.0


def jsafe(o):
    if isinstance(o, dict):
        return {str(k): jsafe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsafe(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def fast(cfg):
    c = dict(cfg)
    c["bootstrap_replicates"] = 0
    return c


def auc_of(cfg, E, names=None):
    r = ev.fit_detector(E, fast(cfg), SEED, feature_names=names)
    return float(r["AUC"]) if r.get("status") == "ok" else None


def eligible(E, cfg):
    return ev._eligible(E, cfg)


# ---------------------------------------------------------------------------
def counts_block(cfg, E):
    Ev = eligible(E, cfg)
    seg = Ev.groupby(["group", "day"]).size().reset_index(name="episodes")
    out = {
        "segments_retained_by_day": seg.groupby("day").size().to_dict(),
        "episodes_retained_by_day": Ev.groupby("day").size().to_dict(),
        "episodes_per_segment": {r.group: {"day": r.day, "episodes": int(r.episodes)}
                                 for r in seg.itertuples()},
        "segments_total_by_day": E.groupby("day")["group"].nunique().to_dict(),
        "episodes_total_by_day": E.groupby("day").size().to_dict(),
    }
    hz = float(cfg["resample_hz"])
    ride = {}
    for s in cfg["sessions"]:
        if s["circuit"] != "navarra":
            continue
        boots = ic.session_boots(cfg, s["slug"])
        sec = 0.0
        for arr in boots.values():
            sec += float(np.sum(np.nan_to_num(arr["speed_rear_raw_kmh"]) >= 40.0)) / hz
        ride.setdefault(s["day"], 0.0)
        ride[s["day"]] += sec
    out["riding_seconds_above_40kmh_by_day"] = ride
    lap = None
    try:
        lap = json.loads((HERE / "results" / "corner_indexing.json").read_text())[
            "navarra"]["lap_period_s"]
    except Exception:
        pass
    out["lap_period_s"] = lap
    if lap:
        out["estimated_laps_by_day"] = {d: v / lap for d, v in ride.items()}
    # longest episodes and the largest gap between native roll updates inside them
    upd = {s["slug"]: ic.load_lean_updates(cfg, s["slug"]) for s in cfg["sessions"]
           if s["circuit"] == "navarra"}
    gaps = []
    for _, e in E.iterrows():
        u = upd[e["session"]]
        tt = np.sort(u.loc[u["boot_id"] == int(e["boot_id"]), "ts"].to_numpy(float))
        tt = tt[(tt >= e["t0"]) & (tt <= e["t1"])]
        edges = np.r_[e["t0"], tt, e["t1"]]
        gaps.append(float(np.max(np.diff(edges))) if edges.size > 1 else np.nan)
    E = E.assign(max_roll_gap_s=gaps)
    top = E.sort_values("duration_s", ascending=False).head(8)
    out["longest_episodes"] = [
        {"day": r.day, "group": r.group, "duration_s": r.duration_s,
         "max_roll_gap_s": r.max_roll_gap_s,
         "peak_abs_lean_deg": r.peak_abs_lean_deg,
         "apex_min_speed_kmh": r.apex_min_speed_kmh} for r in top.itertuples()]
    out["duration_quantiles_by_day"] = {
        d: {q: float(np.quantile(g["duration_s"], q)) for q in (0.5, 0.9, 0.99, 1.0)}
        for d, g in E.groupby("day")}
    out["max_roll_gap_quantiles_by_day"] = {
        d: {q: float(np.nanquantile(g["max_roll_gap_s"], q)) for q in (0.5, 0.9, 1.0)}
        for d, g in E.groupby("day")}
    return out, E


# ---------------------------------------------------------------------------
def exact_label_perm(cfg, E, observed):
    Ev = eligible(E, cfg)
    groups = sorted(Ev["group"].unique())
    lab = {g: int(Ev.loc[Ev["group"] == g, "label"].iloc[0]) for g in groups}
    n_pos = sum(lab.values())
    aucs, is_obs = [], []
    for pos in itertools.combinations(groups, n_pos):
        pos = set(pos)
        Ep = Ev.assign(label=[1 if g in pos else 0 for g in Ev["group"]])
        a = auc_of(cfg, Ep)
        aucs.append(a)
        is_obs.append(all((lab[g] == 1) == (g in pos) for g in groups))
    a = np.asarray([x for x in aucs if x is not None])
    obs = [x for x, o in zip(aucs, is_obs) if o][0]
    null = np.asarray([x for x, o in zip(aucs, is_obs) if not o and x is not None])
    return {
        "n_segments": len(groups), "n_positive_segments": n_pos,
        "n_relabellings": len(aucs), "observed_auc": obs,
        "rank_of_observed": int(1 + np.sum(a > obs)),
        "exceedance_fraction": float(np.mean(a >= obs)),
        "null_auc_mean": float(null.mean()), "null_auc_sd": float(null.std()),
        "null_auc_quantiles": {q: float(np.quantile(null, q))
                               for q in (0.05, 0.25, 0.5, 0.75, 0.95)},
        "null_auc_max": float(null.max()), "null_auc_min": float(null.min()),
        "fraction_null_below_0_5": float(np.mean(null < 0.5)),
        "all_aucs": aucs,
    }


# ---------------------------------------------------------------------------
def paired_folds(cfg, E):
    """Every held-out fold holds one segment of each day; the model is trained
    with the frozen nested procedure on the remaining segments."""
    Ev = eligible(E, cfg)
    ga = sorted(Ev.loc[Ev["label"] == 1, "group"].unique())
    gb = sorted(Ev.loc[Ev["label"] == 0, "group"].unique())
    det = cfg["detector"]
    names = ft.FEATURE_NAMES
    res = []
    from sklearn.model_selection import LeaveOneGroupOut
    for a_, b_ in itertools.product(ga, gb):
        test = Ev["group"].isin([a_, b_]).to_numpy()
        tr = np.flatnonzero(~test)
        te = np.flatnonzero(test)
        y = Ev["label"].to_numpy(int)
        g = Ev["group"].astype(str).to_numpy()
        X_tr, _ = ev._feature_matrix(Ev, names, cfg, set(g[tr]))
        dummy = np.zeros((tr.size, 1))
        bestC, bestA = det["C_grid"][0], -1
        for C in det["C_grid"]:
            inner = np.full(tr.size, np.nan)
            for itr, ite in LeaveOneGroupOut().split(dummy, y[tr], g[tr]):
                if np.unique(y[tr][itr]).size < 2:
                    continue
                Xi, _ = ev._feature_matrix(Ev, names, cfg, set(g[tr][itr]))
                m = ev.make_pipeline(C).fit(Xi[tr[itr]], y[tr][itr])
                inner[ite] = m.predict_proba(Xi[tr[ite]])[:, 1]
            ok = np.isfinite(inner)
            if ok.sum() >= 4 and np.unique(y[tr][ok]).size == 2:
                s = roc_auc_score(y[tr][ok], inner[ok])
                if s > bestA:
                    bestA, bestC = s, C
        m = ev.make_pipeline(bestC).fit(X_tr[tr], y[tr])
        p = m.predict_proba(X_tr[te])[:, 1]
        res.append({"day_a_segment": a_, "day_b_segment": b_,
                    "n_a": int((y[te] == 1).sum()), "n_b": int((y[te] == 0).sum()),
                    "auc": float(roc_auc_score(y[te], p))})
    au = np.asarray([r["auc"] for r in res])
    return {"pairs": res, "n_pairs": len(res), "auc_mean": float(au.mean()),
            "auc_median": float(np.median(au)), "auc_min": float(au.min()),
            "auc_max": float(au.max()),
            "fraction_pairs_auc_1": float(np.mean(au >= 0.999999))}


# ---------------------------------------------------------------------------
MECHANISM = {
    "peak_abs_lean_deg": "never missing",
    "lean_rate_entry_dps": "channel not received (fewer than two roll updates in the window)",
    "lean_rate_exit_dps": "channel not received (fewer than two roll updates in the window)",
    "apex_min_speed_kmh": "never missing",
    "tbi_censored": "event not occurring (no braking above the gate in the episode)",
    "lean_at_tps10_exit_deg": "event not occurring (no upward throttle crossing)",
    "speed_ratio_dev": "invalid measurement (no valid speed pair)",
    "vert_acc_mean": "channel not received (no vertical-acceleration value in the segment)",
    "vert_acc_p95": "channel not received (no vertical-acceleration value in the segment)",
    "duration_s": "never missing",
}
GROUP = {"channel not received": ["lean_rate_entry_dps", "lean_rate_exit_dps",
                                  "vert_acc_mean", "vert_acc_p95"],
         "event not occurring": ["tbi_censored", "lean_at_tps10_exit_deg"],
         "invalid measurement": ["speed_ratio_dev"]}


def missingness_block(cfg, E):
    Ev = eligible(E, cfg)
    names = ft.FEATURE_NAMES
    Em = Ev.copy()
    # TBI missingness is fold-dependent only through p_ref, which cannot create
    # or remove a missing value (it is a positive scale); the corpus-level value
    # is therefore exact for prevalence.
    for n in names:
        Em["miss_" + n] = (~np.isfinite(Ev[n].to_numpy(float))).astype(float)
    prev = {}
    for n in names:
        mn = "miss_" + n
        by_day = Em.groupby("day")[mn].mean().to_dict()
        by_seg = Em.groupby("group")[mn].mean()
        within_var = bool((Em.groupby("group")[mn].nunique() > 1).any())
        prev[n] = {"mechanism": MECHANISM[n], "by_day": by_day,
                   "by_segment": by_seg.to_dict(),
                   "varies": bool(Em[mn].std() > 0),
                   "varies_within_a_segment": within_var}
    auc_groups = {}
    for gname, feats in GROUP.items():
        cols = ["miss_" + f for f in feats]
        if Em[cols].to_numpy().std(axis=0).max() <= 0:
            auc_groups[gname] = None
            continue
        auc_groups[gname] = auc_of(cfg, Em, cols)
    allc = ["miss_" + n for n in names]
    return {"indicators": prev, "auc_by_mechanism": auc_groups,
            "auc_all": auc_of(cfg, Em, allc)}


# ---------------------------------------------------------------------------
def main() -> int:
    t0 = time.time()
    cfg = ic.load_config()
    out = {"seed": SEED, "note": "added in revision R1; frozen detector unchanged"}
    log = lambda m: print(f"[{time.time()-t0:7.1f}s] {m}", flush=True)

    log("nominal corpus")
    E, idx = ev.build_corpus(cfg, "navarra", seed=SEED, control="nominal")
    nom = ev.fit_detector(E, fast(cfg), SEED)
    out["nominal_auc"] = float(nom["AUC"])

    log("counts")
    out["counts"], E = counts_block(cfg, E)

    log("missingness")
    out["missingness"] = missingness_block(cfg, E)

    log("staleness")
    st = {}
    for gap in (2.0, 5.0, 10.0):
        keep = E["max_roll_gap_s"].fillna(0) <= gap
        Ek = E.loc[keep].reset_index(drop=True)
        Ee = eligible(Ek, cfg)
        st[f"{gap:g}"] = {
            "removed_by_day": E.loc[~keep].groupby("day").size().to_dict(),
            "retained_episodes_by_day": Ee.groupby("day").size().to_dict(),
            "retained_segments_by_day": Ee.groupby("day")["group"].nunique().to_dict(),
            "auc": auc_of(cfg, Ek),
            "auc_duration_only": auc_of(cfg, Ek, ["duration_s"]),
        }
    out["staleness"] = st
    out["episodes_per_lap_by_day"] = (
        {d: n / out["counts"]["estimated_laps_by_day"][d]
         for d, n in E.groupby("day").size().items()}
        if out["counts"].get("estimated_laps_by_day") else None)

    log("restricted feature set")
    r_set = ["apex_min_speed_kmh", "tbi_censored", "lean_at_tps10_exit_deg",
             "speed_ratio_dev"]
    out["restricted"] = {
        "features": r_set, "auc": auc_of(cfg, E, r_set),
        "auc_with_duration": auc_of(cfg, E, r_set + ["duration_s"]),
        "auc_no_x8_x9": auc_of(cfg, E, [n for n in ft.FEATURE_NAMES
                                        if n not in ("vert_acc_mean", "vert_acc_p95")]),
    }

    log("brake")
    rows = {}
    for s in cfg["sessions"]:
        if s["circuit"] != "navarra":
            continue
        u = pd.read_csv(ic.datasets_root(cfg) / s["slug"] / "updates.csv.gz")
        u = u[u["channel"] == "brake_front"]
        if "origin" in u.columns:
            u = u[u["origin"] == "delta"]
        v = u["value"].to_numpy(float)
        rows.setdefault(s["day"], []).append(v)
    brake = {}
    for d, vs in rows.items():
        v = np.concatenate(vs)
        b = v[v > 1.0]
        brake[d] = {"braking_updates": int(b.size),
                    "q50": float(np.quantile(b, .5)), "q90": float(np.quantile(b, .9)),
                    "q99": float(np.quantile(b, .99)), "max": float(b.max()),
                    "frac_above_55_76": float(np.mean(b > 55.76)),
                    "frac_at_saturation": float(np.mean(b >= 106.0))}
    Eu, _ = ev.build_corpus(cfg, "navarra", seed=SEED, censor_bar=106.27)
    brake["detector_auc_uncensored"] = auc_of(cfg, Eu)
    brake["tbi_auc_uncensored"] = auc_of(cfg, Eu, ["tbi_censored"])
    brake["tbi_auc_censored"] = auc_of(cfg, E, ["tbi_censored"])
    out["brake"] = brake

    log("wheel-speed delay")
    hz = float(cfg["resample_hz"])
    med_w = int(round(cfg["features"]["speed_ratio_median_window_s"] * hz))
    boots = {s["slug"]: ic.session_boots(cfg, s["slug"]) for s in cfg["sessions"]
             if s["circuit"] == "navarra"}
    wd = {}
    for k in (-5, -2, -1, 0, 1, 2, 5):
        x7 = []
        for _, e in E.iterrows():
            arr = boots[e["session"]][int(e["boot_id"])]
            i0, i1 = int(e["i0_global"]), int(e["i1_global"])
            vf_full = arr["speed_front_raw_kmh"]
            j0, j1 = i0 + k, i1 + k
            if j0 < 0 or j1 >= vf_full.size:
                x7.append(np.nan)
                continue
            vf = vf_full[j0:j1 + 1]
            vr = arr["speed_rear_raw_kmh"][i0:i1 + 1]
            ratio = np.divide(vf, vr, out=np.full_like(vf, np.nan),
                              where=np.abs(vr) > 1.0)
            rs = ft._rolling_median(ratio, med_w)
            x7.append(float(np.nanmedian(rs) - 1.0) if np.isfinite(rs).any() else np.nan)
        Ek = E.assign(speed_ratio_dev=x7)
        wd[f"{k/hz:+.1f}"] = {
            "median_by_day": Ek.groupby("day")["speed_ratio_dev"].median().to_dict(),
            "single_feature_auc": auc_of(cfg, Ek, ["speed_ratio_dev"]),
            "full_detector_auc": auc_of(cfg, Ek),
        }
    out["wheel_delay"] = wd

    log("indexing sweep")
    ix = {}
    for tol in (0.03, 0.06, 0.09, 0.12):
        c2 = json.loads(json.dumps(cfg))
        c2["corner_indexing"]["phase_tolerance_fraction"] = tol
        r = ic.index_circuit(c2, "navarra", verbose=False)
        ep = r["episodes"]
        ix[str(tol)] = {
            "recovery": r["gate"]["recovery_rate"],
            "monotonicity": r["gate"]["lap_sequence_monotonicity"],
            "recovery_by_day": ep.groupby("day")["indexed"].mean().to_dict(),
            "latitude_ratio": r["gate"]["latitude_concentration_ratio"],
        }
    g = idx["gate"]
    ref_sess = g["template_reference"]["session"]
    ep = idx["episodes"]
    # per-lap decomposition of the nominal assignment
    om, rep, viol, nl = 0, 0, 0, 0
    nc = int(g["n_corners_template"])
    for (_, _, lid), d in ep[ep["indexed"]].groupby(["session", "boot_id", "lap_id"]):
        if lid < 0:
            continue
        ks = d.sort_values("t0")["corner_k"].to_list()
        if len(ks) < 3:
            continue
        nl += 1
        om += nc - len(set(ks))
        rep += len(ks) - len(set(ks))
        viol += int(np.sum(np.diff(ks) <= 0))
    out["indexing"] = {
        "sweep": ix, "template_session": ref_sess,
        "template_day": next(s["day"] for s in cfg["sessions"] if s["slug"] == ref_sess),
        "laps_checked": nl, "template_corners": nc,
        "omitted_identities_per_lap": om / nl if nl else None,
        "repeated_identities_per_lap": rep / nl if nl else None,
        "order_violations_per_lap": viol / nl if nl else None,
        "phase_error_median": float(ep.loc[ep["indexed"], "phase_err"].median()),
    }

    log("matched-update missingness change")
    cad = ft.cadence_realisation(cfg, "navarra", SEED)
    Er, _ = ev.build_corpus(cfg, "navarra", seed=SEED, control="roll_rate_matched",
                            cadence=cad)
    ch = {}
    E0 = E.set_index(["group", "t0"])
    E1 = Er.set_index(["group", "t0"])
    common = E0.index.intersection(E1.index)
    for n in ft.FEATURE_NAMES:
        m0 = ~np.isfinite(E0.loc[common, n].to_numpy(float))
        m1 = ~np.isfinite(E1.loc[common, n].to_numpy(float))
        ch[n] = {"nominal_missing": int(m0.sum()), "matched_missing": int(m1.sum()),
                 "changed": int(np.sum(m0 != m1))}
    out["matched_update_missingness"] = {"episodes_compared": int(len(common)),
                                         "per_feature": ch}

    log("permutation enumeration")
    out["exact_label_perm"] = exact_label_perm(cfg, E, out["nominal_auc"])
    log("paired folds")
    out["paired_folds"] = paired_folds(cfg, E)

    p = HERE / "results" / "revision_r1_audits.json"
    p.write_text(json.dumps(jsafe(out), indent=1))
    log(f"written {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
