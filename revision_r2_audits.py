#!/usr/bin/env python3
"""Analyses added for the second revision; frozen classifier unchanged.

as_logged    classifier on the features whose source channels share the logged
             cadence on both days (x4, x7); brake fractions with one denominator
clock        ECU runtime seconds elapsed per logger second, per segment
corrected    nominal analysis repeated after rescaling the timestamps of the
             segments whose logger clock is stretched

Clock: `ts` on day (a) is a 550 MHz core counter scaled as if it ran at 64 MHz,
so one logger second lasts 64/550 s. The ECU broadcasts its own runtime
(ecu_runtime_sec), which is the reference used to detect it.

Writes results/revision_r2_audits.json, read by make_numbers.py.
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import warnings

import numpy as np
import pandas as pd

import evaluate as ev
import features as ft
import index_corners as ic
import revision_r1_audits as r1

warnings.filterwarnings("ignore", category=FutureWarning)
HERE = pathlib.Path(__file__).resolve().parent
SEED = 42
CLOCK_SCALE = 64 / 550
X4X7 = ["apex_min_speed_kmh", "speed_ratio_dev"]
ROLL_VERT = ["peak_abs_lean_deg", "lean_rate_entry_dps", "lean_rate_exit_dps",
             "vert_acc_mean", "vert_acc_p95"]
CHANNELS = ["bike_lean_angle", "bike_vert_acc", "adu_gps_lat_2d", "speed_rear_raw_kmh",
            "speed_front_raw_kmh", "tps", "brake_front"]


def runtime_ratio(u: pd.DataFrame) -> dict[int, float]:
    r = u[u["channel"] == "ecu_runtime_sec"].sort_values(["boot_id", "ts"], kind="stable")
    out = {}
    for b, g in r.groupby("boot_id"):
        dt, dv = g["ts"].diff(), g["value"].astype(float).diff()
        # Drops the counter reset at an ECU restart and long silent gaps.
        ok = (dt > 0) & (dt < 60) & (dv > 0) & (dv < 60)
        if ok.sum() >= 5:
            out[int(b)] = float(dv[ok].sum() / dt[ok].sum())
    return out


def build_corrected(cfg: dict, dst: pathlib.Path) -> dict:
    src, rep = ic.datasets_root(cfg), {}
    for s in cfg["sessions"]:
        slug = s["slug"]
        (dst / slug).mkdir(parents=True, exist_ok=True)
        u = pd.read_csv(src / slug / "updates.csv.gz", low_memory=False)
        smp = pd.read_csv(src / slug / "samples.csv.gz", low_memory=False)
        ratio = runtime_ratio(u)
        session_scale = CLOCK_SCALE if np.median(list(ratio.values())) < 0.5 else 1.0
        span = smp.groupby("boot_id")["ts"].agg(lambda x: float(x.max() - x.min()))
        rep[slug] = {"day": s["day"], "scale": session_scale, "ratio_by_segment": ratio,
                     "circuit": s["circuit"],
                     "segments_60s_corrected": int((span * session_scale >= 60).sum()),
                     "logged_s": float(span.sum()),
                     "corrected_s": float(span.sum() * session_scale)}
        u["ts"] *= session_scale
        smp["ts"] *= session_scale
        z = {"method": "gzip", "compresslevel": 1}
        u.to_csv(dst / slug / "updates.csv.gz", index=False, compression=z)
        smp.to_csv(dst / slug / "samples.csv.gz", index=False, compression=z)
    return rep


def cadence(cfg: dict) -> dict:
    vals: dict = {}
    for s in cfg["sessions"]:
        if s["circuit"] != "navarra":
            continue
        u = pd.read_csv(ic.datasets_root(cfg) / s["slug"] / "updates.csv.gz", low_memory=False)
        u = u[u["origin"] == "delta"].sort_values(["boot_id", "ts"])
        for c in CHANNELS:
            d = u[u["channel"] == c].groupby("boot_id")["ts"].diff()
            vals.setdefault(c, {}).setdefault(s["day"], []).append(d[d > 0])
    return {c: {d: float(pd.concat(v).median()) for d, v in x.items()} for c, x in vals.items()}


def brake(cfg: dict) -> dict:
    out, pool = {}, []

    def stats(b):
        return {"braking_updates": int(b.size), "above_censor": int((b > 55.76).sum()),
                "at_saturation": int((b >= 105.27).sum()),
                "frac_above_censor": float(np.mean(b > 55.76)),
                "frac_at_saturation": float(np.mean(b >= 105.27))}
    for s in cfg["sessions"]:
        if s["circuit"] != "navarra":
            continue
        u = pd.read_csv(ic.datasets_root(cfg) / s["slug"] / "updates.csv.gz", low_memory=False)
        v = u.loc[(u["channel"] == "brake_front") & (u["origin"] == "delta"), "value"].to_numpy(float)
        b = v[v > 1.0]
        out[s["slug"]] = stats(b)
        if s["day"] == "b":
            pool.append(b)
    out["day_b_pooled"] = stats(np.concatenate(pool))
    return out


def classifier_block(cfg: dict) -> dict:
    # The first call returns float64 arrays, later calls the float32 cache; the
    # published numbers come from the cache, so it is filled before any fit.
    for s in cfg["sessions"]:
        if s["circuit"] == "navarra":
            ic.session_boots(cfg, s["slug"])
    E, idx = ev.build_corpus(cfg, "navarra", seed=SEED, control="nominal")
    nom = ev.fit_detector(E, cfg, SEED)
    counts, E = r1.counts_block(cfg, E)
    miss = r1.missingness_block(cfg, E)
    perm = r1.exact_label_perm(cfg, E, float(nom["AUC"]))
    paired = r1.paired_folds(cfg, E)
    perm.pop("all_aucs")
    paired.pop("pairs")
    lap = idx["gate"]["lap_period_s"]
    names = ft.FEATURE_NAMES
    laps = {d: v / lap for d, v in counts["riding_seconds_above_40kmh_by_day"].items()}
    return {
        "detector": {k: v for k, v in nom.items()
                     if np.isscalar(v) or (isinstance(v, (list, tuple)) and len(v) == 2)},
        "counts": counts, "lap_period_s": lap, "laps_by_day": laps,
        "episodes_per_lap": {d: n / laps[d] for d, n in counts["episodes_total_by_day"].items()},
        "presence_only": miss["auc_all"], "presence_by_mechanism": miss["auc_by_mechanism"],
        "presence_prevalence": {k: v["by_day"] for k, v in miss["indicators"].items() if v["varies"]},
        "single": {n: r1.auc_of(cfg, E, [n]) for n in names},
        "no_duration": r1.auc_of(cfg, E, [n for n in names if n != "duration_s"]),
        "x4_x7": r1.auc_of(cfg, E, X4X7),
        "x4_x7_duration": r1.auc_of(cfg, E, X4X7 + ["duration_s"]),
        "roll_vertical": r1.auc_of(cfg, E, ROLL_VERT),
        "roll_only": r1.auc_of(cfg, E, ROLL_VERT[:3]),
        "no_vertical": r1.auc_of(cfg, E, [n for n in names if not n.startswith("vert_acc")]),
        "exact_label_perm": perm, "paired_folds": paired,
        "indexing": {k: idx["gate"].get(k) for k in
                     ("recovery_rate", "lap_sequence_monotonicity", "gate_passed")},
        "cadence_s": cadence(cfg),
    }


def main() -> int:
    cfg = ic.load_config()
    out = {"seed": SEED, "clock_scale": CLOCK_SCALE}
    out["as_logged"] = classifier_block(cfg)
    out["brake"] = brake(cfg)
    env = cfg["paths"]["datasets_root_env_override"]
    dst = HERE / cfg["paths"]["cache"] / "clock_corrected"
    out["clock"] = build_corrected(cfg, dst)
    os.environ[env] = str(dst)
    cfg["paths"]["cache"] += "/clock_corrected/boots"
    ft._REFERENCE_PRESSURE_CACHE.clear()
    out["corrected"] = classifier_block(cfg)
    gb = ic.index_circuit(cfg, "talavera", verbose=False)
    # Without an estimable lap period index_circuit returns only its status.
    gb = gb.get("gate", gb)
    out["circuit_b_corrected"] = {k: gb.get(k) for k in
                                  ("status", "reason", "lap_period_s", "recovery_rate", "gate_passed")}
    p = HERE / "results" / "revision_r2_audits.json"
    p.write_text(json.dumps(r1.jsafe(out), indent=1))
    print(f"written {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
