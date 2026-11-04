#!/usr/bin/env python3
"""features.py -- per-episode sub-limit indices.

One row per corner episode. Every quantity is computed inside the episode, on
the uniform grid of its own boot segment, from channels that survive the
between-day audit. Nothing here needs a measured physical parameter of the
motorcycle: the Trail-Braking Index is dimensionless and normalised, and no
mass, wheelbase, centre-of-gravity height or rake value enters any equation.

The Trail-Braking Index is defined in full in the manuscript (Features section)
and implemented here to match that definition exactly. One property of the
corpus forces a step that is declared everywhere the index appears: the
front-brake pressure is right-censored before it enters the integral,
because the transducer saturates at 106.27 bar on the September day and never
exceeds 55.76 bar on the August day. Comparing the two days on uncensored
pressure would compare two different instruments.

Features
    peak_abs_lean_deg        peak |roll| in the episode
    lean_rate_entry_dps      roll rate over the first second, from the update
                             stream (delta origin only), not from the grid
    lean_rate_exit_dps       roll rate over the last second, same source
    apex_min_speed_kmh       minimum rear-wheel speed in the episode
    tbi_censored             Trail-Braking Index on censored pressure
    lean_at_tps10_exit_deg   |roll| where throttle first crosses 10 % on exit
    speed_ratio_dev          median of a one-second rolling median of
                             speed_front/speed_rear, minus one; the rolling
                             median is what makes it robust to the systematic
                             and unmodellable offset between the two speed
                             channels of this acquisition chain
    vert_acc_mean, vert_acc_p95   vertical acceleration statistics
    duration_s               episode duration
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import index_corners as ic

_trapz = getattr(np, "trapezoid", None) or np.trapz

FEATURE_NAMES = [
    "peak_abs_lean_deg", "lean_rate_entry_dps", "lean_rate_exit_dps",
    "apex_min_speed_kmh", "tbi_censored", "lean_at_tps10_exit_deg",
    "speed_ratio_dev", "vert_acc_mean", "vert_acc_p95", "duration_s",
]


# ---------------------------------------------------------------------------
# Trail-Braking Index (see the manuscript's Features section for the definition)
# ---------------------------------------------------------------------------
def trail_braking_index(t: np.ndarray, p_front: np.ndarray, lean_deg: np.ndarray,
                        p_ref: float, kappa_p: float = 0.05,
                        gamma: float = 1.0) -> float:
    """TBI in [0, 1]; NaN when the episode carries no braking effort.

    Identity form of the weight (gamma = 1). Invariance to corner severity or
    to pressure scale is not claimed and is not tested here.
    """
    t = np.asarray(t, float)
    p = np.asarray(p_front, float)
    lean_abs = np.abs(np.asarray(lean_deg, float))
    if t.size < 2 or p_ref <= 0:
        return float("nan")
    lean_max = float(np.nanmax(lean_abs)) if lean_abs.size else 0.0
    if not np.isfinite(lean_max) or lean_max <= 1e-9:
        return float("nan")
    lean_rel = lean_abs / lean_max
    p_norm = p / p_ref
    braking = p_norm > kappa_p
    if braking.sum() < 2:
        return float("nan")
    w = np.where(braking, np.clip(p_norm, 0.0, None) ** gamma, 0.0)
    den = float(_trapz(w, t))
    if den <= 1e-12:
        return float("nan")
    return float(np.clip(_trapz(w * lean_rel, t) / den, 0.0, 1.0))


# ---------------------------------------------------------------------------
def _slope(t: np.ndarray, y: np.ndarray) -> float:
    if t.size < 3 or np.ptp(t) <= 1e-6:
        return float("nan")
    return float(np.polyfit(t, y, 1)[0])


def _rolling_median(x: np.ndarray, w: int) -> np.ndarray:
    if w < 3 or x.size < w:
        return x
    return pd.Series(x).rolling(w, center=True, min_periods=max(2, w // 2)
                                ).median().to_numpy()


_REFERENCE_PRESSURE_CACHE: dict[tuple, float] = {}


def reference_pressure(
        cfg: dict, circuit: str, censor_bar: float,
        groups: set[str] | frozenset[str] | None = None) -> float:
    """Return Q95 pressure from allowed boot segments.

    ``groups`` is mandatory for detector fitting: each outer or inner model gets
    a reference calculated from its training boot segments only.  ``None`` is
    retained for descriptive contrasts that do not train a model.  Values above
    ``censor_bar`` are right-censored before the quantile is calculated.
    """
    allowed = None if groups is None else frozenset(map(str, groups))
    key = (str(ic.datasets_root(cfg)), circuit, float(censor_bar),
           None if allowed is None else tuple(sorted(allowed)))
    if key in _REFERENCE_PRESSURE_CACHE:
        return _REFERENCE_PRESSURE_CACHE[key]
    vals = []
    for s in cfg["sessions"]:
        if s["circuit"] != circuit:
            continue
        for bid, arr in ic.session_boots(cfg, s["slug"]).items():
            group = f"{s['slug']}#{int(bid)}"
            if allowed is not None and group not in allowed:
                continue
            p = np.clip(arr["brake_front"], 0.0, censor_bar)
            p = p[np.isfinite(p) & (p > 1.0)]
            if p.size:
                vals.append(p)
    ans = (float(np.percentile(np.concatenate(vals), 95)) if vals
           else float("nan"))
    _REFERENCE_PRESSURE_CACHE[key] = ans
    return ans


def episode_features(
        cfg: dict, circuit: str, episodes: pd.DataFrame,
        censor_bar: float | None = None,
        lean_override: dict[tuple[str, int], np.ndarray] | None = None,
        lean_update_override: dict[tuple[str, int], pd.DataFrame] | None = None,
        vacc_override: dict[tuple[str, int], np.ndarray] | None = None
        ) -> pd.DataFrame:
    """Attach feature ingredients to episodes produced by ``index_corners``.

    ``lean_override`` replaces a reconstructed roll grid.  The independent
    ``lean_update_override`` replaces native roll updates only for roll-rate
    calculation.  Pressure-dependent output stores the uncensored numerator and
    denominator ingredients needed to re-normalise TBI inside each training fold;
    its provisional corpus-level value is never used by the detector.

    ``vacc_override`` replaces the reconstructed vertical-acceleration grid in
    exactly the way ``lean_override`` replaces the roll grid.  It exists for the
    declared post-hoc vertical-acceleration cadence arm and is never used by the
    frozen pipeline: when it is ``None`` — which is the case on every path the
    frozen analysis takes — this function is byte-for-byte the function it was
    before the argument existed.  It acts only on ``vert_acc_mean`` and
    ``vert_acc_p95``; episode boundaries, corner identity and every other
    feature are untouched, so the arm isolates the vertical channel alone.
    """
    if not len(episodes):
        return episodes
    cfg_f = cfg["features"]
    hz = float(cfg["resample_hz"])
    censor = float(cfg["censoring"]["brake_front_bar"] if censor_bar is None
                   else censor_bar)
    p_ref = reference_pressure(cfg, circuit, censor)
    win = int(round(cfg_f["lean_rate_window_s"] * hz))
    med_w = int(round(cfg_f["speed_ratio_median_window_s"] * hz))
    tps_th = float(cfg_f["tps_exit_threshold_pct"])
    gate = cfg["validity_gate"]

    boots: dict[str, dict[int, dict[str, np.ndarray]]] = {}
    lean_upd: dict[str, pd.DataFrame] = {}
    for s in cfg["sessions"]:
        if s["circuit"] != circuit:
            continue
        boots[s["slug"]] = ic.session_boots(cfg, s["slug"])
        lean_upd[s["slug"]] = ic.load_lean_updates(cfg, s["slug"])

    rows = []
    for _, e in episodes.iterrows():
        arr = boots[e["session"]][int(e["boot_id"])]
        i0, i1 = int(e["i0_global"]), int(e["i1_global"])
        sl = slice(i0, i1 + 1)
        t = arr["ts"][sl]
        key = (e["session"], int(e["boot_id"]))
        lean_full = (lean_override[key] if lean_override and key in lean_override
                     else arr["bike_lean_angle"])
        lean = lean_full[sl]
        v_r = arr["speed_rear_raw_kmh"][sl]
        v_f = arr["speed_front_raw_kmh"][sl]
        p = np.clip(arr["brake_front"][sl], 0.0, censor)
        tps = arr["tps"][sl]
        vacc_full = (vacc_override[key]
                     if vacc_override is not None and key in vacc_override
                     else arr["bike_vert_acc"])
        vacc = vacc_full[sl]
        rpm = arr["rpm"][sl]

        valid = (np.mean(np.nan_to_num(rpm, nan=0.0) >= gate["rpm_min"])
                 >= gate["rpm_min_fraction_of_episode"])

        # Roll rate from update instants, never finite differences on the grid.
        # A cadence-control stream is already boot-specific; otherwise select the
        # episode's boot from the native stream.
        if lean_update_override is not None and key in lean_update_override:
            lu_b = lean_update_override[key]
        else:
            lu = lean_upd[e["session"]]
            lu_b = lu[lu["boot_id"] == int(e["boot_id"])]
        tt = lu_b["ts"].to_numpy(float)
        vv = lu_b["value"].to_numpy(float)
        t0, t1 = float(t[0]), float(t[-1])
        wsec = float(cfg_f["lean_rate_window_s"])
        m_in = (tt >= t0 - wsec) & (tt <= t0 + wsec)
        m_out = (tt >= t1 - wsec) & (tt <= t1 + wsec)
        r_in = _slope(tt[m_in], np.abs(vv[m_in]))
        r_out = _slope(tt[m_out], np.abs(vv[m_out]))

        ratio = np.divide(v_f, v_r, out=np.full_like(v_f, np.nan),
                          where=np.abs(v_r) > 1.0)
        ratio_s = _rolling_median(ratio, med_w)
        s_dev = (float(np.nanmedian(ratio_s) - 1.0)
                 if np.isfinite(ratio_s).any() else float("nan"))

        # First genuine upward threshold crossing on exit. Starting above the
        # threshold is not a crossing and remains missing.
        after = np.flatnonzero((tps[:-1] < tps_th) & (tps[1:] >= tps_th)) + 1
        lean_tps10 = float(np.abs(lean[after[0]])) if after.size else float("nan")

        rows.append({
            "peak_abs_lean_deg": float(np.nanmax(np.abs(lean))),
            "lean_rate_entry_dps": r_in,
            "lean_rate_exit_dps": r_out,
            "apex_min_speed_kmh": float(np.nanmin(v_r)),
            "tbi_censored": trail_braking_index(
                t, p, lean, p_ref, kappa_p=float(cfg_f["tbi"]["kappa_p"]),
                gamma=float(cfg_f["tbi"]["gamma"])),
            "_tbi_t": np.asarray(t, float).copy(),
            "_tbi_pressure": np.asarray(p, float).copy(),
            "_tbi_lean": np.asarray(lean, float).copy(),
            "lean_at_tps10_exit_deg": lean_tps10,
            "speed_ratio_dev": s_dev,
            "vert_acc_mean": float(np.nanmean(vacc)),
            "vert_acc_p95": float(np.nanpercentile(vacc, 95)),
            "duration_s": float(t1 - t0),
            "valid": bool(valid),
            "p_ref_bar": p_ref,
        })
    F = pd.DataFrame(rows, index=episodes.index)
    return pd.concat([episodes, F], axis=1)


def cadence_interval_pool(cfg: dict, source_slug: str | None = None) -> np.ndarray:
    """Accepted source intervals, differenced strictly within each boot segment."""
    cc = cfg["cadence_control"]
    source = source_slug or cc["source_session"]
    src = ic.load_lean_updates(cfg, source).sort_values(["boot_id", "ts"])
    dt = src.groupby("boot_id", sort=True)["ts"].diff().to_numpy(float)
    rule = cc["interval_pool"]
    lo = float(rule["minimum_interval_s_exclusive"])
    hi = float(rule["maximum_interval_s_exclusive"])
    dt = dt[np.isfinite(dt) & (dt > lo) & (dt < hi)]
    if not dt.size:
        raise ValueError(f"no accepted cadence intervals in source session {source}")
    return dt


def cadence_realisation(cfg: dict, circuit: str, seed: int) -> dict:
    """One shared per-seed cadence draw for every control estimand.

    Returns both a causal sample-and-hold roll grid and its synthetic update
    stream.  All controls for one seed consume this same object, so estimand
    differences cannot arise from different random schedules.
    """
    cc = cfg["cadence_control"]
    source = cc["source_session"]
    targets = [s for s in cc["target_sessions"]
               if any(x["slug"] == s and x["circuit"] == circuit
                      for x in cfg["sessions"])]
    dt = cadence_interval_pool(cfg, source)
    rng = np.random.default_rng(int(seed))
    grids: dict[tuple[str, int], np.ndarray] = {}
    updates: dict[tuple[str, int], pd.DataFrame] = {}
    diagnostics: dict[str, dict] = {}
    for slug in targets:
        for bid, arr in sorted(ic.session_boots(cfg, slug).items()):
            t = np.asarray(arr["ts"], float)
            native = np.asarray(arr["bike_lean_angle"], float)
            if not t.size:
                continue
            inst = [float(t[0])]
            while True:
                nxt = inst[-1] + float(rng.choice(dt))
                if nxt > float(t[-1]):
                    break
                inst.append(nxt)
            ti = np.asarray(inst, float)
            vi = np.interp(ti, t, native)
            held = vi[np.clip(np.searchsorted(ti, t, side="right") - 1,
                              0, vi.size - 1)]
            key = (slug, int(bid))
            grids[key] = held
            updates[key] = pd.DataFrame({
                "boot_id": np.full(ti.size, int(bid), dtype=np.int64),
                "ts": ti,
                "value": vi,
            })
            syn_dt = np.diff(ti)
            diagnostics[f"{slug}#{int(bid)}"] = {
                "n_updates": int(ti.size),
                "median_interval_s": (float(np.median(syn_dt))
                                      if syn_dt.size else None),
                "first_update_s": float(ti[0]),
                "last_update_s": float(ti[-1]),
            }
    return {
        "seed": int(seed),
        "source_session": source,
        "source_interval_count": int(dt.size),
        "source_interval_median_s": float(np.median(dt)),
        "grid": grids,
        "updates": updates,
        "diagnostics": diagnostics,
    }


def vertical_interval_pool(cfg: dict, source_slug: str | None = None
                           ) -> np.ndarray:
    """Accepted vertical-acceleration intervals of the source session.

    The same acceptance rule the roll pool uses, applied to ``bike_vert_acc``:
    differences taken strictly inside one boot segment, ``origin == delta`` only
    where the column exists, and the configured open interval bounds. Counting
    ``baseline`` or ``resync`` rows would inflate the apparent cadence with
    keyframe re-assertions the ECU never broadcast as changes.
    """
    cc = cfg["cadence_control"]
    source = source_slug or cc["source_session"]
    path = ic.datasets_root(cfg) / source / "updates.csv.gz"
    u = pd.read_csv(path)
    u = u[u["channel"] == "bike_vert_acc"]
    if "origin" in u.columns:
        u = u[u["origin"] == "delta"]
    u = u[["boot_id", "ts"]].astype({"boot_id": "int64", "ts": "float64"})
    u = u.sort_values(["boot_id", "ts"])
    dt = u.groupby("boot_id", sort=True)["ts"].diff().to_numpy(float)
    rule = cc["interval_pool"]
    lo = float(rule["minimum_interval_s_exclusive"])
    hi = float(rule["maximum_interval_s_exclusive"])
    dt = dt[np.isfinite(dt) & (dt > lo) & (dt < hi)]
    if not dt.size:
        raise ValueError(
            f"no accepted vertical-acceleration intervals in source {source}")
    return dt


def vertical_cadence_realisation(cfg: dict, circuit: str, seed: int) -> dict:
    """Per-seed cadence draw for the VERTICAL-ACCELERATION channel.

    Structurally identical to ``cadence_realisation``, applied to
    ``bike_vert_acc`` instead of ``bike_lean_angle``. It exists for the declared
    post-hoc vertical arm of Section 5.2 and is not part of the frozen plan.

    The estimand is well defined for the same reason the roll one is: the
    channel is broadcast on both days with a real cadence difference — a median
    delta-update interval of about 0.9 s on day (a) against about 0.1 s on day
    (b) — and the deposited update stream carries ``origin``, so a genuine
    broadcast can be separated from a keyframe re-assertion and the interval
    pool counts ``delta`` rows only. The schedule, the interpolation and the
    causal sample-and-hold reconstruction are the same rules the roll arm uses,
    so the two arms are comparable by construction.

    Only the grid is degraded. No feature of this corpus is computed from a
    vertical-acceleration UPDATE stream — ``vert_acc_mean`` and ``vert_acc_p95``
    are grid statistics — so there is no vertical analogue of the
    ``roll_rate_matched`` arm, and none is invented.
    """
    cc = cfg["cadence_control"]
    source = cc["source_session"]
    targets = [s for s in cc["target_sessions"]
               if any(x["slug"] == s and x["circuit"] == circuit
                      for x in cfg["sessions"])]
    dt = vertical_interval_pool(cfg, source)
    rng = np.random.default_rng(int(seed))
    grids: dict[tuple[str, int], np.ndarray] = {}
    diagnostics: dict[str, dict] = {}
    for slug in targets:
        for bid, arr in sorted(ic.session_boots(cfg, slug).items()):
            t = np.asarray(arr["ts"], float)
            native = np.asarray(arr["bike_vert_acc"], float)
            if not t.size:
                continue
            inst = [float(t[0])]
            while True:
                nxt = inst[-1] + float(rng.choice(dt))
                if nxt > float(t[-1]):
                    break
                inst.append(nxt)
            ti = np.asarray(inst, float)
            vi = np.interp(ti, t, native)
            held = vi[np.clip(np.searchsorted(ti, t, side="right") - 1,
                              0, vi.size - 1)]
            grids[(slug, int(bid))] = held
            syn_dt = np.diff(ti)
            diagnostics[f"{slug}#{int(bid)}"] = {
                "n_updates": int(ti.size),
                "median_interval_s": (float(np.median(syn_dt))
                                      if syn_dt.size else None),
            }
    return {
        "seed": int(seed),
        "channel": "bike_vert_acc",
        "source_session": source,
        "source_interval_count": int(dt.size),
        "source_interval_median_s": float(np.median(dt)),
        "grid": grids,
        "diagnostics": diagnostics,
    }


def decimated_lean(cfg: dict, target_slugs: list[str], source_slug: str,
                   seed: int) -> dict[tuple[str, int], np.ndarray]:
    """Compatibility wrapper for the original grid-only cadence control."""
    cc = cfg["cadence_control"]
    if source_slug != cc["source_session"] or list(target_slugs) != list(
            cc["target_sessions"]):
        c = dict(cfg)
        c["cadence_control"] = dict(cc, source_session=source_slug,
                                    target_sessions=list(target_slugs))
    else:
        c = cfg
    circuits = {s["circuit"] for s in cfg["sessions"]
                if s["slug"] in target_slugs}
    if len(circuits) != 1:
        raise ValueError("decimated_lean targets must belong to one circuit")
    return cadence_realisation(c, next(iter(circuits)), seed)["grid"]
