#!/usr/bin/env python3
"""run_all.py -- one-command orchestrator for the frozen protocol.

    python run_all.py                  # full run, five seeds, cache-aware
    python run_all.py --force          # ignore every cache and recompute
    python run_all.py --stage descriptive
    python run_all.py --seeds 42       # one seed, for a smoke test

What it does, in order:

  0. DESCRIPTIVE. Corpus sizes, broadcast cadences and the between-day sensing
     envelope, read straight off the deposited records. Deterministic: no RNG
     touches any of it, so it is computed ONCE and cached in
     results/descriptive.json.
  1. INDEXING. Corner identity per circuit. Deterministic. Reuses
     results/corner_indexing.json when it is present and structurally valid;
     the resampled-boot cache in results/cache/ is reused unconditionally
     because it is a pure function of the deposited CSVs.
  2. PER SEED. Everything whose value can depend on an RNG: the cluster
     bootstrap, the permutation nulls, the cadence-matched decimation, the
     pseudo-day split, the MDE resampling. One JSON per seed in
     results/per_seed/, so an interrupted run resumes where it stopped.
  3. AGGREGATE. results/aggregated_results.json, the single source of truth
     for the manuscript. Every numeric leaf is reported as mean, std, min, max
     and the five per-seed values, with a `deterministic` flag that is true
     when the five values are bit-identical. Nothing is given a fake spread.
  4. FIGURES. Every manuscript figure is regenerated from that aggregate and
     the deposited records unless ``--no-figures`` is requested explicitly.

HONESTY NOTES BUILT INTO THIS FILE, not decorations on it:

  * The frozen primary rank criterion is NOT EVALUABLE on this corpus
    and is emitted with that status and its reason. No substitute criterion
    chosen after seeing the data replaces it.
  * The detector is reported as DAY discrimination. The key that the
    manuscript cites as `detector.loso.auc` is the frozen
    leave-one-BOOT-SEGMENT-out figure; true leave-one-session-out is reported
    separately and is not evaluable here, because day (a) contributes exactly
    one session and holding it out leaves a single-class training set.
  * The missingness-pattern baseline and the cadence-matched refit are run and
    reported whatever they do to the headline. They are the point.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import pathlib
import platform
import subprocess
import sys
import time
import warnings

# One BLAS thread per worker: the parallelism here is across seeds.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import beta  # noqa: E402

import evaluate as ev  # noqa: E402
import features as ft  # noqa: E402
import index_corners as ic  # noqa: E402
import round3_audits as r3  # noqa: E402
import round4_audits as r4  # noqa: E402

warnings.filterwarnings("ignore")

HERE = pathlib.Path(__file__).resolve().parent
RESULTS = HERE / "results"
PERSEED = RESULTS / "per_seed"
LOGS = HERE / "logs"

# Session slug -> the key the manuscript uses in Table 1.
CORPUS_KEY = {
    "navarra_telemetry": "navarra_a",
    "navarra-050926-tanda1": "navarra_b1",
    "navarra-050926-tandas2-4": "navarra_b2",
    "tanda3-090826": "circuitB_1",
    "tanda4-090826": "circuitB_2",
}

# Channel-audit rows of Table 2 -> the raw channel(s) behind each one.
CHANNEL_GROUPS = {
    "lean": ["bike_lean_angle"],
    "speed_rear": ["speed_rear_raw_kmh"],
    "speed_front": ["speed_front_raw_kmh"],
    "tps": ["tps"],
    "brake_front": ["brake_front"],
    "vert_acc": ["bike_vert_acc"],
    "engine": ["rpm", "gear"],
    "gps_lat": ["adu_gps_lat_2d"],
    "imu": ["ax", "ay", "az"],
    "suspension": ["susp_front", "susp_rear"],
    "ats": ["ats"],
    "gps_lon": ["adu_gps_lon_2d"],
    "gps_speed": ["adu_gps_speed"],
    "brake_rear": ["brake_rear"],
    "torque_rear": ["torque_rear"],
}

DROP_FROM_DETECTOR_RESULT = ("oof", "y", "g", "kept_index", "episodes")

# The day-(b) transducer does not saturate on a single value: it is quantised
# in steps of about 0.03 bar and the top of its range is a band running from
# roughly 106.03 to 106.27 bar (float32 storage, so the configured 106.27 reads
# back as 106.269997). A plateau update is one within PLATEAU_TOL_BAR of the
# saturation value, which captures the whole band; the strict figure, within
# PLATEAU_TOL_STRICT_BAR, is reported alongside it.
PLATEAU_TOL_BAR = 1.0
PLATEAU_TOL_STRICT_BAR = 0.05


# ---------------------------------------------------------------------------
# small utilities
# ---------------------------------------------------------------------------
_LOG_FILE: pathlib.Path | None = None


def set_log_file(path: pathlib.Path) -> None:
    """Send every subsequent log line to ``path`` as well as to stdout.

    Worker processes inherit the path through the job tuple, not through this
    global, because the pool is spawned; each opens the file in append mode and
    writes whole lines, which is atomic enough for progress records.
    """
    global _LOG_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    _LOG_FILE = path


def log(msg: str, tag: str = "") -> None:
    stamp = time.strftime("%H:%M:%S")
    line = f"[{stamp}]{(' ' + tag) if tag else ''} {msg}"
    print(line, flush=True)
    if _LOG_FILE is not None:
        try:
            with _LOG_FILE.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except Exception:
            pass


def jsanitise(obj):
    """NaN/Inf -> None, numpy scalars -> python, arrays -> lists, int keys -> str."""
    if isinstance(obj, dict):
        return {str(k): jsanitise(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsanitise(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [jsanitise(v) for v in obj.tolist()]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if not math.isfinite(f) else f
    if isinstance(obj, (pd.Timestamp,)):
        return str(obj)
    if obj is None or isinstance(obj, (str, int)):
        return obj
    return str(obj)


def dump_json(path: pathlib.Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsanitise(obj), indent=2, allow_nan=False),
                    encoding="utf-8")


def strip_det(res: dict) -> dict:
    return {k: v for k, v in res.items() if k not in DROP_FROM_DETECTOR_RESULT}


def fast_cfg(cfg: dict) -> dict:
    """Same configuration with the cluster bootstrap switched off.

    Used ONLY inside nested calls whose interval is not reported: the 70
    detector refits of the permutation baselines and the 20 refits of the
    ablation. It changes no point estimate -- fit_detector's AUC, balanced
    accuracy and Brier score do not touch the RNG -- and it never applies to a
    headline interval. Headline intervals always use the configured
    bootstrap_replicates.
    """
    c = dict(cfg)
    c["bootstrap_replicates"] = 0
    return c


# ---------------------------------------------------------------------------
# STAGE 0 -- descriptive: corpus, cadence, sensing envelope
# ---------------------------------------------------------------------------
def _update_stream(cfg: dict, slug: str) -> pd.DataFrame:
    path = ic.datasets_root(cfg) / slug / "updates.csv.gz"
    u = pd.read_csv(path)
    if "origin" not in u.columns:
        u["origin"] = "delta"
    return u


def _median_period(u: pd.DataFrame, channel: str, delta_only: bool) -> dict:
    s = u[u["channel"] == channel]
    if delta_only:
        s = s[s["origin"] == "delta"]
    if not len(s):
        return {"n_updates": 0, "median_period_s": None,
                "p10_period_s": None, "p90_period_s": None,
                "value_min": None, "value_max": None}
    d = s.sort_values(["boot_id", "ts"]).groupby("boot_id")["ts"].diff()
    d = d[np.isfinite(d) & (d > 0)]
    v = pd.to_numeric(s["value"], errors="coerce")
    v = v[np.isfinite(v)]
    return {
        "n_updates": int(len(s)),
        "median_period_s": float(d.median()) if len(d) else None,
        "p10_period_s": float(np.percentile(d, 10)) if len(d) else None,
        "p90_period_s": float(np.percentile(d, 90)) if len(d) else None,
        "value_min": float(v.min()) if len(v) else None,
        "value_max": float(v.max()) if len(v) else None,
    }


def _union_seconds(intervals) -> float:
    """Length of the union of a set of [t0, t1] intervals."""
    iv = sorted(intervals)
    if not iv:
        return 0.0
    total, cs, ce = 0.0, iv[0][0], iv[0][1]
    for a, b in iv[1:]:
        if a > ce:
            total += ce - cs
            cs, ce = a, b
        else:
            ce = max(ce, b)
    return float(total + ce - cs)


def recorded_seconds(smp: pd.DataFrame) -> dict:
    """Wall-clock coverage of one session's records.

    `ts` is comparable inside a source log file and NOT across files: each log
    restarts its own clock, and utc_unix is zero everywhere, so there is no
    common time base. The coverage of a session is therefore the sum over
    source files of the union of that file's segment intervals.

    This distinction is not pedantry on this corpus. In the Navarra deposits
    each source file holds exactly one acquisition segment, so the three
    conventions almost coincide. In the second-circuit deposits a single source
    file is fragmented into up to a few hundred segments that all share one
    clock, and summing their spans over-counts the session by two orders of
    magnitude.
    """
    spans = smp.groupby(["src_file", "boot_id"])["ts"].agg(["min", "max"])
    by_file = {}
    for (src, _bid), row in spans.iterrows():
        by_file.setdefault(src, []).append((float(row["min"]), float(row["max"])))
    return {
        "seconds": float(sum(_union_seconds(v) for v in by_file.values())),
        "seconds_sum_of_segment_spans": float((spans["max"] - spans["min"]).sum()),
        "seconds_union_ignoring_file_boundaries": _union_seconds(
            [(float(a), float(b)) for v in by_file.values() for a, b in v]),
        "n_src_files": int(len(by_file)),
        "max_segments_per_src_file": int(max(len(v) for v in by_file.values())),
    }


def stage_descriptive(cfg: dict, force: bool = False) -> dict:
    out_path = RESULTS / "descriptive.json"
    if out_path.exists() and not force:
        try:
            d = json.loads(out_path.read_text(encoding="utf-8"))
            if d.get("_schema") == 7:
                log("descriptive: reusing results/descriptive.json")
                return d
        except Exception:
            pass
    t0 = time.time()
    sat = float(cfg["censoring"]["saturation_bar_day_b"])
    censor = float(cfg["censoring"]["brake_front_bar"])
    # The pressure channel is stored as float32, so the plateau value is
    # 106.269997 where the configuration says 106.27. A plateau sample is one
    # within PLATEAU_TOL_BAR of the saturation value; without the tolerance the
    # comparison silently reports a saturated fraction of zero.
    tol = PLATEAU_TOL_BAR
    tol_strict = PLATEAU_TOL_STRICT_BAR

    corpus, per_session_channels, brake, susp, ats, imu = {}, {}, {}, {}, {}, {}
    for s in cfg["sessions"]:
        slug = s["slug"]
        log(f"descriptive: reading {slug}")
        smp = pd.read_csv(ic.datasets_root(cfg) / slug / "samples.csv.gz",
                          usecols=["boot_id", "ts", "src_file"])
        boots = ic.session_boots(cfg, slug)
        entry = {
            "session": slug, "circuit": s["circuit"], "day": s["day"],
            "n_segments": int(smp["boot_id"].nunique()),
            "n_segments_analysed": int(len(boots)),
        }
        entry.update(recorded_seconds(smp))
        entry.update({
            "seconds_analysed": float(sum(a["ts"][-1] - a["ts"][0]
                                          for a in boots.values())),
            "n_log_rows": int(len(smp)),
            "surface_label": s["surface"],
            "surface_is_assumption": bool(s["surface_is_assumption"]),
        })
        corpus[CORPUS_KEY[slug]] = entry

        # Segmentation provenance, read from the deposit's own metadata rather
        # than inferred. It is what answers "why is circuit B fragmented": the
        # boot_id counter increments at a firmware boot banner AND at any
        # backwards timestamp jump above one second, so the gap between the
        # banner count and the segment count is the number of splits caused by
        # timestamp regressions rather than by power cycles.
        meta_path = ic.datasets_root(cfg) / slug / "metadata.json"
        if meta_path.exists():
            md = json.loads(meta_path.read_text(encoding="utf-8"))
            ca = md.get("corruption_audit") or {}
            entry["segmentation_provenance"] = {
                "boot_banners_in_raw": md.get("boot_banners_in_raw"),
                "continuity_segments_in_updates": md.get(
                    "continuity_segments_in_updates"),
                "nul_line_fraction": ca.get("nul_line_fraction"),
                "source": "deposited metadata.json of this session",
                "rule": md.get("segmentation_note"),
            }

        u = _update_stream(cfg, slug)
        chans = {}
        for grp, raw in CHANNEL_GROUPS.items():
            chans[grp] = {r: {"delta_origin": _median_period(u, r, True),
                              "all_origins": _median_period(u, r, False)}
                          for r in raw}
        per_session_channels[slug] = chans

        bf = u[u["channel"] == "brake_front"]
        bv = pd.to_numeric(bf["value"], errors="coerce").to_numpy(float)
        bv = bv[np.isfinite(bv)]
        braking = bv[bv > 1.0]
        brake[slug] = {
            "n_updates": int(bv.size),
            "n_braking_updates_gt_1bar": int(braking.size),
            "max_bar": float(bv.max()) if bv.size else None,
            "p95_bar": float(np.percentile(bv, 95)) if bv.size else None,
            "fraction_all_updates_at_plateau": (
                float(np.mean(bv >= sat - tol)) if bv.size else None),
            "fraction_braking_updates_at_plateau": (
                float(np.mean(braking >= sat - tol)) if braking.size else None),
            "fraction_braking_updates_above_censor": (
                float(np.mean(braking > censor)) if braking.size else None),
            "fraction_braking_updates_at_plateau_strict": (
                float(np.mean(braking >= sat - tol_strict)) if braking.size
                else None),
            "plateau_band_bar": (
                [float(braking[braking >= sat - tol].min()),
                 float(braking[braking >= sat - tol].max())]
                if braking.size and (braking >= sat - tol).any() else None),
            "plateau_tolerance_bar": tol,
            "plateau_tolerance_strict_bar": tol_strict,
        }

        susp[slug] = {c: {"n_updates": chans["suspension"][c]["all_origins"]["n_updates"],
                          "min_mm": chans["suspension"][c]["all_origins"]["value_min"],
                          "max_mm": chans["suspension"][c]["all_origins"]["value_max"]}
                      for c in ("susp_front", "susp_rear")}
        a = chans["ats"]["ats"]["all_origins"]
        ats[slug] = {"n_updates": a["n_updates"],
                     "n_delta_updates": chans["ats"]["ats"]["delta_origin"]["n_updates"],
                     "value_min_C": a["value_min"], "value_max_C": a["value_max"],
                     "median_period_s": a["median_period_s"]}
        imu[slug] = {c: chans["imu"][c]["all_origins"] for c in ("ax", "ay", "az")}

    # -- cadence per channel group, pooled by day -----------------------------
    day_of = {s["slug"]: s["day"] for s in cfg["sessions"]}
    groups_of_day = {"a": ["navarra_telemetry"],
                     "b": ["navarra-050926-tanda1", "navarra-050926-tandas2-4"],
                     "c": ["tanda3-090826", "tanda4-090826"]}

    def pooled(slugs, grp, raw, field="median_period_s"):
        vals, wts = [], []
        for sl in slugs:
            d = per_session_channels[sl][grp][raw]["delta_origin"]
            if d[field] is not None and d["n_updates"] > 0:
                vals.append(d[field])
                wts.append(d["n_updates"])
        if not vals:
            return None
        # update-count weighted median across the sessions of the day
        o = np.argsort(vals)
        v = np.asarray(vals)[o]
        w = np.asarray(wts, float)[o]
        c = np.cumsum(w) / w.sum()
        return float(v[int(np.searchsorted(c, 0.5))])

    channels = {}
    for grp, raw in CHANNEL_GROUPS.items():
        entry = {}
        for r in raw:
            entry[r] = {d: pooled(sl, grp, r) for d, sl in groups_of_day.items()}
        if len(raw) == 1:
            r = raw[0]
            period = {"day_a": entry[r]["a"], "day_b": entry[r]["b"],
                      "circuit_b": entry[r]["c"]}
        else:
            period = {r: {"day_a": entry[r]["a"], "day_b": entry[r]["b"],
                          "circuit_b": entry[r]["c"]} for r in raw}
        channels[grp] = {
            "raw_channels": raw,
            "period_s": period,
            "per_session": {sl: {r: per_session_channels[sl][grp][r] for r in raw}
                            for sl in day_of},
        }

    lean_a = channels["lean"]["period_s"]["day_a"]
    lean_b = channels["lean"]["period_s"]["day_b"]
    channels["lean"]["cadence_ratio_day_a_over_day_b"] = (
        None if not (lean_a and lean_b) else float(lean_a / lean_b))
    channels["_note"] = (
        "period_s is the median inter-update interval of the DELTA-origin "
        "broadcast stream, pooled within acquisition day (update-count "
        "weighted median across that day's sessions). Baseline and resync "
        "emissions are excluded because they are re-statements of a value, not "
        "reports of a change. all_origins figures are kept per session under "
        "per_session for anyone who wants the other convention.")

    day_b_slugs = groups_of_day["b"]
    envelope = {
        "brake": {
            "per_session": brake,
            "day_a_max_bar": brake["navarra_telemetry"]["max_bar"],
            "day_b_max_bar": max(brake[s]["max_bar"] for s in day_b_slugs),
            "saturation_bar_day_b_config": sat,
            "censor_bar_applied": censor,
            "saturated_fraction": {
                s: {"of_braking_updates": brake[s]["fraction_braking_updates_at_plateau"],
                    "of_all_updates": brake[s]["fraction_all_updates_at_plateau"],
                    "above_censor_level_of_braking_updates":
                        brake[s]["fraction_braking_updates_above_censor"],
                    "of_braking_updates_strict":
                        brake[s]["fraction_braking_updates_at_plateau_strict"],
                    "plateau_band_bar": brake[s]["plateau_band_bar"]}
                for s in brake},
            "note": ("A braking update is one reporting more than 1 bar. The "
                     "plateau is the top-of-range band within "
                     f"{PLATEAU_TOL_BAR:g} bar of the configured day-(b) "
                     "saturation value, because the channel is quantised in "
                     "steps of about 0.03 bar and does not pile up on a single "
                     "code; of_braking_updates_strict applies the same test "
                     f"within {PLATEAU_TOL_STRICT_BAR:g} bar and is therefore "
                     "much smaller. The censoring level applied to every "
                     "session is the day-(a) maximum, the highest level at "
                     "which both days are known to be uncensored. Read "
                     "above_censor_level_of_braking_updates as the amount of "
                     "day-(b) braking effort that censoring discards."),
        },
        "suspension": {
            "ranges_mm": susp,
            "note": ("Ranges are of the raw broadcast values. The two days do "
                     "not share a convention and no calibration record exists "
                     "to map one onto the other, so both channels are excluded "
                     "from every between-day quantity."),
        },
        "imu": {
            "per_session": imu,
            "period_s": {"day_a": pooled(groups_of_day["a"], "imu", "ax"),
                         "day_b": pooled(groups_of_day["b"], "imu", "ax"),
                         "circuit_b": pooled(groups_of_day["c"], "imu", "ax")},
            "note": ("Auxiliary inertial channels ax, ay, az: broadcast period "
                     "and raw value range, scale factor unconfirmed."),
        },
        "ats": {
            "updates_and_range": ats,
            "note": ("Air temperature. n_delta_updates counts the updates the "
                     "logger marks with origin 'delta', that is, the ones it "
                     "reports as a change of value; it is 0 on day (a), so on "
                     "that day a repeated reading and a newly measured one "
                     "cannot be told apart. The value itself does move on day "
                     "(a) (value_min_C to value_max_C), and the within-day "
                     "excursion is of the same order as the between-day "
                     "offset, so this channel does not measure the between-day "
                     "temperature difference well enough to be used as a "
                     "covariate."),
        },
    }

    corpus["_note"] = (
        "n_segments counts every acquisition segment in the deposited samples "
        "file; n_segments_analysed counts those that survive the 60-second "
        "minimum and become resampling clusters and evaluation folds. `seconds` "
        "is wall-clock coverage of the records, stationary intervals included, "
        "computed as the sum over source log files of the union of that file's "
        "segment intervals, because ts restarts with each log and no common "
        "clock exists (utc_unix is zero in every file). The two alternative "
        "conventions are kept alongside it: they agree to within a few per cent "
        "on the Navarra sessions, where one log file holds one segment, and "
        "disagree by two orders of magnitude on the second-circuit sessions, "
        "where one log file is fragmented into up to "
        f"{max(v['max_segments_per_src_file'] for v in corpus.values()):d} "
        "segments sharing a single clock.")

    out = {
        "_schema": 7,
        "corpus": corpus,
        "channels": channels,
        "envelope": envelope,
        "runtime_seconds": float(time.time() - t0),
    }
    dump_json(out_path, out)
    log(f"descriptive: done in {out['runtime_seconds']:.1f} s")
    return json.loads(out_path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# STAGE 1 -- corner indexing (deterministic)
# ---------------------------------------------------------------------------
def indexing_fingerprint(cfg: dict) -> str:
    """Identity of the inputs that determine the corner indexing.

    Corner indexing is deterministic, so it is cached -- but "valid" has to
    mean "produced by the code and the settings now on disk". A cached file
    that predates an edit to index_corners.py is stale, not valid, and reusing
    it would quietly publish numbers no longer produced by the frozen
    pipeline. The fingerprint covers the two modules that build the episodes
    and the configuration blocks they read.
    """
    h = hashlib.sha256()
    for mod in ("index_corners.py", "features.py"):
        h.update((HERE / mod).read_bytes())
    for block in ("corner_indexing", "episode", "sessions", "resample_hz",
                  "paths"):
        h.update(json.dumps(cfg.get(block), sort_keys=True).encode())
    return h.hexdigest()[:16]


def _indexing_valid(d, fp: str) -> bool:
    if not isinstance(d, dict):
        return False
    if d.get("_fingerprint") != fp:
        return False
    for c in ("navarra", "talavera"):
        g = d.get(c)
        if not isinstance(g, dict) or "episodes_total" not in g:
            return False
        if "recovery_rate" not in g or "n_corners_template" not in g:
            return False
    return True


C1_RECOVERY_MIN = 0.80
C1_MONOTONICITY_MIN = 0.95
C1_CONSEQUENCE = (
    "Frozen analysis plan, notes.md checkpoint C1, frozen before any S_k was "
    "computed: 'Si C1 falla en Navarra, no hay D1: el paper pasa a D2+D3 y se "
    "dice.' -- if the C1 gate fails at Navarra there is no D1, the paper falls "
    "back to D2 plus D3 and says so. The gate thresholds are the ones written "
    "into index_corners.py before the run and are not renegotiated here.")


def c1_gate(indexing: dict) -> dict:
    """The frozen corner-indexing gate, reported as a first-class
    result whichever way it falls."""
    per = {}
    for circuit, g in indexing.items():
        if circuit.startswith("_") or not isinstance(g, dict):
            continue
        rec = g.get("recovery_rate")
        mono = g.get("lap_sequence_monotonicity")
        per[circuit] = {
            "recovery_rate": rec,
            "recovery_rate_threshold": C1_RECOVERY_MIN,
            "recovery_rate_passed": (None if rec is None
                                     else bool(rec >= C1_RECOVERY_MIN)),
            "lap_sequence_monotonicity": mono,
            "lap_sequence_monotonicity_threshold": C1_MONOTONICITY_MIN,
            "lap_sequence_monotonicity_passed": (
                None if mono is None or not math.isfinite(float(mono))
                else bool(float(mono) >= C1_MONOTONICITY_MIN)),
            "n_laps_checked": g.get("n_laps_checked"),
            "n_corners_template": g.get("n_corners_template"),
            "episodes_total": g.get("episodes_total"),
            "lap_period_s": g.get("lap_period_s"),
            "latitude_within_corner_mad_m": g.get("latitude_within_corner_mad_m"),
            "latitude_across_lap_mad_m": g.get("latitude_across_lap_mad_m"),
            "latitude_concentration_ratio": g.get("latitude_concentration_ratio"),
            "recovery_rate_per_session": g.get("recovery_rate_per_session"),
            "gate_passed": bool(g.get("gate_passed", False)),
        }
    nav = per.get("navarra", {})
    return {
        "criterion": ("template recovery rate >= 0.80 AND lap-sequence "
                      "monotonicity >= 0.95, per circuit"),
        "per_circuit": per,
        "gate_passed_navarra": nav.get("gate_passed"),
        "gate_passed_all_circuits": all(v.get("gate_passed") is True
                                        for v in per.values()) if per else None,
        "consequence": C1_CONSEQUENCE,
        "consequence_applied": (
            "D1 (the corner-matched contrast) is DEMOTED to exploratory and is "
            "reported with an explicit failed-gate flag; the core reported "
            "result is D2 (the per-episode day detector with all its baselines) "
            "plus D3 (the controls). The S_k ranking is still computed and "
            "published because the corner ranking is an exploratory "
            "descriptive quantity, but nothing downstream of corner identity "
            "may be read as confirmatory."
            if nav.get("gate_passed") is False else
            "D1 retains the status the frozen analysis plan gives it."),
        "latitude_check_note": (
            "The independent geometric check is the one part of the indexing "
            "that is strong at Navarra: apex latitudes inside a corner are far "
            "more concentrated than across a lap. It is a necessary condition, "
            "not a sufficient one, and it does not overturn the gate."),
    }


def stage_indexing(cfg: dict, force: bool = False) -> dict:
    out_path = RESULTS / "corner_indexing.json"
    fp = indexing_fingerprint(cfg)
    if out_path.exists() and not force:
        try:
            d = json.loads(out_path.read_text(encoding="utf-8"))
            if _indexing_valid(d, fp):
                log("indexing: reusing results/corner_indexing.json")
                return d
            log("indexing: cached file does not match the current code or "
                "settings; recomputing")
        except Exception:
            pass
    log("indexing: recomputing")
    out = {"_fingerprint": fp}
    for circuit in ("navarra", "talavera"):
        r = ic.index_circuit(cfg, circuit, verbose=False)
        out[circuit] = r.get("gate", {"gate_passed": False,
                                      "reason": r.get("reason", "")})
    dump_json(out_path, out)
    return json.loads(out_path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# STAGE 2 -- everything that depends on a seed
# ---------------------------------------------------------------------------
def missingness_detector(E: pd.DataFrame, cfg: dict, seed: int) -> dict:
    """The missingness-pattern baseline with its FULL cluster-bootstrap
    interval. Identical construction to evaluate.detector_baselines, repeated
    here only because the nested calls in that function are run with the
    bootstrap switched off for speed and this one is a headline number."""
    det = cfg["detector"]
    names = ft.FEATURE_NAMES
    Ev = E[E["valid"]].copy()
    counts = Ev.groupby("group").size()
    Ev = Ev[Ev["group"].isin(counts[counts >= det["min_episodes_per_group"]].index)
            ].reset_index(drop=True)
    miss_names = [f"miss_{n}" for n in names]
    for n, mn in zip(names, miss_names):
        Ev[mn] = (~np.isfinite(Ev[n].to_numpy(float))).astype(float)
    frac = {n: float(Ev[mn].mean()) for n, mn in zip(names, miss_names)}
    by_day = {str(d): {n: float(g[mn].mean()) for n, mn in zip(names, miss_names)}
              for d, g in Ev.groupby("day")}
    if Ev[miss_names].to_numpy().std(axis=0).max() <= 0:
        return {"status": "no missingness variation",
                "missing_fraction_overall": frac, "missing_fraction_by_day": by_day}
    r = strip_det(ev.fit_detector(Ev, cfg, seed, feature_names=miss_names))
    r["missing_fraction_overall"] = frac
    r["missing_fraction_by_day"] = by_day
    r["note"] = ("the detector is given ONLY which features are missing, not "
                 "their values; its score shows that channel presence suffices "
                 "for day discrimination, but does not identify whether the "
                 "pattern arose from logger configuration, behaviour, or another "
                 "day-level change")
    return r


def pseudo_day_split(E: pd.DataFrame, cfg: dict, seed: int) -> pd.DataFrame:
    """False-positive control for the detector: the September day is split into
    two pseudo-days at the boot-segment level, drawn per seed. No surface
    change can exist between the halves by construction."""
    D = E[E["day"] == "b"].copy()
    groups = np.asarray(sorted(D["group"].unique()))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(groups)
    half = perm.size // 2
    pos = set(perm[:half])
    D["pseudo_day"] = ["p1" if g in pos else "p2" for g in D["group"]]
    D["label"] = (D["pseudo_day"] == "p1").astype(int)
    D["day"] = D["pseudo_day"]
    return D


def run_seed(args) -> dict:
    cfg, seed, sens_perm, fingerprint, log_path = args
    import random
    if log_path is not None:
        set_log_file(pathlib.Path(log_path))
    random.seed(int(seed))
    np.random.seed(int(seed))
    t_seed = time.time()
    tag = f"[seed {seed}]"
    out: dict = {"seed": seed, "not_evaluable": [],
                 "result_schema": RESULT_SCHEMA, "_fingerprint": fingerprint}
    cfast = fast_cfg(cfg)

    # -- corpora -------------------------------------------------------------
    log("building one shared cadence realisation", tag)
    cadence = ft.cadence_realisation(cfg, "navarra", seed)
    corpora: dict[str, pd.DataFrame] = {}
    indexes: dict[str, dict] = {}
    for mode in ev.CONTROL_MODES:
        log(f"building navarra corpus: {mode}", tag)
        corpora[mode], indexes[mode] = ev.build_corpus(
            cfg, "navarra", seed=seed, control=mode, cadence=cadence)
    E = corpora["nominal"]
    Ecm = corpora["grid_only"]
    Err = corpora["roll_rate_matched"]
    Ers = corpora["resegmented"]
    Eco = corpora["combined"]
    idx_nav = indexes["nominal"]
    log("building circuit-B corpus", tag)
    Etal, idx_tal = ev.build_corpus(cfg, "talavera", seed=seed)

    ck = pd.crosstab(E["corner_k"], E["day"])
    out["corpus_episodes"] = {
        "navarra": {
            "by_session": E.groupby("session").size().to_dict(),
            "by_day": E.groupby("day").size().to_dict(),
            "by_session_day": {f"{a}|{b}": int(v) for (a, b), v in
                               E.groupby(["session", "day"]).size().items()},
            "indexed_by_day": E[E["corner_k"] >= 0].groupby("day").size().to_dict(),
            "unindexed_by_day": E[E["corner_k"] < 0].groupby("day").size().to_dict(),
            "per_corner_per_day": {str(int(k)): {str(c): int(ck.loc[k, c])
                                                 for c in ck.columns}
                                   for k in ck.index},
            "total": int(len(E)),
            "valid_fraction": float(E["valid"].mean()),
        },
        "talavera": {
            "by_session": Etal.groupby("session").size().to_dict(),
            "per_corner_per_session": {
                f"{s}|{int(k)}": int(v) for (s, k), v in
                Etal.groupby(["session", "corner_k"]).size().items()},
            "total": int(len(Etal)),
        },
    }
    match_reseg = ev.match_episode_corpora(E, Ers, cfg)
    match_combined = ev.match_episode_corpora(E, Eco, cfg)
    # The full pair list is a per-episode artefact: it is written beside the
    # per-seed JSON as a CSV and NOT carried into the aggregate, where merging
    # five lists of several hundred dictionaries would produce a file nobody can
    # read and no quantity the manuscript quotes.
    feature_changes = {
        "grid_only_fixed_corpus": ev.feature_change_audit(E, Ecm),
        "roll_rate_matched_fixed_corpus": ev.feature_change_audit(E, Err),
        "resegmented_matched_episodes": ev.feature_change_audit(
            E, Ers, match_reseg),
        "combined_matched_episodes": ev.feature_change_audit(
            E, Eco, match_combined),
    }
    match_summary = {}
    for name, m in (("resegmented", match_reseg), ("combined", match_combined)):
        pairs = m.pop("pairs")
        pd.DataFrame(pairs).to_csv(
            PERSEED / f"episode_matching_{name}_seed_{seed}.csv", index=False)
        m["pairs_file"] = f"episode_matching_{name}_seed_{seed}.csv"
        m["pairs_note"] = ("one row per matched pair; written per seed because "
                           "it is per-episode detail, not an aggregate quantity")
        match_summary[name] = m
    out["cadence_control"] = {
        "realisation": {k: v for k, v in cadence.items()
                        if k not in ("grid", "updates")},
        "corpus": {mode: ev.corpus_diagnostics(frame, cfg)
                   for mode, frame in corpora.items()},
        "episode_matching": match_summary,
        "feature_changes": feature_changes,
        "estimands": cfg["cadence_control"]["variants"],
    }

    # -- D2 detector, nominal ------------------------------------------------
    log("detector: nominal, leave-one-boot-segment-out", tag)
    t0 = time.time()
    res = ev.fit_detector(E, cfg, seed)
    log(f"detector nominal done in {time.time() - t0:.0f} s, "
        f"AUC={res.get('AUC')}", tag)
    nominal = strip_det(res)
    nominal["fold_unit"] = "boot segment (group = session#boot_id)"
    nominal["reading"] = ("DAY discrimination, not surface detection: with one "
                          "damp day in the corpus, day and surface are the same "
                          "factor")
    out["detector_nominal"] = nominal
    out["per_corner_evidence"] = ev.per_corner_evidence(res)

    # true leave-one-session-out: report why it cannot be run
    sess_by_label = {}
    for s in cfg["sessions"]:
        if s["circuit"] == "navarra":
            sess_by_label.setdefault(s["label"], []).append(s["slug"])
    if min(len(v) for v in sess_by_label.values()) < 2:
        reason = ("day (a) contributes exactly one session, so holding that "
                  "session out leaves a single-class training set and holding "
                  "any other out leaves a single-class test set; no pooled "
                  "out-of-fold AUC exists at session level. The frozen "
                  "fold unit is the boot segment and that is what "
                  "detector.loso.auc reports.")
        out["detector_true_loso"] = {"status": "not evaluable", "reason": reason,
                                     "sessions_per_class":
                                         {str(k): len(v) for k, v in
                                          sess_by_label.items()}}
        out["not_evaluable"].append({"what": "detector.leave_one_session_out",
                                     "reason": reason})
    else:
        Es = E.copy()
        Es["group"] = Es["session"]
        out["detector_true_loso"] = strip_det(ev.fit_detector(Es, cfg, seed))

    # -- D2 detector, separate cadence-control estimands ---------------------
    control_results = {}
    for mode in ("grid_only", "roll_rate_matched", "resegmented", "combined"):
        log(f"detector: cadence control {mode}", tag)
        t0 = time.time()
        result = strip_det(ev.fit_detector(corpora[mode], cfg, seed))
        result["delta_AUC_vs_nominal"] = (
            None if result.get("AUC") is None or nominal.get("AUC") is None
            else float(nominal["AUC"] - result["AUC"]))
        result["estimand"] = cfg["cadence_control"]["variants"][mode]
        control_results[mode] = result
        log(f"detector {mode} done in {time.time() - t0:.0f} s, "
            f"AUC={result.get('AUC')}", tag)
    out["detector_cadence_controls"] = control_results
    # Legacy key retained for result consumers; its scope is now explicit.
    out["detector_cadence_matched"] = control_results["grid_only"]
    cm = control_results["grid_only"]

    # -- baselines -----------------------------------------------------------
    log("detector: baselines (this is the slow part)", tag)
    t0 = time.time()
    base = ev.detector_baselines(E, cfast, seed, nominal)
    base["missingness_only"] = missingness_detector(E, cfg, seed)
    base["_bootstrap_note"] = (
        "The nested refits of permuted_features and "
        "permuted_day_labels_by_segment are run with the cluster bootstrap "
        "switched off; their point estimates are unaffected and no interval "
        "from them is reported. missingness_only is recomputed separately with "
        "the full configured bootstrap because it is a headline number.")
    out["detector_baselines"] = base
    log(f"baselines done in {time.time() - t0:.0f} s; "
        f"missingness AUC={base['missingness_only'].get('AUC')}", tag)

    # Missingness and the fold-selected single feature under each cadence
    # estimand. The second one is what answers "which coordinate does the
    # detector actually use once cadence is matched", control by control.
    out["detector_baselines_cadence_controls"] = {
        mode: {
            "missingness_only": missingness_detector(frame, cfg, seed),
            "best_single_feature_score": ev.single_feature_score_baseline(
                frame, cfg),
        }
        for mode, frame in corpora.items() if mode != "nominal"}
    out["detector_baselines_cadence_matched"] = \
        out["detector_baselines_cadence_controls"]["grid_only"]

    # -- ablation ------------------------------------------------------------
    log("detector: feature ablation", tag)
    t0 = time.time()
    out["ablation"] = ev.feature_ablation(E, cfast, seed, nominal.get("AUC", np.nan))
    out["ablation_cadence_controls"] = {
        mode: ev.feature_ablation(
            corpora[mode], cfast, seed, control_results[mode].get("AUC", np.nan))
        for mode in ("grid_only", "roll_rate_matched", "resegmented", "combined")
    }
    out["ablation_cadence_matched"] = \
        out["ablation_cadence_controls"]["grid_only"]
    log(f"ablation done in {time.time() - t0:.0f} s", tag)

    # -- detector controls ---------------------------------------------------
    log("detector: pseudo-day control on day (b)", tag)
    Dp = pseudo_day_split(E, cfg, seed)
    r = ev.fit_detector(Dp, cfg, seed)
    ctrl_pd = strip_det(r)
    ctrl_pd["construction"] = ("day (b) boot segments split at random into two "
                               "pseudo-days; no surface change exists between "
                               "them by construction")
    ctrl_pd["n_segments_p1"] = int(Dp[Dp["label"] == 1]["group"].nunique())
    ctrl_pd["n_segments_p2"] = int(Dp[Dp["label"] == 0]["group"].nunique())
    out["detector_control_pseudo_day"] = ctrl_pd

    log("detector: same-day session pair at circuit B", tag)
    t0 = time.time()
    Et = Etal.copy()
    Et["label"] = (Et["session"] == "tanda3-090826").astype(int)
    ctrl_tal = strip_det(ev.fit_detector(Et, cfg, seed))
    ctrl_tal["construction"] = ("two sessions of the SAME day at the second "
                               "circuit, labelled against each other; a score "
                               "comparable to Navarra's would mean the detector "
                               "reads session-level nuisance")
    out["detector_control_circuitB"] = ctrl_tal
    log(f"circuit-B control done in {time.time() - t0:.0f} s, "
        f"AUC={ctrl_tal.get('AUC')}", tag)

    # -- D1 contrast ---------------------------------------------------------
    log("contrast: navarra", tag)
    con = ev.corner_contrast(E, cfg, seed)
    out["contrast_navarra"] = con
    out["contrast_navarra_cadence_controls"] = {
        mode: ev.corner_contrast(corpora[mode], cfg, seed)
        for mode in ("grid_only", "roll_rate_matched", "resegmented", "combined")}
    out["contrast_navarra_cadence_matched"] = \
        out["contrast_navarra_cadence_controls"]["grid_only"]

    # the frozen rank criterion, and why it cannot be scored
    nc_eval = con.get("n_corners_evaluable")
    nc_tmpl = int(E["corner_k"].max() + 1) if len(E) else 0
    def _exact_p(n):
        return None if not n or n < 2 else float(6.0 / (n * (n - 1)))
    out["rank_criterion"] = {
        "status": "not evaluable",
        "reason": cfg["preregistration"]["primary_rank_criterion"],
        "exact_p_at_n_corners_evaluable": _exact_p(nc_eval),
        "n_corners_evaluable": nc_eval,
        "exact_p_at_n_corners_template": _exact_p(nc_tmpl),
        "n_corners_template": nc_tmpl,
        "formula": "Pr(both declared corners in the top three) = 6 / (Nc (Nc-1))",
    }
    out["not_evaluable"].append(
        {"what": "contrast.rank_criterion (the frozen PRIMARY criterion)",
         "reason": cfg["preregistration"]["primary_rank_criterion"]})

    # controls for the contrast
    log("contrast: controls", tag)
    Db = E[E["day"] == "b"].copy()
    Db["day"] = np.where(Db["session"] == "navarra-050926-tanda1", "p1", "p2")
    ctrl_arch = ev.corner_contrast(Db, cfg, seed, pos_days=("p1",), neg_days=("p2",))
    ctrl_arch["construction"] = ("same day (b), same circuit: stint-1 archive "
                                 "against the stints-2-4 archive")
    out["contrast_control_pseudo_day"] = ctrl_arch

    Dr = pseudo_day_split(E, cfg, seed)
    ctrl_rand = ev.corner_contrast(Dr, cfg, seed, pos_days=("p1",), neg_days=("p2",))
    ctrl_rand["construction"] = ("same day (b), same circuit: boot segments "
                                 "split at random into two pseudo-days, drawn "
                                 "per seed")
    out["contrast_control_pseudo_day_random"] = ctrl_rand

    Etc = Etal.copy()
    Etc["day"] = np.where(Etc["session"] == "tanda3-090826", "t3", "t4")
    ctrl_talc = ev.corner_contrast(Etc, cfg, seed, pos_days=("t3",), neg_days=("t4",))
    ctrl_talc["construction"] = ("same-day session pair at the second circuit; "
                                 "this is the frozen control, and it "
                                 "inherits the poor corner recovery of that "
                                 "circuit")
    out["contrast_control_circuitB"] = ctrl_talc

    # -- MDE -----------------------------------------------------------------
    log("minimum detectable effect", tag)
    t0 = time.time()
    out["mde"] = ev.minimum_detectable_effect(E, cfg, seed)
    out["mde_versus_n"] = ev.mde_versus_n(E, cfg, seed)
    log(f"mde done in {time.time() - t0:.0f} s, mde_deg={out['mde'].get('mde_deg')}",
        tag)

    # -- sensitivity ---------------------------------------------------------
    log("sensitivity grid", tag)
    t0 = time.time()
    csens = dict(cfast)
    csens["permutation_replicates"] = sens_perm
    grid = []
    sv = cfg["sensitivity"]
    for lean in sv["lean_deg"]:
        for spd in sv["speed_kmh"]:
            for cb in sv["censor_bar"]:
                ep_cfg = dict(cfg["episode"])
                ep_cfg["lean_deg"] = float(lean)
                ep_cfg["speed_kmh"] = float(spd)
                Eg, _ = ev.build_corpus(cfg, "navarra", ep_cfg=ep_cfg,
                                        censor_bar=float(cb), seed=seed)
                d = ev.fit_detector(Eg, csens, seed)
                c = ev.corner_contrast(Eg, csens, seed)
                grid.append({
                    "lean_deg": float(lean), "speed_kmh": float(spd),
                    "censor_bar": float(cb),
                    "n_episodes": int(len(Eg)),
                    "n_indexed": int((Eg["corner_k"] >= 0).sum()),
                    "detector_status": d.get("status"),
                    "AUC": d.get("AUC"),
                    "balanced_accuracy": d.get("balanced_accuracy"),
                    "contrast_status": c.get("status"),
                    "n_corners_evaluable": c.get("n_corners_evaluable"),
                    "H": c.get("H"),
                    "H_reference_episode_shuffle_exceedance": (
                        (c.get("H_reference_episode_shuffle") or {})
                        .get("exceedance_fraction")),
                    "H_reference_segment_shuffle_exceedance": (
                        (c.get("H_reference_segment_shuffle") or {})
                        .get("exceedance_fraction")),
                    "top2_corners": c.get("top2_corners"),
                })
    out["sensitivity"] = {
        "grid": grid,
        "reduction": {
            "permutation_replicates_used": int(sens_perm),
            "permutation_replicates_configured": int(cfg["permutation_replicates"]),
            "bootstrap_replicates_used": 0,
            "bootstrap_replicates_configured": int(cfg["bootstrap_replicates"]),
            "why": ("secondary sweep, 27 cells per seed; no interval from the "
                    "sensitivity grid is reported in the manuscript and no "
                    "headline replicate count is affected"),
        },
    }
    log(f"sensitivity done in {time.time() - t0:.0f} s", tag)

    out["runtime_seconds"] = float(time.time() - t_seed)
    log(f"SEED COMPLETE in {out['runtime_seconds'] / 60:.1f} min", tag)
    return out


RESULT_SCHEMA = 3


# Configuration fields that govern reporting only. Changing their explanatory
# wording must not invalidate expensive per-seed simulations whose numerical
# settings and scientific rules are unchanged.
_SEED_FINGERPRINT_REPORT_ONLY = {
    ("preregistration", "record_type"),
    ("preregistration", "corrections_after_freezing"),
    ("sensitivity", "reduction_note"),
    ("mde", "rankability_rule"),
    ("mde", "versus_n_status"),
    ("cadence_control", "status"),
    ("cadence_control", "description"),
}


def _scientific_seed_config(cfg: dict) -> dict:
    out = json.loads(json.dumps(cfg))
    for parent, key in _SEED_FINGERPRINT_REPORT_ONLY:
        node = out.get(parent)
        if isinstance(node, dict):
            node.pop(key, None)
    return out


def seed_fingerprint(cfg: dict, sens_perm: int) -> str:
    """Identity of the code and the settings that produce one per-seed file.

    A per-seed JSON is reused only when it was produced by exactly this code and
    exactly these settings. Readability is not validity: a cached file written
    before the cadence-control estimands existed parses perfectly and would
    silently publish the old partial control under the new names.
    """
    h = hashlib.sha256()
    # Only scientific computation modules belong here. Report prose in this
    # orchestrator must not invalidate ten minutes of per-seed numerical work.
    # Increment RESULT_SCHEMA when run_seed's scientific logic changes.
    for mod in ("index_corners.py", "features.py", "evaluate.py"):
        h.update((HERE / mod).read_bytes())
    h.update(json.dumps(_scientific_seed_config(cfg), sort_keys=True).encode())
    h.update(str(int(sens_perm)).encode())
    h.update(str(RESULT_SCHEMA).encode())
    return h.hexdigest()[:16]


def stage_seeds(cfg: dict, seeds: list[int], force: bool, workers: int,
                sens_perm: int, log_path: pathlib.Path | None = None
                ) -> dict[int, dict]:
    fp = seed_fingerprint(cfg, sens_perm)
    todo, have = [], {}
    for s in seeds:
        p = PERSEED / f"seed_{s}.json"
        if p.exists() and not force:
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                d = None
            if isinstance(d, dict) and d.get("_fingerprint") == fp \
                    and d.get("result_schema") == RESULT_SCHEMA:
                have[s] = d
                log(f"seed {s}: reusing {p.name}")
                continue
            if d is not None:
                log(f"seed {s}: cached file was produced by different code or "
                    f"settings; recomputing")
        todo.append(s)
    if todo:
        jobs = [(cfg, s, sens_perm, fp, str(log_path) if log_path else None)
                for s in todo]
        if workers > 1 and len(todo) > 1:
            ctx = mp.get_context("spawn")
            with ctx.Pool(processes=min(workers, len(todo))) as pool:
                for r in pool.imap_unordered(run_seed, jobs):
                    have[r["seed"]] = r
                    dump_json(PERSEED / f"seed_{r['seed']}.json", r)
        else:
            for j in jobs:
                r = run_seed(j)
                have[r["seed"]] = r
                dump_json(PERSEED / f"seed_{r['seed']}.json", r)
    return {s: have[s] for s in seeds if s in have}


def load_cached_seeds_for_aggregation(seeds: list[int], cfg: dict | None = None,
                                      sens_perm: int | None = None) -> dict[int, dict]:
    """Load completed seed files only when their science fingerprint is current.

    ``--stage aggregate`` remains reporting-only in the sense that it never
    reruns a seed. It nevertheless must reject a cache made by different
    scientific code or settings: otherwise a later aggregate can silently
    combine an old experiment with new reporting prose. Callers pass the
    current configuration; the optional form remains useful only for legacy
    inspection and does not certify freshness.
    """
    expected_fp = None
    if cfg is not None:
        if sens_perm is None:
            sens_perm = int(cfg.get("sensitivity", {}).get(
                "permutation_replicates", 2000))
        expected_fp = seed_fingerprint(cfg, int(sens_perm))
    out = {}
    for seed in seeds:
        path = PERSEED / f"seed_{seed}.json"
        if not path.exists():
            raise FileNotFoundError(f"missing completed seed result: {path}")
        node = json.loads(path.read_text(encoding="utf-8"))
        if node.get("seed") != seed:
            raise ValueError(f"seed identity mismatch in {path}")
        if node.get("result_schema") != RESULT_SCHEMA:
            raise ValueError(f"result schema mismatch in {path}")
        if expected_fp is not None and node.get("_fingerprint") != expected_fp:
            raise ValueError(
                f"seed fingerprint mismatch in {path}; rerun the seed stage "
                "before aggregation")
        out[seed] = node
        log(f"seed {seed}: aggregation-only reuse of {path.name}")
    return out


# ---------------------------------------------------------------------------
# STAGE 3 -- aggregation across seeds
# ---------------------------------------------------------------------------
def mval_mean(node):
    """Mean of an aggregated leaf, or the leaf itself when it is a raw number."""
    if isinstance(node, dict):
        return node.get("mean")
    if isinstance(node, (int, float)) and not isinstance(node, bool):
        return float(node)
    return None


def _agg_numbers(vals: list) -> dict:
    v = np.asarray([np.nan if x is None else float(x) for x in vals], float)
    ok = v[np.isfinite(v)]
    if not ok.size:
        return {"mean": None, "std": None, "min": None, "max": None,
                "per_seed": [None if not np.isfinite(x) else float(x) for x in v],
                "n_finite": 0, "deterministic": None}
    det = bool(ok.size == v.size and np.all(ok == ok[0]))
    return {
        "mean": float(ok.mean()),
        "std": 0.0 if det else float(ok.std(ddof=0)),
        "min": float(ok.min()), "max": float(ok.max()),
        "per_seed": [None if not np.isfinite(x) else float(x) for x in v],
        "n_finite": int(ok.size),
        "deterministic": det,
    }


def binomial_monte_carlo_interval(probabilities: list[float],
                                  replicates_per_seed: int,
                                  alpha: float = 0.05) -> dict:
    """Exact interval for pooled Bernoulli simulations across independent seeds.

    Each stored probability is a firing count divided by the same configured
    replicate count. The multiplication below therefore recovers integer counts;
    pooling those counts quantifies Monte Carlo error of the finite simulation,
    not uncertainty about physical days or riders.
    """
    probs = np.asarray(probabilities, float)
    probs = probs[np.isfinite(probs)]
    n_each = int(replicates_per_seed)
    if probs.size == 0 or n_each <= 0:
        return {"method": "Clopper-Pearson exact binomial interval",
                "confidence_level": 1.0 - alpha, "successes": 0,
                "trials": 0, "estimate": None, "lo": None, "hi": None}
    successes_per_seed = np.rint(probs * n_each).astype(int)
    if not np.allclose(probs, successes_per_seed / n_each, atol=1e-12, rtol=0):
        raise ValueError("a stored MDE probability is not an integer firing count "
                         "divided by mde.replicates")
    successes = int(successes_per_seed.sum())
    trials = int(probs.size * n_each)
    lo = 0.0 if successes == 0 else float(beta.ppf(
        alpha / 2.0, successes, trials - successes + 1))
    hi = 1.0 if successes == trials else float(beta.ppf(
        1.0 - alpha / 2.0, successes + 1, trials - successes))
    return {
        "method": "Clopper-Pearson exact binomial interval",
        "confidence_level": 1.0 - alpha,
        "successes": successes,
        "trials": trials,
        "estimate": float(successes / trials),
        "lo": lo,
        "hi": hi,
        "scope": ("Monte Carlo uncertainty conditional on the realised corpus "
                  "and simulation design; not experimental uncertainty"),
    }


def agg_tree(trees: list):
    """Recursively merge the per-seed trees.

    numeric leaf  -> {mean, std, min, max, per_seed, deterministic}
    bool/str/None -> the value if identical across seeds, else {"varies": ...}
    list          -> element-wise if same length and numeric, else per-seed list
    """
    trees = [t for t in trees]
    if not trees:
        return None
    first = trees[0]

    if all(isinstance(t, dict) for t in trees):
        keys = []
        for t in trees:
            for k in t:
                if k not in keys:
                    keys.append(k)
        out = {}
        for k in keys:
            sub = [t[k] for t in trees if k in t]
            if len(sub) != len(trees):
                out[k] = {"_partial": True, "n_seeds_present": len(sub),
                          "value": agg_tree(sub)}
            else:
                out[k] = agg_tree(sub)
        return out

    if all(isinstance(t, bool) or t is None for t in trees):
        return first if all(t == first for t in trees) else {
            "varies_across_seeds": True, "per_seed": trees}

    if all(isinstance(t, (int, float)) and not isinstance(t, bool) for t in trees):
        return _agg_numbers(trees)

    if all(isinstance(t, str) for t in trees):
        return first if all(t == first for t in trees) else {
            "varies_across_seeds": True, "per_seed": trees}

    if all(isinstance(t, list) for t in trees):
        n = len(first)
        if all(len(t) == n for t in trees):
            if n == 0:
                return []
            return [agg_tree([t[i] for t in trees]) for i in range(n)]
        return {"varies_across_seeds": True, "per_seed": trees}

    # mixed types (typically a None on some seeds and a number on others)
    if all((t is None) or isinstance(t, (int, float)) for t in trees):
        return _agg_numbers([None if t is None else t for t in trees])
    return {"varies_across_seeds": True, "per_seed": trees}


def hardware() -> dict:
    info = {"platform": platform.platform(), "python": sys.version.split()[0],
            "machine": platform.machine(), "processor": platform.processor()}
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.lower().startswith("model name"):
                    info["cpu"] = line.split(":", 1)[1].strip()
                    break
    except Exception:
        pass
    try:
        info["cpu_count"] = int(os.cpu_count() or 0)
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal"):
                    info["ram_gb"] = round(int(line.split()[1]) / 1048576, 1)
                    break
    except Exception:
        pass
    info["gpu"] = "none used (CPU-only pipeline)"
    try:
        import importlib.metadata as md
        info["packages"] = {d.metadata["Name"]: d.version
                            for d in md.distributions()
                            if d.metadata.get("Name")}
    except Exception:
        pass
    return info


def build_aggregate(cfg: dict, desc: dict, indexing: dict,
                    per_seed: dict[int, dict], wall_s: float,
                    sens_perm: int) -> dict:
    seeds = sorted(per_seed)
    trees = [per_seed[s] for s in seeds]
    A = agg_tree(trees)

    def g(path, default=None):
        cur = A
        for p in path.split("."):
            if not isinstance(cur, dict) or p not in cur:
                return default
            cur = cur[p]
        return cur

    def ci_of(node):
        """fit_detector stores intervals as a two-element list."""
        if not isinstance(node, list) or len(node) != 2:
            return None
        return {"lo": node[0], "hi": node[1]}

    corpus = dict(desc["corpus"])
    corpus["episodes"] = {
        "by_session": g("corpus_episodes.navarra.by_session"),
        "by_session_circuitB": g("corpus_episodes.talavera.by_session"),
        "by_day": g("corpus_episodes.navarra.by_day"),
        "indexed_by_day": g("corpus_episodes.navarra.indexed_by_day"),
        "unindexed_by_day": g("corpus_episodes.navarra.unindexed_by_day"),
        "per_corner_per_day": g("corpus_episodes.navarra.per_corner_per_day"),
        "by_corner": g("corpus_episodes.navarra.per_corner_per_day"),
        "total_navarra": g("corpus_episodes.navarra.total"),
        "total_circuitB": g("corpus_episodes.talavera.total"),
        "note": ("Episode counts are deterministic: episode extraction and "
                 "corner indexing involve no RNG. `by_corner` is an alias of "
                 "`per_corner_per_day` kept because paper.tex cites both "
                 "spellings. Corner key -1 collects episodes that received no "
                 "corner identity; they stay in the detector and are excluded "
                 "from the contrast."),
    }

    det_nom = g("detector_nominal", {})
    base = g("detector_baselines", {})

    def detector_block(node: dict) -> dict:
        node = node if isinstance(node, dict) else {}
        return {
            "auc": node.get("AUC"),
            "auc_ci95": ci_of(node.get("AUC_ci95")),
            "balanced_accuracy": node.get("balanced_accuracy"),
            "balanced_accuracy_ci95": ci_of(node.get("balanced_accuracy_ci95")),
            "brier": node.get("brier"),
            "brier_ci95": ci_of(node.get("brier_ci95")),
            "delta_auc_vs_nominal": node.get("delta_AUC_vs_nominal"),
            "n_episodes": node.get("n_episodes"),
            "n_episodes_positive": node.get("n_episodes_positive"),
            "n_groups": node.get("n_groups"),
            "C_per_fold": node.get("C_per_fold"),
            "threshold_per_fold": node.get("threshold_per_fold"),
            "threshold_rule": node.get("threshold_rule"),
            "p_ref_bar_per_fold": node.get("p_ref_bar_per_fold"),
            "p_ref_rule": node.get("p_ref_rule"),
            "reliability": node.get("reliability"),
            "status": node.get("status"),
            "estimand": node.get("estimand"),
        }

    primary = detector_block(det_nom)
    primary.update({
        "fold_unit": det_nom.get("fold_unit"),
        "reading": det_nom.get("reading"),
        "KEY_NOTE": (
            "The fold unit is the BOOT SEGMENT, as frozen, not the "
            "session: day (a) contributes one session only, so session-level "
            "folds produce no pooled out-of-fold AUC at all. See "
            "detector.leave_one_session_out. The key is published under the "
            "unambiguous name leave_one_boot_segment_out; `loso` is retained "
            "as an alias of the same object because earlier revisions of the "
            "manuscript and of make_numbers.py cite that spelling, and it is "
            "ambiguous enough that the name alone invited the "
            "leave-one-SESSION-out reading it never had."),
    })

    controls = g("detector_cadence_controls", {}) or {}
    cadence_controls = {}
    for mode in ("grid_only", "roll_rate_matched", "resegmented", "combined"):
        blk = detector_block(controls.get(mode, {}))
        blk["estimand"] = cfg["cadence_control"]["variants"][mode]
        blk["corpus"] = ("FIXED nominal episode corpus"
                         if mode in ("grid_only", "roll_rate_matched")
                         else "CHANGED corpus: episodes re-extracted on the "
                              "cadence-matched roll trace")
        blk["roll_rate_source"] = (
            "native day-(b) update stream (UNCHANGED)"
            if mode in ("grid_only", "resegmented")
            else "synthetic decimated update stream")
        cadence_controls[mode] = blk
    cadence_controls["READING"] = (
        "Four estimands, reported together and never substituted for one "
        "another. grid_only and roll_rate_matched hold the episode corpus "
        "fixed, so episode boundaries and duration_s come from each day's own "
        "native cadence in both arms by construction and cannot move; they "
        "bound the roll-VALUE part of the confound only. resegmented and "
        "combined re-run lap estimation, the reference template, phase "
        "alignment and the episode gate ON the cadence-matched trace, so the "
        "episode corpus itself changes and duration_s is free to move; those "
        "are the estimands that address the segmentation part. The episode "
        "counts and the one-to-one matching of the changed-corpus arms are in "
        "cadence_control.episode_matching, and which feature actually ceased "
        "to be bit-identical under each arm is in "
        "cadence_control.feature_changes. Read those two blocks before "
        "reading any delta_auc_vs_nominal.")

    detector = {
        "leave_one_boot_segment_out": primary,
        "loso": primary,
        "leave_one_session_out": g("detector_true_loso"),
        "cadence_controls": cadence_controls,
        "cadence_matched": cadence_controls["grid_only"],
        "baselines": base,
        "baselines_cadence_controls": g("detector_baselines_cadence_controls"),
        "baselines_cadence_matched": g("detector_baselines_cadence_matched"),
        "ablation": g("ablation"),
        "ablation_cadence_controls": g("ablation_cadence_controls"),
        "ablation_cadence_matched": g("ablation_cadence_matched"),
        "reliability": det_nom.get("reliability"),
        "per_corner_evidence": g("per_corner_evidence"),
        "cadence_control": g("cadence_control"),
        "control": {
            "pseudo_day_navarra_b": g("detector_control_pseudo_day"),
            "circuitB_same_day_pair": g("detector_control_circuitB"),
        },
    }

    con = g("contrast_navarra", {})
    con_cm = g("contrast_navarra_cadence_matched", {})
    ctrl_arch = g("contrast_control_pseudo_day", {})
    ctrl_rand = g("contrast_control_pseudo_day_random", {})
    ctrl_tal = g("contrast_control_circuitB", {})

    primary_ctrl, primary_name = ctrl_arch, "pseudo_day_navarra_b_archive_split"
    if not isinstance(ctrl_arch, dict) or ctrl_arch.get("H") is None:
        primary_ctrl, primary_name = ctrl_tal, "circuitB_same_day_pair"

    c1 = c1_gate(indexing)
    d1_failed = c1.get("gate_passed_navarra") is False
    d1_flag = {
        "design": "D1, corner-matched contrast",
        "preregistration_status": (
            "EXPLORATORY, GATE FAILED" if d1_failed else "as frozen"),
        "corner_identity_gate_passed": not d1_failed,
        "c1_recovery_rate": c1["per_circuit"].get("navarra", {}).get("recovery_rate"),
        "c1_lap_sequence_monotonicity":
            c1["per_circuit"].get("navarra", {}).get("lap_sequence_monotonicity"),
        "warning": (
            "Corner identity FAILED its frozen C1 validation gate at "
            "Navarra (template recovery and lap-sequence monotonicity both "
            "below the frozen thresholds). Under the frozen analysis plan "
            "this removes D1 from the confirmatory set: everything in this "
            "block is EXPLORATORY, is published because the corner ranking is "
            "an exploratory descriptive quantity, and may NOT be read as a "
            "confirmatory result. The core reported result is the D2 detector "
            "with its baselines, plus the D3 controls."
            if d1_failed else
            "Corner identity met its frozen C1 gate."),
    }

    contrast = {
        "PREREGISTRATION_STATUS": d1_flag,
        "navarra": {
            "PREREGISTRATION_STATUS": d1_flag,
            "H": con.get("H"),
            "H_inference_status": con.get("H_inference_status"),
            "H_reference_episode_shuffle": con.get(
                "H_reference_episode_shuffle"),
            "H_reference_segment_shuffle": con.get(
                "H_reference_segment_shuffle"),
            "S_k": con.get("S_k"),
            "S_k_ci95": con.get("S_k_ci95"),
            "D_k": con.get("D_k"),
            "orientation": con.get("orientation"),
            "S_median": con.get("S_median"),
            "D_median": con.get("D_median"),
            "ranking_desc": con.get("ranking_desc"),
            "top2_corners": con.get("top2_corners"),
            "n_corners_evaluable": con.get("n_corners_evaluable"),
            "n_corners_template": con.get("n_corners_template"),
            "per_corner_counts": con.get("per_corner_counts"),
            "index": con.get("index"),
            "status": con.get("status"),
            "interpretation": (
                "S_k is the standardised day-(a) minus day-(b) contrast of the "
                "primary index within corner k, as implemented in "
                "evaluate.corner_contrast: difference of means over the pooled "
                "within-corner standard deviation, which is the form frozen in "
                "config.contrast.standardisation. D_k = -S_k is the ORIENTED "
                "score: a larger D_k means less peak roll on the declared damp "
                "day, which is the direction the physical hypothesis predicts. "
                "H is the mean of the two largest D_k minus the median D_k. The "
                "two top-ranked corners are published as a falsifiable "
                "prediction, NOT as an identified damp pair, and H carries no "
                "p-value because the day label is constant within a segment and "
                "within a day."),
        },
        "navarra_cadence_matched": {
            "H": con_cm.get("H"),
            "H_reference_episode_shuffle": con_cm.get(
                "H_reference_episode_shuffle"),
            "H_reference_segment_shuffle": con_cm.get(
                "H_reference_segment_shuffle"),
            "S_k": con_cm.get("S_k"),
            "D_k": con_cm.get("D_k"),
            "top2_corners": con_cm.get("top2_corners"),
            "n_corners_evaluable": con_cm.get("n_corners_evaluable"),
            "status": con_cm.get("status"),
        },
        "navarra_cadence_controls": g("contrast_navarra_cadence_controls"),
        "control": {
            "PREREGISTRATION_STATUS": d1_flag,
            "H": primary_ctrl.get("H") if isinstance(primary_ctrl, dict) else None,
            "H_reference_episode_shuffle": (
                primary_ctrl.get("H_reference_episode_shuffle")
                if isinstance(primary_ctrl, dict) else None),
            "H_reference_segment_shuffle": (
                primary_ctrl.get("H_reference_segment_shuffle")
                if isinstance(primary_ctrl, dict) else None),
            "source": primary_name,
            "pseudo_day_navarra_b_archive_split": ctrl_arch,
            "pseudo_day_navarra_b_random_split": ctrl_rand,
            "circuitB_same_day_pair": ctrl_tal,
            "note": ("contrast.control.H carries the control that is actually "
                     "evaluable on this corpus; `source` names which one. Both "
                     "the frozen second-circuit control and the "
                     "pseudo-day substitute are reported in full underneath, "
                     "whatever each of them does. READ THE CORNER COUNTS "
                     "BEFORE COMPARING THE H VALUES: H is the mean of the two "
                     "largest D_k minus the MEDIAN D_k, so its reference "
                     "distribution depends on how many corners enter the "
                     "ranking. The Navarra contrast is formed over "
                     "n_corners_evaluable corners and each control over its "
                     "own number, which is not the same; each H is therefore "
                     "read against its own reference distributions, and none "
                     "of those fractions is a p-value."),
        },
        "rank_criterion": g("rank_criterion"),
    }
    exact_p = contrast["rank_criterion"].get("exact_p_at_n_corners_evaluable") \
        if isinstance(contrast["rank_criterion"], dict) else None
    if isinstance(contrast["rank_criterion"], dict):
        contrast["rank_criterion"]["exact_p"] = exact_p

    # Structural ceiling on the power of the rank criterion.
    #
    # minimum_detectable_effect draws its two affected corners from every corner
    # populated on both days, but a corner whose day-(a) pool holds fewer than
    # two episodes has no within-corner variance and is dropped from S before
    # the ranking is formed. Such a corner can therefore never appear in the top
    # three, and whenever the draw picks one the criterion cannot fire at any
    # effect size. The resulting ceiling is a property of the realised corpus,
    # not of the effect being looked for, and it is reported rather than
    # engineered away.
    pcd = g("corpus_episodes.navarra.per_corner_per_day", {}) or {}
    n_pair, n_usable = 0, 0
    for k, node in pcd.items():
        if k == "-1" or not isinstance(node, dict):
            continue
        na = mval_mean(node.get("a"))
        nb = mval_mean(node.get("b"))
        if na is None or nb is None or na < 1 or nb < 1:
            continue
        n_pair += 1
        if na >= 2 and nb >= 2:
            n_usable += 1

    def _c2(n):
        return n * (n - 1) / 2.0 if n and n >= 2 else 0.0
    ceiling = (_c2(n_usable) / _c2(n_pair)) if _c2(n_pair) > 0 else None

    mde_node = g("mde", {})
    curve = mde_node.get("power_curve")
    max_power = None
    max_power_mc = None
    if isinstance(curve, list) and curve:
        max_power = curve[-1].get("power")
        if not isinstance(max_power, dict):
            raise ValueError("aggregated MDE power must contain per-seed estimates")
        max_power_mc = binomial_monte_carlo_interval(
            max_power.get("per_seed", []), cfg["mde"]["replicates"])
    # The per-seed MDE result already records whether the interval half fired.
    # Preserve it in the aggregate beside complete and rank-only power; dropping
    # it made a genuine, reported equality at the largest delta uncheckable.
    rank_only_curve = [
        {"delta_deg": c.get("delta_deg"),
         "rank_only_power": c.get("rank_only_power"),
         "interval_condition_power": c.get("interval_condition_power")}
        for c in (curve if isinstance(curve, list) else [])]

    versus_n = g("mde_versus_n")
    if isinstance(versus_n, list):
        for row in versus_n:
            power = row.get("power_at_max_delta") if isinstance(row, dict) else None
            if isinstance(power, dict):
                row["power_at_max_delta_monte_carlo_interval"] = (
                    binomial_monte_carlo_interval(
                        power.get("per_seed", []), cfg["mde"]["replicates"]))
    d80 = mde_node.get("mde_standardised")
    attained = isinstance(d80, dict) and d80.get("n_finite", 0) > 0
    mde = {
        "rank_criterion": {
            "delta80": (d80 if attained else None),
            "delta80_status": ("ok" if attained else "not attained on the "
                               "frozen grid"),
            "delta80_reason": (None if attained else (
                "the rank criterion never reaches power 0.8 anywhere on the "
                "frozen delta grid, whose largest entry is "
                f"{cfg['mde']['delta_grid_deg'][-1]:g} deg. With the realised "
                "day-(a) episode counts per corner the criterion is not "
                "attainable at any effect size on that grid; the power at the "
                "largest grid point is reported as "
                "mde.rank_criterion.power_at_max_delta.")),
            "delta80_deg": mde_node.get("mde_deg"),
            "power_at_max_delta": max_power,
            "power_at_max_delta_monte_carlo_interval": max_power_mc,
            "max_delta_deg": float(cfg["mde"]["delta_grid_deg"][-1]),
            "power_target": cfg["mde"]["power"],
            "power_curve": curve,
            "reference_sd_deg": mde_node.get("reference_sd_deg"),
            "episodes_per_corner_day_a": mde_node.get("episodes_per_corner_day_a"),
            "episodes_per_corner_day_b": mde_node.get("episodes_per_corner_day_b"),
            "n_corners": mde_node.get("n_corners"),
            "criterion": mde_node.get("criterion"),
            "replicates": cfg["mde"]["replicates"],
            "status": mde_node.get("status"),
            "rank_only_power_curve": rank_only_curve,
            "bootstrap_replicates_per_simulation":
                cfg["mde"]["bootstrap_replicates_per_simulation"],
            "criterion_note": (
                "power is the power of the COMPLETE criterion: both target "
                "corners in the top three AND each target's cluster-bootstrap "
                "interval excluding the median contrast of the remaining "
                "corners. rank_only_power is the weaker rank-only version, "
                "reported so the two can be told apart; it is always the "
                "larger of the two and it is NOT the frozen "
                "criterion."),
            "power_ceiling": ceiling,
            "power_ceiling_derivation": {
                "n_corners_populated_both_days": n_pair,
                "n_corners_with_at_least_two_episodes_on_both_days": n_usable,
                "formula": "C(n_usable, 2) / C(n_pair, 2)",
                "scope": ("upper bound on the true conditional firing "
                          "probability, not on a finite Monte Carlo estimate"),
                "why": ("the two affected corners are drawn from every corner "
                        "populated on both days, but a corner whose day-(a) "
                        "pool holds a single episode has no within-corner "
                        "information, is dropped before the ranking is formed "
                        "and can never enter the top three; the criterion is "
                        "then unfireable at any effect size. Raising the "
                        "episodes per corner does not lift this probability "
                        "bound, because the resampling draws from the realised "
                        "pool and evaluate.minimum_detectable_effect requires "
                        "two DISTINCT episodes per day before a corner may be "
                        "ranked: a duplicated segment copies a value instead "
                        "of adding one. A finite Monte Carlo estimate can lie "
                        "above the bound by simulation error, so every reported "
                        "estimate carries an exact binomial interval and is "
                        "never truncated to the bound."),
            },
        },
        "versus_n": versus_n,
        "versus_n_note": (
            "The grid is written in episodes per corner but the resampling "
            "unit is the boot segment, so a larger scenario is produced by "
            "drawing corpus_scale_factor times as many segments from the SAME "
            "realised pool. Each row reports the factor applied and the day-(a) "
            "count actually attained. This adds sampling, not independent "
            "riding: it answers what the criterion would do with more episodes "
            "of the kind already recorded, and it cannot answer what more "
            "riding days would do. It is therefore NOT prospective campaign "
            "sizing and must not be read as one. The same structural ceiling "
            "bounds each row's true conditional firing probability, because a "
            "corner needs two distinct episodes per day before it may be ranked "
            "and duplication supplies none. Finite Monte Carlo estimates are "
            "not themselves bounded estimates: they may cross the probability "
            "ceiling by simulation error, so each row includes a pooled exact "
            "binomial interval and no estimate is clipped."),
        "note": ("delta80 is expressed in units of the day-(b) pooled standard "
                 "deviation of the primary index; delta80_deg is the same "
                 "quantity in degrees of roll. Both are statements about the "
                 "design and the realised corpus, not about the surface."),
    }

    not_eval = []
    seen = set()
    for t in trees:
        for e in t.get("not_evaluable", []):
            k = e.get("what")
            if k not in seen:
                seen.add(k)
                not_eval.append(e)
    if not attained:
        not_eval.append({
            "what": "mde.rank_criterion.delta80",
            "reason": mde["rank_criterion"]["delta80_reason"]})
    if d1_failed:
        not_eval.append({
            "what": "D1, the corner-matched contrast, as a CONFIRMATORY result",
            "reason": d1_flag["warning"],
            "status": "demoted to exploratory by the frozen analysis plan; "
                      "computed and published in full, not promoted"})
    for name, node in (("contrast.navarra", con),
                       ("contrast.control.circuitB_same_day_pair", ctrl_tal),
                       ("contrast.control.pseudo_day_navarra_b_archive_split",
                        ctrl_arch)):
        if isinstance(node, dict) and node.get("status") == "not evaluable":
            not_eval.append({"what": name, "reason": node.get("reason")})

    headline = [
        "detector.leave_one_boot_segment_out.auc",
        "detector.leave_one_boot_segment_out.balanced_accuracy",
        "detector.leave_one_boot_segment_out.brier",
        "detector.cadence_controls.grid_only.auc",
        "detector.cadence_controls.roll_rate_matched.auc",
        "detector.cadence_controls.resegmented.auc",
        "detector.cadence_controls.combined.auc",
        "detector.baselines.missingness_only.AUC",
        "detector.baselines.best_single_feature_threshold.AUC",
        "detector.baselines.permuted_features.AUC_mean",
        "detector.baselines.permuted_day_labels_by_segment.AUC_mean",
        "detector.baselines_cadence_controls.resegmented.missingness_only.AUC",
        "detector.baselines_cadence_controls.combined.missingness_only.AUC",
        "detector.ablation.single_feature_auc.duration_s",
        "detector.ablation.leave_one_feature_out.duration_s.AUC_without",
        "detector.ablation_cadence_controls.resegmented.single_feature_auc.duration_s",
        "detector.ablation_cadence_controls.resegmented.leave_one_feature_out.duration_s.AUC_without",
        "detector.ablation_cadence_controls.combined.single_feature_auc.duration_s",
        "detector.control.pseudo_day_navarra_b.AUC",
        "detector.control.circuitB_same_day_pair.AUC",
        "contrast.navarra.H",
        "contrast.navarra.H_reference_segment_shuffle.exceedance_fraction",
        "contrast.control.H",
        "mde.rank_criterion.power_at_max_delta",
    ]
    indexing_block = {"c1": c1, "per_circuit_detail": indexing}
    cadence_control = g("cadence_control", {}) or {}
    if isinstance(cadence_control, dict):
        cadence_control = dict(cadence_control)
        cadence_control["ESTIMANDS"] = {
            "fixed_corpus_grid_only": (
                "grid_only: nominal episodes, matched roll grid for "
                "grid-derived features, NATIVE roll updates for both roll-rate "
                "features. Partial by construction."),
            "fixed_corpus_matched_update_flow": (
                "roll_rate_matched: nominal episodes, matched roll grid AND "
                "both roll-rate features recomputed from the synthetic "
                "decimated update stream."),
            "changed_corpus_resegmentation": (
                "resegmented: the matched roll trace enters lap estimation, "
                "the reference template, phase alignment and the episode gate, "
                "so the episode corpus itself changes; native roll updates are "
                "retained so this arm isolates segmentation."),
            "combined": (
                "combined: the resegmented corpus with roll rates also taken "
                "from the synthetic update stream."),
        }
    root = {"corpus": corpus, "channels": desc["channels"],
            "envelope": desc["envelope"], "detector": detector,
            "contrast": contrast, "mde": mde, "indexing": indexing_block,
            "cadence_control": cadence_control}

    def fetch(path):
        cur = root
        for p in path.split("."):
            if not isinstance(cur, dict) or p not in cur:
                return None
            cur = cur[p]
        return cur

    determinism = {"deterministic_across_seeds": [], "stochastic_across_seeds": [],
                   "unavailable": []}
    for p in headline:
        node = fetch(p)
        if isinstance(node, dict) and "deterministic" in node:
            (determinism["deterministic_across_seeds"] if node["deterministic"]
             else determinism["stochastic_across_seeds"]).append(p)
        else:
            determinism["unavailable"].append(p)
    determinism["note"] = (
        "A quantity is listed as deterministic when its five per-seed values "
        "are bit-identical, which is the case for every point estimate that "
        "does not touch an RNG: the detector's pooled out-of-fold AUC, "
        "balanced accuracy and Brier score, the ablation AUCs, all episode and "
        "corner counts, all S_k, H and the whole descriptive block. Their std "
        "is reported as exactly 0.0 and is not a measurement of anything. The "
        "seeds move the cluster-bootstrap interval bounds, the permutation "
        "p-values, the cadence-matched decimation, the random pseudo-day split "
        "and the MDE resampling, and those are the entries listed as "
        "stochastic.")

    return {
        "meta": {
            "experiment_name": cfg["experiment_name"],
            "paper_slug": cfg["paper_slug"],
            "target_venue": cfg["target_venue"],
            "generated_on": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "seeds": seeds,
            "bootstrap_replicates": cfg["bootstrap_replicates"],
            "permutation_replicates": cfg["permutation_replicates"],
            "mde_replicates": cfg["mde"]["replicates"],
            "wall_clock_seconds": float(wall_s),
            "wall_clock_note": ("wall_clock_seconds times THIS invocation; when "
                                "the per-seed caches are reused it is near "
                                "zero. The cost of the analysis itself is "
                                "seed_stage_cpu_seconds_total, and its elapsed "
                                "time when the five seeds run in parallel is "
                                "seed_stage_wall_clock_seconds_parallel."),
            "per_seed_runtime_seconds": {str(s): per_seed[s].get("runtime_seconds")
                                         for s in seeds},
            "seed_stage_cpu_seconds_total": float(sum(
                per_seed[s].get("runtime_seconds") or 0.0 for s in seeds)),
            "seed_stage_wall_clock_seconds_parallel": float(max(
                [per_seed[s].get("runtime_seconds") or 0.0 for s in seeds]
                or [0.0])),
            "hardware": hardware(),
            "preregistration": cfg["preregistration"],
            "replicate_reductions": {
                "headline": "none; every headline statistic uses the configured "
                            "replicate counts",
                "sensitivity_grid": {
                    "permutation_replicates": sens_perm,
                    "bootstrap_replicates": 0,
                    "configured": [cfg["permutation_replicates"],
                                   cfg["bootstrap_replicates"]],
                    "why": "secondary sweep, 27 cells per seed, no interval "
                           "from it is reported"},
                "nested_refits_in_baselines_and_ablation": {
                    "bootstrap_replicates": 0,
                    "why": "point estimates only are reported from those "
                           "refits; the missingness-pattern baseline is "
                           "recomputed separately with the full bootstrap"},
            },
        },
        "corpus": corpus,
        "channels": desc["channels"],
        "envelope": desc["envelope"],
        "indexing": indexing_block,
        "corner_indexing": indexing,
        "cadence_control": cadence_control,
        "detector": detector,
        "contrast": contrast,
        "mde": mde,
        "sensitivity": g("sensitivity"),
        "determinism": determinism,
        "not_evaluable": not_eval,
        "what_this_does_not_establish": [
            "It does not establish that a damp surface was detected. One damp "
            "day exists in the corpus, so day and surface are the same factor "
            "and every detector score is a measurement of day discrimination.",
            "It does not identify which corners were damp. The rider's "
            "declaration names two damp corners but no corner indices, and none "
            "appear anywhere in the deposit. The frozen primary rank "
            "criterion is therefore not evaluable and is published as such.",
            "It does not establish that the detector's separation is a property "
            "of the ride or of the logger. The missingness-pattern baseline and "
            "four cadence transformations test sensitivity to specified "
            "acquisition features; they do not decompose the score or identify "
            "a causal contribution. Read them before reading the headline.",
            "It does not establish corner identity. The frozen C1 "
            "indexing gate is reported per circuit in indexing.c1; on this "
            "corpus it FAILS at both circuits, which by the frozen "
            "analysis plan removes the corner-matched contrast from the "
            "confirmatory set. Every quantity downstream of corner identity -- "
            "S_k, H, the control H, the per-corner evidence and the MDE -- "
            "inherits that failure and is exploratory.",
            "It does not settle the cadence confound with any single control. "
            "Four estimands are reported side by side in "
            "detector.cadence_controls and none of them replaces the others. "
            "grid_only and roll_rate_matched hold the episode corpus fixed, so "
            "episode boundaries and duration_s are bit-identical between their "
            "two arms BY CONSTRUCTION and their agreement with the nominal fit "
            "is not evidence about segmentation. resegmented and combined "
            "re-run the whole indexing pass on the cadence-matched trace, so "
            "the corpus itself changes: read their episode counts and their "
            "one-to-one matching in detector.cadence_control.episode_matching "
            "before reading their AUC, because an AUC computed over a "
            "different corpus is not the same number as the nominal one. What "
            "each control actually moved is in "
            "detector.cadence_control.feature_changes, reported as bit-level "
            "equality counts per feature.",
            "It does not show that the detector responds to anything "
            "localised. The pooled out-of-fold model score separates the two "
            "days perfectly INSIDE every corner that carries episodes on both "
            "days; see detector.per_corner_evidence. Evidence spread evenly "
            "over corners is evidence of a day effect, not of a surface patch.",
            "It does not recover braking demand above the censoring level. "
            "Pressure is right-censored at the day-(a) maximum in every "
            "session and no estimation under censoring is attempted here.",
        ],
    }


# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(HERE / "config.json"))
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--force", action="store_true",
                    help="ignore every cache except the resampled-boot cache")
    ap.add_argument("--force-indexing", action="store_true")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--stage", choices=["descriptive", "indexing", "seeds",
                                        "aggregate", "all"], default="all")
    ap.add_argument("--no-figures", action="store_true",
                    help="do not regenerate manuscript figures after aggregation")
    a = ap.parse_args()

    cfg = ic.load_config(pathlib.Path(a.config))
    seeds = a.seeds if a.seeds else list(cfg["seeds"])
    sens_perm = int(cfg.get("sensitivity", {}).get("permutation_replicates", 2000))
    RESULTS.mkdir(parents=True, exist_ok=True)
    PERSEED.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    log_path = LOGS / f"run_{time.strftime('%Y%m%dT%H%M%S')}.log"
    set_log_file(log_path)
    log(f"run_all: seeds={seeds} workers={a.workers} stage={a.stage}")
    log(f"run_all: logging to {log_path.relative_to(HERE)}")
    desc = stage_descriptive(cfg, force=a.force)
    if a.stage == "descriptive":
        return 0
    indexing = stage_indexing(cfg, force=a.force or a.force_indexing)
    if a.stage == "indexing":
        return 0
    if a.stage == "aggregate":
        per_seed = load_cached_seeds_for_aggregation(seeds, cfg=cfg,
                                                      sens_perm=sens_perm)
    else:
        per_seed = stage_seeds(cfg, seeds, a.force, a.workers, sens_perm, log_path)
    if a.stage == "seeds":
        return 0
    if not per_seed:
        log("no per-seed results available; nothing to aggregate")
        return 1
    agg = build_aggregate(cfg, desc, indexing, per_seed, time.time() - t0,
                          sens_perm)
    dump_json(RESULTS / "aggregated_results.json", agg)
    log(f"wrote results/aggregated_results.json in "
        f"{(time.time() - t0) / 60:.1f} min wall clock")
    log("round-3 audits: regenerating physical-scale and cadence evidence")
    audit = r3.run(cfg, seeds, log=lambda msg: log(msg))
    dump_json(RESULTS / "round3_audits.json", audit)
    log("wrote results/round3_audits.json")
    log("round-4 audits: declared post-hoc sensitivities")
    audit4 = r4.run(cfg, seeds, log=lambda msg: log(msg))
    dump_json(RESULTS / "round4_audits.json", audit4)
    log("wrote results/round4_audits.json")
    log("revision R1 audits: counts, exact relabelling, paired folds, "
        "missingness mechanisms, staleness, brake, wheel delay, indexing")
    import revision_r1_audits as rv
    rv.main()
    log("revision R2 audits: logged-cadence subset, brake fractions, clock correction")
    subprocess.run([sys.executable, str(HERE / "revision_r2_audits.py")], cwd=HERE, check=True)
    if not a.no_figures:
        log("figures: regenerating all manuscript figures")
        # --ledger draws the whole set twice and records both rounds in
        # results/figure_hashes.json. Regenerating the figures without
        # rewriting the ledger is what left the recorded fingerprints behind
        # the bytes on disk the last time the aggregate was rebuilt.
        cp = subprocess.run(
            [sys.executable, str(HERE / "generate_figures.py"), "--ledger"],
            cwd=HERE,
            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        for line in cp.stdout.splitlines():
            log(f"figures: {line}")
        if cp.returncode:
            log(f"figures: generation failed with exit code {cp.returncode}")
            return cp.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
