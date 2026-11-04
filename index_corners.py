#!/usr/bin/env python3
"""index_corners.py -- corner episodes and corner identity without GPS.

The corpus has no usable trajectory: adu_gps_lon_2d is out of range in every
Navarra session, adu_gps_speed is garbage, the lap counter is dead and
utc_unix = 0, so there is no wall clock either. What survives is the roll-angle
channel and the fact that a circuit is periodic. Corner identity is therefore
recovered from the signal itself:

  1. Riding stretches. Contiguous spans with speed_rear_raw_kmh above a floor,
     merged across gaps shorter than merge_gap_s, always INSIDE one boot_id.
     boot_id is the continuity segment; ts is never differenced across files.
  2. Lap period. Autocorrelation of the roll angle over the longest riding
     stretch of each boot segment, searched in a per-circuit band. The circuit
     lap period is the median over the boot segments whose peak clears
     min_acf_peak.
  3. Template. The boot segment with the strongest autocorrelation supplies the
     reference lap: one lap window whose corner episodes, with their sign and
     their phase inside the lap, define the corner alphabet. N_c is the number
     of episodes in that reference lap.
  4. Alignment. Every riding stretch is cut into laps by cross-correlating its
     roll trace against the reference lap; each episode then takes the identity
     of the template episode nearest in lap phase, provided the roll signs agree
     and the phase error is inside phase_tolerance_fraction of a lap.
  5. Gate C1. Template recovery rate (share of episodes that receive an
     identity), sequence monotonicity (share of laps whose assigned identities
     are a cyclically increasing subsequence of the template) and an independent
     geometric check: how much tighter the ECU latitude is inside a corner than
     across the lap. Latitude is a CHECK, never a feature.

Run standalone for the gate only:
    python index_corners.py
"""
from __future__ import annotations

import json
import os
import pathlib
import sys

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent

SAMPLE_COLUMNS = [
    "boot_id", "ts", "bike_lean_angle", "speed_front_raw_kmh",
    "speed_rear_raw_kmh", "tps", "brake_front", "bike_vert_acc", "rpm",
    "gear", "adu_gps_lat_2d",
]


# ---------------------------------------------------------------------------
# configuration and paths
# ---------------------------------------------------------------------------
def load_config(path: pathlib.Path | None = None) -> dict:
    p = path or (HERE / "config.json")
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def datasets_root(cfg: dict) -> pathlib.Path:
    env = os.environ.get(cfg["paths"].get("datasets_root_env_override", ""), "")
    if env:
        return pathlib.Path(env).expanduser().resolve()
    return (HERE / cfg["paths"]["datasets_root"]).resolve()


def cache_dir(cfg: dict) -> pathlib.Path:
    d = HERE / cfg["paths"]["cache"]
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------------------
# loading and resampling
# ---------------------------------------------------------------------------
def load_session(cfg: dict, slug: str) -> pd.DataFrame:
    """Full reconstructed state, one row per log line."""
    path = datasets_root(cfg) / slug / "samples.csv.gz"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Set {cfg['paths']['datasets_root_env_override']} "
            "to the directory holding the telemetry sessions, or fetch the "
            "deposits cited in README.md.")
    df = pd.read_csv(path, usecols=lambda c: c in SAMPLE_COLUMNS)
    for c in SAMPLE_COLUMNS:
        if c not in df.columns:
            df[c] = np.nan
    return df


def load_lean_updates(cfg: dict, slug: str) -> pd.DataFrame:
    """Roll-angle updates, delta origin only where the column exists.

    The Talavera exports carry no `origin` column; there every update is taken
    as a delta and that is declared in the results.
    """
    path = datasets_root(cfg) / slug / "updates.csv.gz"
    u = pd.read_csv(path)
    u = u[u["channel"] == "bike_lean_angle"]
    if "origin" in u.columns:
        u = u[u["origin"] == "delta"]
    return u[["boot_id", "ts", "value"]].astype(
        {"boot_id": "int64", "ts": "float64", "value": "float64"})


def resample_boot(g: pd.DataFrame, hz: float) -> dict[str, np.ndarray]:
    """Uniform grid inside ONE boot segment. Never across segments."""
    g = g.sort_values("ts")
    t = g["ts"].to_numpy(float)
    if t.size < 2 or (t[-1] - t[0]) < 1.0:
        return {}
    grid = np.arange(t[0], t[-1], 1.0 / hz)
    out = {"ts": grid}
    for c in SAMPLE_COLUMNS:
        if c in ("boot_id", "ts"):
            continue
        v = g[c].to_numpy(float)
        if np.all(np.isnan(v)):
            out[c] = np.full(grid.shape, np.nan)
        else:
            ok = ~np.isnan(v)
            out[c] = np.interp(grid, t[ok], v[ok])
    return out


def session_boots(cfg: dict, slug: str, min_seconds: float = 60.0
                  ) -> dict[int, dict[str, np.ndarray]]:
    """Resampled arrays per boot segment, cached on disk."""
    hz = float(cfg["resample_hz"])
    cpath = cache_dir(cfg) / f"{slug}_boots_{hz:g}hz.npz"
    if cpath.exists():
        z = np.load(cpath, allow_pickle=False)
        boots: dict[int, dict[str, np.ndarray]] = {}
        for key in z.files:
            bid, ch = key.split("|", 1)
            boots.setdefault(int(bid), {})[ch] = z[key]
        return boots
    df = load_session(cfg, slug)
    boots = {}
    flat = {}
    for bid, g in df.groupby("boot_id"):
        if len(g) < 10:
            continue
        r = resample_boot(g, hz)
        if not r or (r["ts"][-1] - r["ts"][0]) < min_seconds:
            continue
        boots[int(bid)] = r
        for ch, arr in r.items():
            flat[f"{bid}|{ch}"] = arr.astype(np.float32)
    np.savez_compressed(cpath, **flat)
    return boots


# ---------------------------------------------------------------------------
# riding stretches, lap period, template
# ---------------------------------------------------------------------------
def riding_stretches(ts: np.ndarray, v: np.ndarray, floor_kmh: float,
                     merge_gap_s: float) -> list[tuple[int, int]]:
    m = np.nan_to_num(v, nan=0.0) > floor_kmh
    if not m.any():
        return []
    d = np.diff(m.astype(np.int8))
    st = list(np.flatnonzero(d == 1) + 1)
    en = list(np.flatnonzero(d == -1))
    if m[0]:
        st = [0] + st
    if m[-1]:
        en = en + [len(m) - 1]
    runs = [[st[0], en[0]]]
    for a, b in zip(st[1:], en[1:]):
        if (ts[a] - ts[runs[-1][1]]) < merge_gap_s:
            runs[-1][1] = b
        else:
            runs.append([a, b])
    return [(a, b) for a, b in runs]


def acf_lap(x: np.ndarray, hz: float, band: tuple[float, float],
            fundamental_fraction: float = 0.8) -> tuple[float, float]:
    """Dominant period of the roll trace inside `band`, with its ACF height."""
    x = np.asarray(x, float)
    x = x - x.mean()
    n = x.size
    if n < 32:
        return float("nan"), float("nan")
    f = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n].real
    if ac[0] <= 0:
        return float("nan"), float("nan")
    ac = ac / ac[0]
    lo = int(band[0] * hz)
    hi = min(int(band[1] * hz), n - 2)
    if hi - lo < 4:
        return float("nan"), float("nan")
    seg = ac[lo:hi]
    interior = np.flatnonzero((seg[1:-1] > seg[:-2]) & (seg[1:-1] > seg[2:])) + 1
    if interior.size == 0:
        return float("nan"), float("nan")
    top = float(np.max(seg[interior]))
    if top <= 0:
        return float("nan"), float("nan")
    # Fundamental, not the loudest harmonic: a circuit repeats, so the
    # autocorrelation of a roll trace peaks at the lap AND at every multiple of
    # it, and the multiple is often the taller peak when the pace drifts. The
    # shortest lag reaching `fundamental_fraction` of the tallest peak is the
    # lap; anything longer is an integer number of laps.
    cand = interior[seg[interior] >= fundamental_fraction * top]
    p = int(cand[0]) if cand.size else int(interior[int(np.argmax(seg[interior]))])
    return float((lo + p) / hz), float(seg[p])


def find_episodes(ts: np.ndarray, lean: np.ndarray, speed: np.ndarray,
                  lean_th: float, dur_th: float, spd_th: float
                  ) -> list[tuple[int, int]]:
    """Corner episodes: |roll| above lean_th, sustained, while rolling."""
    m = (np.abs(lean) >= lean_th) & (np.nan_to_num(speed, nan=0.0) >= spd_th)
    if not m.any():
        return []
    d = np.diff(m.astype(np.int8))
    st = list(np.flatnonzero(d == 1) + 1)
    en = list(np.flatnonzero(d == -1))
    if m[0]:
        st = [0] + st
    if m[-1]:
        en = en + [len(m) - 1]
    return [(a, b) for a, b in zip(st, en) if (ts[b] - ts[a]) >= dur_th]


def build_template(lean: np.ndarray, ts: np.ndarray, speed: np.ndarray,
                   lap_s: float, hz: float, ep_cfg: dict
                   ) -> dict | None:
    """Reference lap: the lap window of the cleanest stretch whose episode
    sequence is most typical of that stretch."""
    L = int(round(lap_s * hz))
    if lean.size < 2 * L:
        return None
    best = None
    n_laps = lean.size // L
    for i in range(n_laps):
        a, b = i * L, (i + 1) * L
        eps = find_episodes(ts[a:b], lean[a:b], speed[a:b],
                            ep_cfg["lean_deg"], ep_cfg["min_duration_s"],
                            ep_cfg["speed_kmh"])
        if len(eps) < 3:
            continue
        # the reference lap is the one whose roll trace correlates best with
        # every other lap of the same stretch: the most repeatable lap.
        score = 0.0
        ref = lean[a:b]
        for j in range(n_laps):
            if j == i:
                continue
            other = lean[j * L:(j + 1) * L]
            if other.size != ref.size:
                continue
            c = np.corrcoef(ref, other)[0, 1]
            if np.isfinite(c):
                score += c
        if best is None or score > best[0]:
            best = (score, a, b, eps)
    if best is None:
        return None
    _, a, b, eps = best
    w_lean, w_ts = lean[a:b], ts[a:b]
    span = float(b - a)
    phases, signs, durs = [], [], []
    for (i0, i1) in eps:
        phases.append(((i0 + i1) / 2.0) / span)
        signs.append(float(np.sign(np.mean(w_lean[i0:i1 + 1]))))
        durs.append(float(w_ts[i1] - w_ts[i0]))
    order = np.argsort(phases)
    return {
        "lap_s": float(lap_s),
        "n_corners": int(len(eps)),
        "phase": np.asarray(phases, float)[order],
        "sign": np.asarray(signs, float)[order],
        "duration_s": np.asarray(durs, float)[order],
        "trace": lean[a:b].astype(np.float32),
    }


def _sliding_corr(win: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Normalised correlation of `ref` at every offset inside `win`."""
    L = ref.size
    m = win.size - L + 1
    if m <= 0:
        return np.empty(0)
    r = ref - ref.mean()
    rn = float(np.linalg.norm(r))
    if rn <= 0:
        return np.empty(0)
    num = np.correlate(win, r, mode="valid")
    cs = np.concatenate(([0.0], np.cumsum(win)))
    cs2 = np.concatenate(([0.0], np.cumsum(win * win)))
    ssum = cs[L:] - cs[:-L]
    ssq = cs2[L:] - cs2[:-L]
    var = ssq - ssum * ssum / L
    den = np.sqrt(np.maximum(var, 1e-12)) * rn
    return num / den


def lap_phase(stretch_lean: np.ndarray, template_trace: np.ndarray,
              scales: tuple[float, ...] = (0.88, 0.94, 1.0, 1.06, 1.12)
              ) -> np.ndarray:
    """Phase inside the lap for every sample of a riding stretch.

    The reference lap is slid over the stretch and the offset maximising the
    normalised correlation fixes the phase origin. The lap is re-fitted once
    per lap and its length is searched over a small set of scale factors,
    because pace drifts between laps: the same rider laps this circuit in
    148 s on one day and 163 s on the other, so a fixed template length would
    accumulate phase error within a stint.
    """
    n = stretch_lean.size
    L0 = template_trace.size
    phase = np.full(n, np.nan)
    if n < L0 // 2 or L0 < 10:
        return phase
    src = np.linspace(0.0, 1.0, L0)
    start = 0
    while start < n - L0 // 2:
        win = stretch_lean[start:min(start + int(2.4 * L0), n)]
        best = None
        for sc in scales:
            L = int(round(L0 * sc))
            if L < 10 or L > win.size:
                continue
            ref = np.interp(np.linspace(0.0, 1.0, L), src, template_trace)
            c = _sliding_corr(win, ref)
            if c.size == 0:
                continue
            o = int(np.argmax(c))
            if best is None or c[o] > best[0]:
                best = (float(c[o]), start + o, L)
        if best is None:
            break
        _, a, L = best
        b = min(a + L, n)
        phase[a:b] = np.arange(b - a) / float(L)
        if a + L <= start:
            break
        start = a + L
    return phase


# ---------------------------------------------------------------------------
# the indexing pass
# ---------------------------------------------------------------------------
def index_circuit(
        cfg: dict, circuit: str, ep_cfg: dict | None = None,
        verbose: bool = True,
        lean_override: dict[tuple[str, int], np.ndarray] | None = None) -> dict:
    """Episodes with corner identity for every session of one circuit.

    ``lean_override`` is a non-mutating replacement of the reconstructed roll
    grid keyed by ``(session, boot_id)``.  When supplied, the replacement enters
    before lap-period estimation, template construction, phase alignment and
    episode extraction.  It therefore defines a new indexed episode corpus; the
    cached native boot arrays are never changed.
    """
    ep_cfg = ep_cfg or cfg["episode"]
    ci = cfg["corner_indexing"]
    hz = float(cfg["resample_hz"])
    band = tuple(ci["lap_band_s"][circuit])
    sessions = [s for s in cfg["sessions"] if s["circuit"] == circuit]

    # ---- pass 1: lap period per boot segment --------------------------------
    stretches = []      # (session, boot, i0, i1, arrays)
    for s in sessions:
        boots = session_boots(cfg, s["slug"])
        for bid, arr_native in boots.items():
            key = (s["slug"], int(bid))
            arr = arr_native
            if lean_override is not None and key in lean_override:
                lean = np.asarray(lean_override[key], float)
                if lean.shape != arr_native["bike_lean_angle"].shape:
                    raise ValueError(
                        f"lean override for {key} has shape {lean.shape}; expected "
                        f"{arr_native['bike_lean_angle'].shape}")
                arr = dict(arr_native)
                arr["bike_lean_angle"] = lean
            ts, v = arr["ts"], arr["speed_rear_raw_kmh"]
            for (i0, i1) in riding_stretches(ts, v, ci["riding_speed_kmh"],
                                             ci["merge_gap_s"]):
                duration = float(ts[i1] - ts[i0])
                # Short stretches cannot estimate a lap, but they still contain
                # valid Eq.-(1) episodes for the day detector.  Keep them with an
                # unavailable ACF and let phase assignment leave their episodes
                # unindexed when the template cannot cover them.
                if duration >= band[0] * ci["min_stretch_laps"]:
                    lap, r = acf_lap(
                        arr["bike_lean_angle"][i0:i1 + 1], hz, band,
                        ci.get("fundamental_fraction", 0.8))
                else:
                    lap, r = float("nan"), float("nan")
                stretches.append({"session": s["slug"], "day": s["day"],
                                  "label": s["label"], "boot_id": bid,
                                  "i0": i0, "i1": i1,
                                  "duration_s": duration,
                                  "lap_s": lap, "acf_r": r, "arr": arr})
    good = [st for st in stretches
            if np.isfinite(st["acf_r"]) and st["acf_r"] >= ci["min_acf_peak"]]
    if not good:
        return {"circuit": circuit, "gate_passed": False,
                "reason": "no riding stretch reaches the minimum autocorrelation "
                          "peak; the lap period is not recoverable from roll",
                "episodes": pd.DataFrame(), "template": None,
                "stretches": [{k: v for k, v in st.items() if k != "arr"}
                              for st in stretches]}
    lap_s = float(np.median([st["lap_s"] for st in good]))

    # ---- pass 2: template from the strongest stretch ------------------------
    ref = max(good, key=lambda st: st["acf_r"])
    a = ref["arr"]
    tmpl = build_template(a["bike_lean_angle"][ref["i0"]:ref["i1"] + 1],
                          a["ts"][ref["i0"]:ref["i1"] + 1],
                          a["speed_rear_raw_kmh"][ref["i0"]:ref["i1"] + 1],
                          lap_s, hz, ep_cfg)
    if tmpl is None:
        return {"circuit": circuit, "gate_passed": False,
                "reason": "no lap window of the reference stretch carries three "
                          "or more corner episodes",
                "episodes": pd.DataFrame(), "template": None,
                "stretches": [{k: v for k, v in st.items() if k != "arr"}
                              for st in stretches]}
    tmpl["reference_session"] = ref["session"]
    tmpl["reference_boot"] = ref["boot_id"]
    tmpl["reference_acf_r"] = ref["acf_r"]

    # ---- pass 3: episodes and identity -------------------------------------
    rows = []
    lat_lo, lat_hi = ci["latitude_valid_range_1e7deg"]
    tol = float(ci["phase_tolerance_fraction"])
    lap_mono = []
    for st in stretches:
        arr = st["arr"]
        sl = slice(st["i0"], st["i1"] + 1)
        ts = arr["ts"][sl]
        lean = arr["bike_lean_angle"][sl]
        spd = arr["speed_rear_raw_kmh"][sl]
        ph = lap_phase(lean, tmpl["trace"])
        lap_id = np.full(ph.size, -1)
        cuts = np.flatnonzero(np.diff(np.nan_to_num(ph, nan=-1.0)) < -0.5) + 1
        bounds = np.r_[0, cuts, ph.size]
        for li in range(bounds.size - 1):
            lap_id[bounds[li]:bounds[li + 1]] = li
        eps = find_episodes(ts, lean, spd, ep_cfg["lean_deg"],
                            ep_cfg["min_duration_s"], ep_cfg["speed_kmh"])
        by_lap: dict[int, list[int]] = {}
        for (i0, i1) in eps:
            mid = (i0 + i1) // 2
            p = ph[mid]
            sg = float(np.sign(np.mean(lean[i0:i1 + 1])))
            k = -1
            perr = np.nan
            if np.isfinite(p):
                dphi = np.abs(((tmpl["phase"] - p + 0.5) % 1.0) - 0.5)
                cand = np.flatnonzero((tmpl["sign"] == sg) & (dphi <= tol))
                if cand.size:
                    k = int(cand[int(np.argmin(dphi[cand]))])
                    perr = float(dphi[k])
            lat = arr["adu_gps_lat_2d"][sl][i0:i1 + 1]
            lat = lat[(lat >= lat_lo) & (lat <= lat_hi)]
            rows.append({
                "session": st["session"], "day": st["day"],
                "label": st["label"], "boot_id": st["boot_id"],
                "group": f"{st['session']}#{st['boot_id']}",
                "t0": float(ts[i0]), "t1": float(ts[i1]),
                "i0_global": int(st["i0"] + i0), "i1_global": int(st["i0"] + i1),
                "lap_id": int(lap_id[mid]), "lap_phase": float(p),
                "sign": sg, "corner_k": k, "phase_err": perr,
                "lat_median": float(np.median(lat)) if lat.size else np.nan,
            })
            if k >= 0:
                by_lap.setdefault(int(lap_id[mid]), []).append(k)
        for _, ks in by_lap.items():
            if len(ks) >= 3:
                lap_mono.append(bool(np.all(np.diff(ks) > 0)))

    ep = pd.DataFrame(rows)
    ep["indexed"] = ep["corner_k"] >= 0

    # ---- gate C1 ------------------------------------------------------------
    recovery = float(ep["indexed"].mean()) if len(ep) else 0.0
    per_session = (ep.groupby("session")["indexed"].agg(["mean", "size"])
                   .rename(columns={"mean": "recovery_rate", "size": "episodes"})
                   if len(ep) else pd.DataFrame())
    mono = float(np.mean(lap_mono)) if lap_mono else float("nan")
    # independent geometric check: how much tighter is latitude inside a corner
    within, across = [], []
    if len(ep):
        lat = ep.loc[ep["indexed"] & ep["lat_median"].notna()]
        if len(lat) > 5:
            across = [float(np.median(np.abs(lat["lat_median"]
                                             - lat["lat_median"].median())))]
            for _, g in lat.groupby("corner_k"):
                if len(g) >= 3:
                    within.append(float(np.median(
                        np.abs(g["lat_median"] - g["lat_median"].median()))))
    deg = 1e-7
    m_per_deg = 111320.0
    lat_within_m = float(np.median(within)) * deg * m_per_deg if within else float("nan")
    lat_across_m = float(across[0]) * deg * m_per_deg if across else float("nan")
    ratio = (lat_within_m / lat_across_m) if (across and within
                                              and lat_across_m > 0) else float("nan")

    gate = {
        "circuit": circuit,
        "lap_period_s": lap_s,
        "lap_period_s_per_stretch": [
            {"session": st["session"], "boot_id": st["boot_id"],
             "duration_s": round(st["duration_s"], 1),
             "lap_s": None if not np.isfinite(st["lap_s"]) else round(st["lap_s"], 1),
             "acf_r": None if not np.isfinite(st["acf_r"]) else round(st["acf_r"], 3)}
            for st in stretches],
        "n_corners_template": int(tmpl["n_corners"]),
        "template_reference": {"session": tmpl["reference_session"],
                               "boot_id": int(tmpl["reference_boot"]),
                               "acf_r": round(float(tmpl["reference_acf_r"]), 3)},
        "episodes_total": int(len(ep)),
        "recovery_rate": recovery,
        "recovery_rate_per_session": (per_session.to_dict("index")
                                      if len(per_session) else {}),
        "lap_sequence_monotonicity": mono,
        "n_laps_checked": int(len(lap_mono)),
        "latitude_within_corner_mad_m": lat_within_m,
        "latitude_across_lap_mad_m": lat_across_m,
        "latitude_concentration_ratio": ratio,
        "gate_passed": bool(recovery >= 0.80 and np.isfinite(mono) and mono >= 0.95),
    }
    if verbose:
        print(f"  [{circuit}] lap {lap_s:.1f} s, N_c = {tmpl['n_corners']}, "
              f"{len(ep)} episodes, recovery {recovery:.1%}, "
              f"monotonicity {mono:.1%}" if np.isfinite(mono) else
              f"  [{circuit}] lap {lap_s:.1f} s, N_c = {tmpl['n_corners']}")
    tmpl_out = {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                for k, v in tmpl.items()}
    return {"circuit": circuit, "gate": gate, "episodes": ep,
            "template": tmpl, "template_json": tmpl_out,
            "gate_passed": gate["gate_passed"],
            "stretches": [{k: v for k, v in st.items() if k != "arr"}
                          for st in stretches]}


def main() -> int:
    cfg = load_config()
    out = {}
    for circuit in ("navarra", "talavera"):
        r = index_circuit(cfg, circuit)
        out[circuit] = r.get("gate", {"gate_passed": False,
                                      "reason": r.get("reason", "")})
        print(json.dumps(out[circuit], indent=2, default=float)[:1200])
    res = HERE / cfg["paths"]["results"]
    res.mkdir(parents=True, exist_ok=True)
    (res / "corner_indexing.json").write_text(
        json.dumps(out, indent=2, default=float), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
