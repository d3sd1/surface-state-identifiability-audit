#!/usr/bin/env python3
"""generate_figures.py -- every figure of the manuscript, drawn from the data.

    python generate_figures.py                # all figures
    python generate_figures.py --only fig4    # one of them
    python generate_figures.py --force        # ignore results/figure_data.json
    python generate_figures.py --ledger       # draw twice, record both rounds

Nothing here is hand-made and nothing is edited after it is written. Vector PDF
throughout, Latin Modern at 10 pt, Okabe-Ito colours (no red-green pair).

    fig1_pipeline.pdf          the processing chain, drawn with plain patches
    fig2_sensing_envelope.pdf  what changed between acquisition days other
                               than the surface
    fig3_corner_indexing.pdf   lap-period selection, phase folding, the
                               independent latitude check and the C1 gate
    fig4_roc_calibration.pdf   detector and baselines, ROC and reliability
    fig5_corner_contrast.pdf   S_k with cluster-bootstrap intervals, and the
                               controls on the same scale
    fig6_mde.pdf               power of the rank criterion, and what the
                               episode count would have to be
    fig7_cadence_controls.pdf  the four cadence-control estimands, reported
                               together and never substituted for one another

Every PDF is byte-reproducible: the page metadata is fixed from
config.reproducibility.source_date_epoch rather than from the wall clock, so
two consecutive generations have the same SHA-256.

Scalars are read from results/aggregated_results.json, which run_all.py wrote.
Curves that the aggregate does not carry (ROC traces, one lap of roll, one
autocorrelation) are recomputed here under the first configured seed and cached
in results/figure_data.json. They are first-seed point estimates; where a figure
shows an interval, that interval comes from the five-seed aggregate, not from
this script.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import textwrap
import warnings

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

import evaluate as ev  # noqa: E402
import features as ft  # noqa: E402
import index_corners as ic  # noqa: E402

warnings.filterwarnings("ignore")

HERE = pathlib.Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGDIR = HERE / "figures"

# elsarticle [preprint,12pt] is single column with a text width of about
# 5.4 in; the manuscript includes every figure at width=\textwidth, so drawing
# at that size keeps the 10 pt labels at 10 pt on the page.
FIG_W = 5.4

# Okabe-Ito. No red-green pair anywhere.
C_A = "#0072B2"      # day (a), the declared damp day
C_B = "#D55E00"      # day (b)
C_C = "#009E73"      # second circuit
C_ACC = "#CC79A7"    # accents, predictions
C_WARN = "#E69F00"   # thresholds, censoring levels
C_GREY = "#5A5A5A"
C_LIGHT = "#BBBBBB"

# Where Latin Modern might live. No absolute user path is hard-coded: the
# environment variable wins, then the two standard system trees, then any
# TeX Live installed under the user's home.
LM_SEARCH = [d for d in (
    os.environ.get("LATIN_MODERN_DIR", ""),
    "/usr/share/texlive/texmf-dist/fonts/opentype/public/lm",
    "/usr/share/texmf/fonts/opentype/public/lm",
    "/usr/local/texlive",
    os.path.expanduser("~/texlive"),
    os.path.expanduser("~/.texlive"),
) if d]


def use_latin_modern() -> str:
    """Register Latin Modern with matplotlib if the TeX distribution has it.

    Falls back to STIX, which is metrically a Computer Modern relative, and
    says so, rather than silently drawing the paper in DejaVu Sans.
    """
    from matplotlib import font_manager as fm
    found = []
    for root in LM_SEARCH:
        p = pathlib.Path(root)
        if not p.exists():
            continue
        for f in p.rglob("lmroman*.otf"):
            found.append(f)
        for f in p.rglob("lmsans*.otf"):
            found.append(f)
        if found:
            break
    for f in found:
        try:
            fm.fontManager.addfont(str(f))
        except Exception:
            pass
    names = {f.name for f in fm.fontManager.ttflist}
    if "Latin Modern Roman" in names:
        return "Latin Modern Roman"
    return "STIXGeneral"


def style() -> str:
    family = use_latin_modern()
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": [family, "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix" if family != "Latin Modern Roman" else "cm",
        "font.size": 10,
        "axes.titlesize": 10,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "figure.titlesize": 10,
        "axes.linewidth": 0.7,
        "grid.linewidth": 0.5,
        "lines.linewidth": 1.2,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })
    return family


def pdf_metadata(cfg: dict) -> dict:
    """Fixed PDF document information, so the bytes do not carry a clock.

    Matplotlib writes CreationDate from the current time unless it is given
    one, and an invocation-time stamp is enough to change the SHA-256 of a
    figure whose content is identical. The frozen epoch of the experiment is
    used instead, and the same value is exported as SOURCE_DATE_EPOCH for any
    downstream tool that honours it.
    """
    import datetime as _dt
    epoch = int(cfg.get("reproducibility", {}).get("source_date_epoch", 0))
    os.environ["SOURCE_DATE_EPOCH"] = str(epoch)
    when = _dt.datetime.fromtimestamp(epoch, _dt.timezone.utc)
    return {
        "Title": "Figure, damp-surface identifiability audit",
        "Author": "",
        "Subject": "",
        "Keywords": "",
        "Creator": "generate_figures.py",
        "Producer": "matplotlib",
        "CreationDate": when,
        "ModDate": when,
    }


_PDF_META: dict = {}


def save(fig, name: str) -> pathlib.Path:
    """Write the figure at exactly FIG_W inches of final trimmed width.

    The manuscript includes every figure at width=\textwidth, so a figure whose
    trimmed output is narrower or wider than the text block gets rescaled on the
    page and its 10 pt labels stop being 10 pt. Two or three passes over the
    tight bounding box fix the final width to FIG_W, which is what \textwidth
    is in this document class, so nothing is rescaled at inclusion time.
    """
    FIGDIR.mkdir(parents=True, exist_ok=True)
    p = FIGDIR / name
    for _ in range(6):
        fig.canvas.draw()
        bb = fig.get_tightbbox(fig.canvas.get_renderer())
        if bb is None or bb.width <= 0:
            break
        err = FIG_W - bb.width
        if abs(err) < 0.01:
            break
        w, h = fig.get_size_inches()
        # Additive, and width only: the labels do not scale with the canvas, so
        # a multiplicative correction over-shoots and keeps over-shooting, and
        # touching the height would silently squash the panels.
        fig.set_size_inches(max(w + err, 1.0), h, forward=True)
    fig.savefig(p, format="pdf", metadata=dict(_PDF_META))
    plt.close(fig)
    print(f"  wrote {p.relative_to(HERE)}")
    return p


def note(fig, lines, *, fontsize: float = 7.0, x: float = 0.012,
         y: float = 0.015, linespacing: float = 1.4, color: str = C_GREY):
    """Footnote block under the panels, wrapped to the width of the figure.

    The block is written once as given and rewrapped only if it measures wider
    than the figure, so a note that already fits is emitted exactly as before.

    It has to be measured rather than trusted. save() fits the canvas to the
    trimmed bounding box, and a note wider than FIG_W cannot be fitted that
    way: the text keeps its point size while the axes shrink, so the loop
    squeezes the panels and still exits too wide. The manuscript then scales
    the oversized PDF down at inclusion and the labels land below 10 pt. Two
    figures were in that state after the aggregate grew an extra sentence,
    which is exactly the kind of growth a hand-placed line break cannot absorb.
    """
    # Revision R1: explanatory text belongs in the caption, not in the graphic.
    # The function is kept so that callers need no change, but it draws nothing.
    return None
    text = lines if isinstance(lines, str) else "\n".join(l for l in lines if l)
    t = fig.text(x, y, text, fontsize=fontsize, color=color, va="bottom",
                 linespacing=linespacing)
    avail_in = (1.0 - 2.0 * x) * FIG_W

    def width_in() -> float:
        fig.canvas.draw()
        return t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi

    if width_in() > avail_in:
        paragraphs = text.split("\n")
        budget = max((len(p) for p in paragraphs), default=0)
        while budget > 40 and width_in() > avail_in:
            budget -= 4
            t.set_text("\n".join(textwrap.fill(p, budget) if p else ""
                                 for p in paragraphs))
    _clear_panels(fig, t)
    return t


def _clear_panels(fig, t, gap_in: float = 0.07) -> None:
    """Raise the panels if the note has grown into them.

    Wrapping a note to the figure width makes it taller, and the block is
    anchored at the bottom, so it climbs into the axis labels of the panels
    above it. The canvas is grown downward by exactly the overlap and every
    axes is moved up by the same amount in inches, which leaves the panels the
    size they were drawn at instead of squashing them to make room.
    """
    if not fig.axes:
        return
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    top_in = t.get_window_extent(r).y1 / fig.dpi
    low_in = min(ax.get_tightbbox(r).y0 for ax in fig.axes) / fig.dpi
    over = top_in + gap_in - low_in
    if over <= 0:
        return
    w, h = fig.get_size_inches()
    new_h = h + over
    boxes = [(ax, ax.get_position()) for ax in fig.axes]
    fig.set_size_inches(w, new_h, forward=True)
    for ax, p in boxes:
        ax.set_position([p.x0, (p.y0 * h + over) / new_h,
                         p.width, p.height * h / new_h])


def panel(ax, letter: str, title: str = "") -> None:
    ax.set_title(f"({letter}) {title}" if title else f"({letter})",
                 loc="left", fontsize=10)


def load_aggregate() -> dict:
    p = RESULTS / "aggregated_results.json"
    if not p.exists():
        sys.exit("results/aggregated_results.json not found; run run_all.py first")
    return json.loads(p.read_text(encoding="utf-8"))


def mval(node, default=float("nan")):
    """Mean of an aggregate leaf, or the leaf itself when it is a plain number."""
    if isinstance(node, dict):
        v = node.get("mean")
        return default if v is None else float(v)
    if isinstance(node, (int, float)):
        return float(node)
    return default


def mstd(node) -> float:
    return float(node.get("std") or 0.0) if isinstance(node, dict) else 0.0


# ---------------------------------------------------------------------------
# recomputed curves, cached
# ---------------------------------------------------------------------------
FIGURE_DATA_SCHEMA = 3


def figure_data_fingerprint(cfg: dict) -> str:
    """Identity of every input used to recompute cached figure-only data.

    A schema number only describes shape. It cannot establish that ROC traces
    still match current code, configuration and aggregate. Exclude volatile run
    metadata from the aggregate so a cached rerun does not invalidate scientific
    curves merely because its wall-clock fields changed.
    """
    h = hashlib.sha256()
    for module in ("generate_figures.py", "evaluate.py", "features.py",
                   "index_corners.py"):
        h.update((HERE / module).read_bytes())
    h.update(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode())
    aggregate = load_aggregate()
    scientific = {key: value for key, value in aggregate.items()
                  if key != "meta"}
    h.update(json.dumps(scientific, sort_keys=True,
                        separators=(",", ":")).encode())
    return h.hexdigest()


def figure_data(cfg: dict, force: bool = False) -> dict:
    path = RESULTS / "figure_data.json"
    fingerprint = figure_data_fingerprint(cfg)
    if path.exists() and not force:
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
            if (d.get("_schema") == FIGURE_DATA_SCHEMA
                    and d.get("_fingerprint") == fingerprint):
                return d
        except Exception:
            pass
    seed = int(cfg["seeds"][0])
    fast = dict(cfg)
    fast["bootstrap_replicates"] = 0
    print("  recomputing figure curves (point estimates, no intervals) ...")

    # One cadence realisation, shared by every control, exactly as run_all does:
    # a figure that drew each arm from its own random schedule would show the
    # schedule as well as the estimand.
    cadence = ft.cadence_realisation(cfg, "navarra", seed)
    corpora = {}
    for mode in ev.CONTROL_MODES:
        corpora[mode], _ = ev.build_corpus(cfg, "navarra", seed=seed,
                                           control=mode, cadence=cadence)
    E = corpora["nominal"]
    Etal, _ = ev.build_corpus(cfg, "talavera", seed=seed)

    def roc_of(res):
        if res.get("status") != "ok":
            return None
        fpr, tpr, _ = roc_curve(res["y"], res["oof"])
        return {"fpr": fpr.tolist(), "tpr": tpr.tolist(),
                "auc": float(res["AUC"])}

    out = {"_schema": FIGURE_DATA_SCHEMA,
           "_fingerprint": fingerprint,
           "seed": seed, "roc": {}}
    r_nom = ev.fit_detector(E, fast, seed)
    out["roc"]["detector"] = roc_of(r_nom)
    out["reliability"] = r_nom.get("reliability")
    out["brier"] = r_nom.get("brier")
    for mode in ("grid_only", "roll_rate_matched", "resegmented", "combined"):
        out["roc"][mode] = roc_of(ev.fit_detector(corpora[mode], fast, seed))
    # Legacy key: the grid-only arm under its former ambiguous name.
    out["roc"]["cadence_matched"] = out["roc"]["grid_only"]
    out["cadence_control_counts"] = {
        mode: {"n_episodes": int(len(frame)),
               "n_detector_episodes": ev.corpus_diagnostics(
                   frame, cfg)["detector_retained"]["total"]}
        for mode, frame in corpora.items()}

    names = ft.FEATURE_NAMES
    det = cfg["detector"]
    Ev = E[E["valid"]].copy()
    cnt = Ev.groupby("group").size()
    Ev = Ev[Ev["group"].isin(cnt[cnt >= det["min_episodes_per_group"]].index)
            ].reset_index(drop=True)
    miss = [f"miss_{n}" for n in names]
    for n, mn in zip(names, miss):
        Ev[mn] = (~np.isfinite(Ev[n].to_numpy(float))).astype(float)
    out["roc"]["missingness_only"] = roc_of(
        ev.fit_detector(Ev, fast, seed, feature_names=miss))
    out["missing_fraction_by_day"] = {
        str(d): {n: float(g[mn].mean()) for n, mn in zip(names, miss)}
        for d, g in Ev.groupby("day")}

    Et = Etal.copy()
    Et["label"] = (Et["session"] == "tanda3-090826").astype(int)
    out["roc"]["circuitB_same_day"] = roc_of(ev.fit_detector(Et, fast, seed))

    # single best feature, as a curve: the pooled out-of-fold score of the
    # feature the training folds picked
    base = ev.detector_baselines(E, fast, seed, r_nom)
    out["best_single_feature_auc"] = base["best_single_feature_threshold"]["AUC"]
    out["best_single_feature_per_fold"] = \
        base["best_single_feature_threshold"]["features_chosen_per_fold"]

    # one reference lap of roll, with its episodes, for the indexing figure
    idx = ic.index_circuit(cfg, "navarra", verbose=False)
    tmpl = idx["template"]
    out["template"] = {
        "lap_s": float(tmpl["lap_s"]), "n_corners": int(tmpl["n_corners"]),
        "phase": list(map(float, tmpl["phase"])),
        "sign": list(map(float, tmpl["sign"])),
        "duration_s": list(map(float, tmpl["duration_s"])),
        "trace": [float(x) for x in tmpl["trace"]],
        "reference_session": tmpl["reference_session"],
        "reference_boot": int(tmpl["reference_boot"]),
    }
    # autocorrelation of the reference stretch, for the lap-period panel
    ci = cfg["corner_indexing"]
    hz = float(cfg["resample_hz"])
    band = tuple(ci["lap_band_s"]["navarra"])
    boots = ic.session_boots(cfg, tmpl["reference_session"])
    arr = boots[int(tmpl["reference_boot"])]
    st = ic.riding_stretches(arr["ts"], arr["speed_rear_raw_kmh"],
                             ci["riding_speed_kmh"], ci["merge_gap_s"])
    i0, i1 = max(st, key=lambda s: s[1] - s[0])
    x = arr["bike_lean_angle"][i0:i1 + 1].astype(float)
    x = x - x.mean()
    n = x.size
    f = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n].real
    ac = ac / ac[0]
    lag = np.arange(n) / hz
    m = (lag >= band[0] * 0.5) & (lag <= band[1])
    out["acf"] = {"lag_s": lag[m].tolist(), "acf": ac[m].tolist(),
                  "band": [float(band[0]), float(band[1])],
                  "lap_s": float(tmpl["lap_s"]),
                  "fundamental_fraction": float(ci["fundamental_fraction"])}

    # latitude concentration, per corner: the independent geometric check
    ep = idx["episodes"]
    lat = ep[(ep["corner_k"] >= 0) & ep["lat_median"].notna()]
    per_corner = {}
    for k, g in lat.groupby("corner_k"):
        if len(g) >= 3:
            per_corner[int(k)] = {
                "n": int(len(g)),
                "mad_m": float(np.median(np.abs(g["lat_median"]
                                                - g["lat_median"].median()))
                               * 1e-7 * 111320.0),
                "lat_median_deg": float(g["lat_median"].median() * 1e-7),
            }
    out["latitude_check"] = {
        "per_corner": per_corner,
        "across_lap_mad_m": float(np.median(np.abs(
            lat["lat_median"] - lat["lat_median"].median())) * 1e-7 * 111320.0),
    }

    # one lap of roll from a riding stretch, phase folded
    out["phase_fold"] = {}
    ph_lean, ph_phase = [], []
    lean = arr["bike_lean_angle"][i0:i1 + 1]
    ph = ic.lap_phase(lean, np.asarray(tmpl["trace"], np.float32))
    ok = np.isfinite(ph)
    out["phase_fold"] = {"phase": ph[ok].astype(float).tolist(),
                         "lean": lean[ok].astype(float).tolist()}

    # episode counts per corner per day, for the contrast figure
    ck = pd.crosstab(E["corner_k"], E["day"])
    out["per_corner_counts"] = {str(int(k)): {str(c): int(ck.loc[k, c])
                                              for c in ck.columns}
                                for k in ck.index}
    path.write_text(json.dumps(out), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# fig 1 -- the pipeline
# ---------------------------------------------------------------------------
def fig1_pipeline(A: dict, D: dict, cfg: dict) -> None:
    fig, ax = plt.subplots(figsize=(FIG_W, 3.3))
    ax.set_xlim(0, 104)
    ax.set_ylim(0, 64)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#FFFFFF", ec=C_GREY, fs=7.4, lw=0.8):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle="round,pad=0.35,rounding_size=1.4",
                                    linewidth=lw, edgecolor=ec, facecolor=fc))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, linespacing=1.3)

    def arrow(p0, p1, color=C_GREY):
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=7,
                                     linewidth=0.8, color=color, shrinkA=0,
                                     shrinkB=0))

    def elbow(p0, p1, ymid, color=C_GREY):
        ax.plot([p0[0], p0[0]], [p0[1], ymid], color=color, lw=0.8)
        ax.plot([p0[0], p1[0]], [ymid, ymid], color=color, lw=0.8)
        arrow((p1[0], ymid), p1, color=color)

    lean = cfg["episode"]["lean_deg"]
    spd = cfg["episode"]["speed_kmh"]
    chain = [
        ("Broadcast\nproduction-ECU\nstream", "#EAF2F8"),
        (f"Resample to\n{cfg['resample_hz']:g} Hz inside\none continuity\nsegment", "#FFFFFF"),
        ("Corner episodes\n"
         + f"$|\\theta|\\geq{lean:g}^\\circ$\n$v\\geq{spd:g}$ km/h",
         "#FFFFFF"),
        ("Corner identity\nby template\nalignment", "#FFFFFF"),
        (f"{len(cfg['features']['list'])} per-episode\nsub-limit features\n"
         f"pressure censored\nat {cfg['censoring']['brake_front_bar']:g} bar",
         "#FFFFFF"),
    ]
    w, h, gap, y = 18.4, 15.0, 2.9, 46.0
    cx = []
    for i, (t, fc) in enumerate(chain):
        x = 0.5 + i * (w + gap)
        box(x, y, w, h, t, fc=fc)
        cx.append(x + w / 2)
        if i:
            arrow((x - gap, y + h / 2), (x, y + h / 2))

    # Revision R1: a clean block diagram of the method, no prose inside it.
    d2 = (1.0, 13.0, 30.0, 20.0)
    au = (36.0, 13.0, 34.0, 20.0)
    d1 = (75.0, 13.0, 28.5, 20.0)
    box(*d2, "Day classifier\n$\\ell_2$ logistic regression\nleave-one-segment-out\n"
             "pooled held-out score", fc="#EAF2F8")
    box(*au, "Audit of the score\npresence-only baseline\nablation, cadence arms\n"
             "same-day controls", fc="#EAF2F8")
    box(*d1, "Corner contrast\n(exploratory;\nSupplementary S2)", fc="#FDF0E3")
    elbow((cx[-1], y), (d2[0] + d2[2] / 2, d2[1] + d2[3]), 38.0)
    elbow((cx[-2], y), (d1[0] + d1[2] / 2, d1[1] + d1[3]), 38.0)
    arrow((d2[0] + d2[2], d2[1] + d2[3] / 2), (au[0], au[1] + au[3] / 2))
    box(1.0, 1.0, 30.0, 6.5, "Day label enters here only", fc="#FFFFFF",
        ec=C_A, lw=1.0, fs=7.0)
    arrow((16.0, 7.5), (16.0, d2[1]), color=C_A)
    save(fig, "fig1_pipeline.pdf")


# ---------------------------------------------------------------------------
# fig 2 -- the sensing envelope
# ---------------------------------------------------------------------------
def fig2_envelope(A: dict, D: dict, cfg: dict) -> None:
    env = A["envelope"]
    ch = A["channels"]
    fig = plt.figure(figsize=(FIG_W, 5.0))
    gs = fig.add_gridspec(2, 2, hspace=0.62, wspace=0.42,
                          left=0.11, right=0.985, top=0.93, bottom=0.17)
    a1 = fig.add_subplot(gs[0, 0])
    a2 = fig.add_subplot(gs[0, 1])
    a3 = fig.add_subplot(gs[1, 0])
    a4 = fig.add_subplot(gs[1, 1])

    # (a) ECDF of front brake pressure per day
    root = ic.datasets_root(cfg)
    curves = {}
    for ss in cfg["sessions"]:
        if ss["circuit"] != "navarra":
            continue
        u = pd.read_csv(root / ss["slug"] / "updates.csv.gz",
                        usecols=["channel", "value"])
        v = pd.to_numeric(u.loc[u["channel"] == "brake_front", "value"],
                          errors="coerce").dropna().to_numpy(float)
        curves.setdefault(ss["day"], []).append(v[v > 1.0])
    for day, col, lab in (("a", C_A, "day (a)"), ("b", C_B, "day (b)")):
        v = np.sort(np.concatenate(curves[day]))
        a1.step(v, np.arange(1, v.size + 1) / v.size, color=col, where="post",
                label=lab)
    cens = float(cfg["censoring"]["brake_front_bar"])
    satb = float(cfg["censoring"]["saturation_bar_day_b"])
    a1.axvline(cens, color=C_WARN, ls="--", lw=1.0)
    a1.axvline(satb, color=C_GREY, ls=":", lw=1.0)
    a1.annotate(f"censored\n{cens:g} bar", xy=(cens, 0.16), xytext=(66, 0.13),
                fontsize=7.0, color=C_WARN, ha="left",
                arrowprops=dict(arrowstyle="-", color=C_WARN, lw=0.7))
    a1.annotate(f"day-(b) saturation\n{satb:g} bar", xy=(satb, 0.90),
                xytext=(40, 0.55), fontsize=7.0, color=C_GREY, ha="left",
                arrowprops=dict(arrowstyle="-", color=C_GREY, lw=0.7))
    a1.set_xlabel("Front brake pressure (bar)", labelpad=2)
    a1.set_ylabel("Empirical CDF", labelpad=2)
    a1.set_ylim(0, 1.03)
    a1.set_xlim(0, 118)
    a1.legend(loc="center left", bbox_to_anchor=(0.56, 0.36), frameon=False,
              handlelength=1.4, borderpad=0.2)
    panel(a1, "a", "Brake pressure")

    # (b) suspension travel ranges per day
    rng = env["suspension"]["ranges_mm"]
    order = [(ss["slug"], ss["day"]) for ss in cfg["sessions"]
             if ss["circuit"] == "navarra"]
    tagged, seen = [], {}
    for slug, day in order:
        seen[day] = seen.get(day, 0) + 1
        tagged.append((slug, day if day == "a" else f"b{seen[day]}"))
    ypos, labels, ytick = [], [], 0
    for slug, tag in tagged:
        for chn in ("susp_front", "susp_rear"):
            r = rng[slug][chn]
            col = C_A if tag == "a" else C_B
            a2.plot([r["min_mm"], r["max_mm"]], [ytick, ytick], color=col,
                    lw=3.2, solid_capstyle="butt")
            ypos.append(ytick)
            labels.append(("front" if chn == "susp_front" else "rear")
                          + f" ({tag})")
            ytick += 1
        ytick += 0.6
    a2.axvline(0.0, color=C_LIGHT, lw=0.8)
    a2.set_yticks(ypos)
    a2.set_yticklabels(labels, fontsize=7.0)
    a2.set_ylim(-0.8, ytick - 0.8)
    a2.set_xlabel("Broadcast travel (mm)", labelpad=2)
    panel(a2, "b", "Suspension travel")

    # (c) air temperature as broadcast
    ats = env["ats"]["updates_and_range"]
    xs, labs = [], []
    for i, (slug, tag) in enumerate(tagged):
        e = ats[slug]
        day = tag
        col = C_A if tag == "a" else C_B
        a3.plot([i, i], [e["value_min_C"], e["value_max_C"]], color=col,
                lw=4.5, solid_capstyle="butt")
        xs.append(i)
        labs.append(f"({day})\n{e['n_delta_updates']} changes")
    a3.set_xticks(xs)
    a3.set_xticklabels(labs, fontsize=7.0)
    a3.set_xlim(-0.6, len(xs) - 0.4)
    a3.set_ylabel("Air temperature (\u00b0C)", labelpad=2)
    a3.text(0.03, 0.93, "day (a): 0 reported changes", transform=a3.transAxes,
            fontsize=7.0, color=C_A, va="top")
    panel(a3, "c", "Air temperature")

    # (d) per-channel update period, day (a) against day (b)
    rows = [("lean", "bike_lean_angle"), ("vert_acc", "bike_vert_acc"),
            ("gps_lat", "adu_gps_lat_2d"), ("brake_front", "brake_front"),
            ("tps", "tps"), ("speed_front", "speed_front_raw_kmh"),
            ("speed_rear", "speed_rear_raw_kmh")]
    pretty = {"bike_lean_angle": "Roll angle", "bike_vert_acc": "Vertical acc.",
              "adu_gps_lat_2d": "Latitude", "brake_front": "Front brake p.",
              "tps": "Throttle", "speed_front_raw_kmh": "Front wheel speed",
              "speed_rear_raw_kmh": "Rear wheel speed"}
    names, pa, pb = [], [], []
    for key, raw in rows:
        pp = ch[key]["period_s"]
        if "day_a" not in pp:
            pp = pp[raw]
        names.append(raw)
        pa.append(pp["day_a"])
        pb.append(pp["day_b"])
    y = np.arange(len(names))
    for yi, va, vb in zip(y, pa, pb):
        a4.plot([vb, va], [yi, yi], color=C_LIGHT, lw=1.0, zorder=1)
    a4.scatter(pb, y, color=C_B, s=26, zorder=3, label="day (b)")
    a4.scatter(pa, y, facecolors="none", edgecolors=C_A, linewidths=1.3,
               s=26, zorder=4, label="day (a)")
    a4.set_yticks(y)
    a4.set_yticklabels([pretty.get(n, n) for n in names], fontsize=7.0)
    a4.invert_yaxis()
    a4.set_xscale("log")
    a4.set_xlim(0.06, 2.0)
    a4.set_xlabel("Median broadcast period (s)", labelpad=2)
    a4.legend(loc="lower right", frameon=False, handletextpad=0.2,
              borderpad=0.2)
    panel(a4, "d", "Broadcast cadence")

    ratio = ch["lean"].get("cadence_ratio_day_a_over_day_b")
    tail = (f"Roll is broadcast {ratio:.0f}$\\times$ less often on day (a) "
            f"({pa[0]:.2f} s) than on day (b) ({pb[0]:.2f} s): every "
            "roll-derived feature is\nconfounded with the logger's "
            "configuration before a wheel turns. Suspension conventions are "
            "not reconcilable without a\ncalibration record, so that channel "
            "is excluded; air temperature is descriptive only."
            if ratio else "")
    note(fig, tail, y=0.012)
    save(fig, "fig2_sensing_envelope.pdf")


# ---------------------------------------------------------------------------
# fig 3 -- corner indexing and its gate
# ---------------------------------------------------------------------------
def fig3_indexing(A: dict, D: dict, cfg: dict) -> None:
    fig = plt.figure(figsize=(FIG_W, 5.6))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.0, 1.0], hspace=0.95,
                          wspace=0.32)
    a1 = fig.add_subplot(gs[0, :])
    a2 = fig.add_subplot(gs[1, :])
    a3 = fig.add_subplot(gs[2, 0])
    a4 = fig.add_subplot(gs[2, 1])

    # (a) autocorrelation and the fundamental-period rule
    acf = D["acf"]
    lag = np.asarray(acf["lag_s"])
    val = np.asarray(acf["acf"])
    a1.plot(lag, val, color=C_GREY, lw=0.9)
    b0, b1 = acf["band"]
    a1.axvspan(b0, b1, color=C_LIGHT, alpha=0.30, lw=0)
    m = (lag >= b0) & (lag <= b1)
    top = val[m].max()
    a1.axhline(acf["fundamental_fraction"] * top, color=C_WARN, ls="--", lw=0.9)
    a1.axvline(acf["lap_s"], color=C_A, lw=1.1)
    a1.text(acf["lap_s"] + 4.0, top * 0.42,
            f"lap = {acf['lap_s']:.1f} s", color=C_A, fontsize=8,
            va="center", ha="left")
    a1.text(b1, acf["fundamental_fraction"] * top,
            f" {acf['fundamental_fraction']:.0%} of the tallest peak ",
            color=C_WARN, fontsize=7.5, ha="right", va="bottom")
    a1.set_xlabel("Lag (s)")
    a1.set_ylabel("Autocorrelation of roll")
    panel(a1, "a", "Lap period: shortest lag reaching the fundamental "
                   "threshold")

    # (b) phase folding: the template lap with its episodes and identities
    tr = np.asarray(D["template"]["trace"], float)
    lap_s = D["template"]["lap_s"]
    t = np.linspace(0.0, lap_s, tr.size)
    a2.plot(t, tr, color=C_GREY, lw=0.9)
    th = float(cfg["episode"]["lean_deg"])
    a2.axhline(th, color=C_WARN, ls=":", lw=0.8)
    a2.axhline(-th, color=C_WARN, ls=":", lw=0.8)
    ph = np.asarray(D["template"]["phase"], float)
    sg = np.asarray(D["template"]["sign"], float)
    du = np.asarray(D["template"]["duration_s"], float)
    for k, (p, s, d) in enumerate(zip(ph, sg, du)):
        c0 = p * lap_s - d / 2.0
        a2.axvspan(c0, c0 + d, color=C_A if s > 0 else C_ACC, alpha=0.18, lw=0)
        a2.text(p * lap_s, (1 if s > 0 else -1) * (abs(tr).max() * 1.03),
                str(k), fontsize=6.8, ha="center",
                va="top" if s < 0 else "bottom",
                color=C_A if s > 0 else C_ACC)
    a2.set_xlim(0, lap_s)
    a2.set_ylim(-abs(tr).max() * 1.30, abs(tr).max() * 1.30)
    a2.set_xlabel("Time within the reference lap (s)")
    a2.set_ylabel("Roll angle (deg)")
    panel(a2, "b", f"Phase folding: reference lap, "
                   f"{D['template']['n_corners']} corner identities")

    # (c) the independent latitude check
    lc = D["latitude_check"]
    ks = sorted(int(k) for k in lc["per_corner"])
    mads = [lc["per_corner"][str(k)]["mad_m"] if str(k) in lc["per_corner"]
            else lc["per_corner"][k]["mad_m"] for k in ks]
    a3.bar(ks, mads, color=C_A, width=0.7)
    a3.axhline(lc["across_lap_mad_m"], color=C_B, lw=1.1)
    a3.text(0.98, lc["across_lap_mad_m"], " across the lap ", color=C_B,
            fontsize=7.5, ha="right", va="bottom", transform=a3.get_yaxis_transform())
    a3.set_yscale("log")
    a3.set_xlabel("Corner identity $k$")
    a3.set_ylabel("Latitude MAD (m)")
    panel(a3, "c", "Geometric check")

    # (d) the frozen C1 gate
    c1 = A["indexing"]["c1"]["per_circuit"]
    circuits = [c for c in ("navarra", "talavera") if c in c1]
    x = np.arange(len(circuits))
    rec = [c1[c]["recovery_rate"] for c in circuits]
    mon = [c1[c]["lap_sequence_monotonicity"] for c in circuits]
    a4.bar(x - 0.19, rec, width=0.36, color=C_A, label="recovery")
    a4.bar(x + 0.19, mon, width=0.36, color=C_C, label="monotonicity")
    a4.axhline(c1[circuits[0]]["recovery_rate_threshold"], color=C_A, ls="--",
               lw=0.9)
    a4.axhline(c1[circuits[0]]["lap_sequence_monotonicity_threshold"],
               color=C_C, ls=":", lw=0.9)
    a4.set_xticks(x)
    a4.set_xticklabels(["circuit A", "circuit B"], fontsize=8)
    a4.set_ylim(0, 1.45)
    a4.set_ylabel("Rate")
    a4.legend(loc="upper center", frameon=False, fontsize=7.0, ncol=2,
              handlelength=1.1, columnspacing=1.0, borderpad=0.1,
              bbox_to_anchor=(0.5, 1.03))
    for xi, c in zip(x, circuits):
        a4.text(xi, 1.06, "GATE FAILED" if not c1[c]["gate_passed"]
                else "gate passed", ha="center", fontsize=7.0,
                color=C_B if not c1[c]["gate_passed"] else C_C)
    panel(a4, "d", "Frozen C1 gate")

    save(fig, "fig3_corner_indexing.pdf")


# ---------------------------------------------------------------------------
# fig 4 -- detector: ROC and calibration
# ---------------------------------------------------------------------------
def fig4_roc(A: dict, D: dict, cfg: dict) -> None:
    fig = plt.figure(figsize=(FIG_W, 3.4))
    gs = fig.add_gridspec(1, 2, wspace=0.34, left=0.10, right=0.985,
                          top=0.92, bottom=0.40)
    a1 = fig.add_subplot(gs[0, 0])
    a2 = fig.add_subplot(gs[0, 1])
    det = A["detector"]
    primary = det["leave_one_boot_segment_out"]

    # The cadence controls are four separate estimands and get their own
    # figure; putting them here would suggest one of them stands for the rest.
    series = [
        ("detector", "Detector", C_A, "-", primary["auc"]),
        ("missingness_only", "Presence indicators only", C_B, "-.",
         det["baselines"]["missingness_only"].get("AUC")),
    ]
    for key, lab, col, ls, node in series:
        r = D["roc"].get(key)
        if not r:
            continue
        auc = mval(node, r["auc"])
        a1.plot(r["fpr"], r["tpr"], color=col, ls=ls,
                label=f"{lab} {auc:.3f}")
    a1.plot([0, 1], [0, 1], color=C_LIGHT, lw=0.8)
    a1.set_xlabel("False positive rate", labelpad=2)
    a1.set_ylabel("True positive rate", labelpad=2)
    a1.set_xlim(0, 1)
    a1.set_ylim(0, 1.03)
    a1.legend(loc="lower right", frameon=False, fontsize=7.0,
              handlelength=1.6, borderpad=0.2, labelspacing=0.3,
              title="AUC", title_fontsize=7.0)
    panel(a1, "a", "Pooled out-of-fold ROC")

    rel = primary.get("reliability") or D.get("reliability") or []
    xs, ys, ns = [], [], []
    for b in rel:
        mp = b.get("mean_predicted")
        of = b.get("observed_frequency")
        nn = b.get("n")
        mp = mval(mp) if isinstance(mp, dict) else mp
        of = mval(of) if isinstance(of, dict) else of
        nn = mval(nn) if isinstance(nn, dict) else nn
        if mp is None or of is None:
            continue
        if not (np.isfinite(float(mp)) and np.isfinite(float(of))):
            continue
        xs.append(float(mp))
        ys.append(float(of))
        ns.append(float(nn or 0))
    a2.plot([0, 1], [0, 1], color=C_LIGHT, lw=0.8)
    if xs:
        sz = 14 + 70 * np.asarray(ns) / max(max(ns), 1.0)
        a2.plot(xs, ys, color=C_A, lw=1.0, zorder=2)
        a2.scatter(xs, ys, s=sz, color=C_A, zorder=3, edgecolor="white",
                   linewidth=0.5)
    a2.set_xlabel("Mean model score, day (a)", labelpad=2)
    a2.set_ylabel("Observed frequency", labelpad=2)
    a2.set_xlim(0, 1)
    a2.set_ylim(0, 1.03)
    panel(a2, "b", "Reliability")

    ci = primary.get("auc_ci95") or {}
    lo, hi = mval(ci.get("lo")), mval(ci.get("hi"))
    br = primary.get("brier")
    bm, bs = mval(br), mstd(br)
    miss = mval(det["baselines"]["missingness_only"].get("AUC"))
    l1 = (f"Detector AUC 95% cluster-bootstrap interval [{lo:.3f}, {hi:.3f}], "
          "resampling unit = boot segment."
          if np.isfinite(lo) and np.isfinite(hi) else "")
    l2 = (f"Brier score {bm:.4f}"
          + (f" $\\pm$ {bs:.4f} across seeds." if bs > 0
             else ", identical across all five seeds.")
          + "  Marker area in (b) is the bin count." if np.isfinite(bm) else "")
    l3 = ("The missingness-only curve uses no feature VALUE, only which "
          "features are missing. It reaches")
    l4 = (f"AUC {miss:.3f} against the full detector's "
          f"{mval(primary['auc']):.3f}: most of the separation is "
          "available from the logger's broadcast configuration."
          if np.isfinite(miss) else "")
    note(fig, [l1, l2, l3, l4])
    save(fig, "fig4_roc_calibration.pdf")


# ---------------------------------------------------------------------------
# fig 7 -- the four cadence-control estimands, side by side
# ---------------------------------------------------------------------------
CONTROL_LABEL = {
    "nominal": "Nominal",
    "grid_only": "Grid only",
    "roll_rate_matched": "Matched update flow",
    "resegmented": "Resegmented",
    "combined": "Combined",
}
CONTROL_STYLE = {
    "nominal": (C_A, "-"),
    "grid_only": (C_ACC, "--"),
    "roll_rate_matched": (C_WARN, "-."),
    "resegmented": (C_C, ":"),
    "combined": (C_B, (0, (4, 1, 1, 1))),
}


def fig7_cadence(A: dict, D: dict, cfg: dict) -> None:
    """Four estimands on one axis, and no single curve standing for the rest.

    The left panel is the pooled out-of-fold ROC of each arm. The right panel
    is the same AUC with its cluster-bootstrap interval, annotated with what
    each arm actually holds fixed, because two of the four keep the nominal
    episode corpus and two re-segment it.
    """
    fig = plt.figure(figsize=(FIG_W, 3.65))
    # Panel (b) has long categorical labels.  Giving it the larger share avoids
    # the overlap that a symmetric grid produced between its labels, panel (a)
    # and both panel titles.  The note remains below the axes, not inside them.
    gs = fig.add_gridspec(1, 2, width_ratios=(0.88, 1.42), wspace=0.62,
                          left=0.11, right=0.985, top=0.89, bottom=0.41)
    a1 = fig.add_subplot(gs[0, 0])
    a2 = fig.add_subplot(gs[0, 1])
    det = A["detector"]
    cc = det["cadence_controls"]
    modes = ["nominal", "grid_only", "roll_rate_matched", "resegmented",
             "combined"]

    def node_of(mode):
        return (det["leave_one_boot_segment_out"] if mode == "nominal"
                else cc.get(mode, {}))

    for mode in modes:
        key = "detector" if mode == "nominal" else mode
        r = D["roc"].get(key)
        if not r:
            continue
        col, ls = CONTROL_STYLE[mode]
        auc = mval(node_of(mode).get("auc"), r["auc"])
        a1.plot(r["fpr"], r["tpr"], color=col, ls=ls,
                label=f"{CONTROL_LABEL[mode]} {auc:.3f}")
    a1.plot([0, 1], [0, 1], color=C_LIGHT, lw=0.8)
    a1.set_xlabel("False positive rate", labelpad=2)
    a1.set_ylabel("True positive rate", labelpad=2)
    a1.set_xlim(0, 1)
    a1.set_ylim(0, 1.03)
    a1.legend(loc="lower right", frameon=False, fontsize=5.8,
              handlelength=1.5, borderpad=0.1, labelspacing=0.2,
              title="AUC", title_fontsize=5.8)
    panel(a1, "a", "Pooled out-of-fold ROC")

    ys = np.arange(len(modes))[::-1]
    for y, mode in zip(ys, modes):
        node = node_of(mode)
        col, _ = CONTROL_STYLE[mode]
        auc = mval(node.get("auc"))
        ci = node.get("auc_ci95") or {}
        lo, hi = mval(ci.get("lo")), mval(ci.get("hi"))
        if not np.isfinite(auc):
            continue
        if np.isfinite(lo) and np.isfinite(hi):
            a2.plot([lo, hi], [y, y], color=col, lw=1.4, solid_capstyle="butt")
        a2.plot([auc], [y], marker="o", markersize=4.2, color=col,
                markeredgecolor="white", markeredgewidth=0.5, zorder=3)
        n_ep = mval(node.get("n_episodes"))
        lab = f"{auc:.3f}"
        if np.isfinite(n_ep):
            lab += f"  ($n$ = {n_ep:.0f})"
        # AUCs cluster near one, so centre-aligned labels collide.  Put every
        # value to the left of its marker and reserve that side in the x limits.
        a2.annotate(lab, (auc, y), textcoords="offset points", xytext=(-5, 0),
                    ha="right", va="center", fontsize=6.4, color=C_GREY)
    a2.axvline(0.5, color=C_LIGHT, lw=0.8)
    a2.set_yticks(ys)
    a2.set_yticklabels([CONTROL_LABEL[m] for m in modes], fontsize=7.0)
    a2.set_xlim(0.44, 1.015)
    a2.set_ylim(-0.6, len(modes) - 0.2)
    a2.set_xlabel("AUC (95% cluster-bootstrap interval)", labelpad=2)
    panel(a2, "b", "Every estimand, reported together")

    fc = (det.get("cadence_control") or {}).get("feature_changes") or {}
    em = (det.get("cadence_control") or {}).get("episode_matching") or {}

    def bit_line(block_key, feature):
        blk = (fc.get(block_key) or {}).get(feature) or {}
        n_id = mval(blk.get("n_bit_identical"))
        n_pair = mval(blk.get("n_pairs"))
        if not (np.isfinite(n_id) and np.isfinite(n_pair)):
            return None
        return n_id, n_pair

    lines = []
    go = bit_line("grid_only_fixed_corpus", "lean_rate_entry_dps")
    rr = bit_line("roll_rate_matched_fixed_corpus", "lean_rate_entry_dps")
    if go and rr:
        lines.append(
            f"Grid only: entry roll rate bit-identical in "
            f"{go[0]:.0f}/{go[1]:.0f} episodes; it changes the 10 Hz grid, "
            f"not the update stream used for the slope.")
        lines.append(
            f"Matched update flow: entry roll rate bit-identical in "
            f"{rr[0]:.0f}/{rr[1]:.0f}; the other episodes change or lack enough "
            f"decimated updates for a slope.")
    rs = em.get("resegmented") or {}
    n_m, n_un, n_uc = (mval(rs.get("n_matched")),
                       mval(rs.get("n_unmatched_nominal")),
                       mval(rs.get("n_unmatched_control")))
    if np.isfinite(n_m):
        lines.append(
            f"Resegmentation: {n_m:.0f} one-to-one matches; {n_un:.0f} nominal "
            f"and {n_uc:.0f} control episodes remain unmatched, never forced.")
    abl = det.get("ablation_cadence_controls") or {}
    nom_abl = ((det.get("ablation") or {}).get("leave_one_feature_out")
               or {}).get("duration_s") or {}
    res_abl = ((abl.get("resegmented") or {}).get("leave_one_feature_out")
               or {}).get("duration_s") or {}
    a_nom, a_res = mval(nom_abl.get("AUC_without")), mval(res_abl.get("AUC_without"))
    if np.isfinite(a_nom) and np.isfinite(a_res):
        lines.append(
            f"Removing duration_s leaves AUC {a_nom:.3f} nominally and "
            f"{a_res:.3f} after resegmentation.")
    note(fig, lines, fontsize=6.2, y=0.018, linespacing=1.28)
    save(fig, "fig7_cadence_controls.pdf")


# ---------------------------------------------------------------------------
# fig 5 -- the corner-matched contrast
# ---------------------------------------------------------------------------
def _sk_series(node):
    """Corners ordered by the ORIENTED score D_k = -S_k, descending.

    The panel plots D_k, not S_k: a larger D_k means less peak roll on the
    declared damp day, which is the direction the physical hypothesis predicts.
    The interval of D_k is the interval of S_k reflected about zero, so the
    bootstrap bounds swap places under the sign change.
    """
    sk = node.get("S_k") or {}
    ci = node.get("S_k_ci95") or {}
    ks = sorted(int(k) for k in sk)
    v = [-mval(sk[str(k)]) for k in ks]
    lo, hi = [], []
    for k in ks:
        c = ci.get(str(k))
        if isinstance(c, list) and len(c) == 2:
            lo.append(-mval(c[1]))
            hi.append(-mval(c[0]))
        else:
            lo.append(np.nan)
            hi.append(np.nan)
    o = np.argsort(v)[::-1]
    return ([ks[i] for i in o], np.asarray(v)[o], np.asarray(lo)[o],
            np.asarray(hi)[o])


def fig5_contrast(A: dict, D: dict, cfg: dict) -> None:
    fig = plt.figure(figsize=(FIG_W, 3.7))
    gs = fig.add_gridspec(1, 2, wspace=0.34, left=0.11, right=0.985,
                          top=0.92, bottom=0.42)
    a1 = fig.add_subplot(gs[0, 0])
    a2 = fig.add_subplot(gs[0, 1])
    nav = A["contrast"]["navarra"]
    ctrl = A["contrast"]["control"]

    ks, v, lo, hi = _sk_series(nav)
    x = np.arange(len(ks))
    a1.errorbar(x, v, yerr=[np.clip(v - lo, 0, None), np.clip(hi - v, 0, None)],
                fmt="o", color=C_A, ecolor=C_A, elinewidth=1.0, capsize=2.5,
                markersize=4.5)
    med = mval(nav.get("D_median"))
    a1.axhline(med, color=C_B, lw=1.0)
    a1.text(len(ks) - 0.6, med, "empirical median $D_k$", color=C_B,
            fontsize=7.0, ha="right", va="bottom")
    top2 = nav.get("top2_corners")
    if isinstance(top2, list) and len(top2) >= 2:
        t2 = [int(mval(t)) if isinstance(t, dict) else int(t) for t in top2[:2]]
        for i, k in enumerate(ks):
            if k in t2:
                a1.scatter([x[i]], [v[i]], s=110, facecolors="none",
                           edgecolors=C_ACC, linewidths=1.3, zorder=5)
    a1.set_xticks(x)
    a1.set_xticklabels([str(k) for k in ks])
    a1.set_xlim(-0.6, len(ks) - 0.4)
    a1.set_xlabel("Corner identity $k$, ranked", labelpad=2)
    a1.set_ylabel("$D_k=-S_k$, roll reduction on day (a)", labelpad=2)
    panel(a1, "a", "circuit A")

    cands = [("pseudo_day_navarra_b_archive_split", "circuit A (b), split", C_GREY,
              "o"),
             ("circuitB_same_day_pair", "circuit B, same day", C_C, "s")]
    off = {0: -0.14, 1: 0.14}
    for j, (key, lab, col, mk) in enumerate(cands):
        node = ctrl.get(key) or {}
        if not node.get("S_k"):
            continue
        ks2, v2, lo2, hi2 = _sk_series(node)
        x2 = np.arange(len(ks2)) + off[j]
        a2.errorbar(x2, v2,
                    yerr=[np.clip(v2 - lo2, 0, None), np.clip(hi2 - v2, 0, None)],
                    fmt=mk, color=col, ecolor=col, elinewidth=0.9, capsize=2.0,
                    markersize=3.6,
                    label=f"{lab}, $H$={mval(node.get('H')):.2f}")
    a2.axhline(0.0, color=C_LIGHT, lw=0.8)
    a2.set_xlabel("Corner identity $k$, ranked", labelpad=2)
    a2.set_ylabel("$D_k$, controls", labelpad=2)
    a2.legend(loc="lower left", frameon=False, fontsize=7.0, handlelength=1.2,
              borderpad=0.2, labelspacing=0.3)
    ylo = min(a1.get_ylim()[0], a2.get_ylim()[0])
    yhi = max(a1.get_ylim()[1], a2.get_ylim()[1])
    a1.set_ylim(ylo, yhi)
    a2.set_ylim(ylo, yhi)
    panel(a2, "b", "Controls, same scale")

    H = mval(nav.get("H"))
    ref_ep = mval((nav.get("H_reference_episode_shuffle") or {})
                  .get("exceedance_fraction"))
    ref_seg = mval((nav.get("H_reference_segment_shuffle") or {})
                   .get("exceedance_fraction"))
    nce = mval(nav.get("n_corners_evaluable"))
    nct = mval(nav.get("n_corners_template"))
    Hc = mval(ctrl.get("H"))
    Hc_seg = mval((ctrl.get("H_reference_segment_shuffle") or {})
                  .get("exceedance_fraction"))
    status = A["contrast"]["PREREGISTRATION_STATUS"]
    # The control node carries its H at the top level but the corner count only
    # inside the split it was computed on, so read the count from that node.
    ctrl_src = ctrl.get(ctrl.get("source")) or {}
    ctrl_nce = mval(ctrl_src.get("n_corners_evaluable"))
    ctrl_nce_txt = f"{ctrl_nce:.0f}" if np.isfinite(ctrl_nce) else "its own"
    lines = [
        f"$H$ = {H:.3f}, over {nce:.0f} of the {nct:.0f} template corners that "
        f"carry enough episodes on both days. Control $H$ = {Hc:.3f} over "
        f"{ctrl_nce_txt} corners, where nothing was declared to change.",
        ("The two $H$ values are formed over different corner counts and "
         "different references, so they are not on a common scale and are not "
         "compared here."),
        (f"Reference exceedance fractions: {ref_ep:.4f} shuffling episodes "
         f"within a corner, {ref_seg:.3f} shuffling whole acquisition segments "
         f"(control, segments: {Hc_seg:.3f}). Neither is a p-value:"),
        "the day label is constant inside a segment and inside a day, so the "
        "surface is not randomised. Circled: the two top-ranked corners, an "
        "exploratory descriptive ranking, not identified damp corners.",
    ]
    if str(status.get("preregistration_status", "")).startswith("EXPLORATORY"):
        lines.append("Corner identity FAILED its frozen C1 gate: this "
                     "figure is EXPLORATORY and is not a confirmatory result.")
    note(fig, lines)
    save(fig, "fig5_corner_contrast.pdf")


# ---------------------------------------------------------------------------
# fig 6 -- minimum detectable effect
# ---------------------------------------------------------------------------
def fig6_mde(A: dict, D: dict, cfg: dict) -> None:
    fig = plt.figure(figsize=(FIG_W, 3.5))
    gs = fig.add_gridspec(1, 2, wspace=0.36, left=0.11, right=0.985,
                          top=0.92, bottom=0.40)
    a1 = fig.add_subplot(gs[0, 0])
    a2 = fig.add_subplot(gs[0, 1])
    rc = A["mde"]["rank_criterion"]

    curve = rc.get("power_curve") or []
    d = np.asarray([mval(p.get("delta_deg")) for p in curve])
    pw = np.asarray([mval(p.get("power")) for p in curve])
    sd = np.asarray([mstd(p.get("power")) for p in curve])
    a1.plot(d, pw, color=C_A, marker="o", markersize=3.5,
            label="Rank and interval")
    a1.fill_between(d, np.clip(pw - sd, 0, 1), np.clip(pw + sd, 0, 1),
                    color=C_A, alpha=0.20, lw=0)
    # The frozen criterion has two conjuncts. Drawing the rank conjunct
    # alone shows how much of the shortfall is the ranking and how much is the
    # interval the ranking has to clear.
    ro = np.asarray([mval(p.get("rank_only_power")) for p in curve])
    if np.isfinite(ro).any():
        a1.plot(d, ro, color=C_ACC, ls="--", marker="s", markersize=2.8,
                label="Rank only")
        a1.legend(loc="upper left", frameon=False, fontsize=7.0,
                  handlelength=1.8, borderpad=0.2, labelspacing=0.3)
    tgt = mval(rc.get("power_target"), 0.8)
    a1.axhline(tgt, color=C_WARN, ls="--", lw=0.9)
    a1.text(0.4, tgt + 0.02, f"target power {tgt:g}", color=C_WARN,
            fontsize=7.0, va="bottom")
    ceil = rc.get("power_ceiling")
    if isinstance(ceil, (int, float)):
        a1.axhline(float(ceil), color=C_B, ls=":", lw=1.0)
        a1.text(d.max(), float(ceil) + 0.02,
                f"true-probability bound {float(ceil):.3f} ", color=C_B,
                fontsize=7.0, ha="right", va="bottom")
    mc = rc.get("power_at_max_delta_monte_carlo_interval") or {}
    if mc.get("lo") is not None and mc.get("hi") is not None and d.size:
        xerr = float(d[-1])
        yerr = float(mc["estimate"])
        a1.errorbar([xerr], [yerr],
                    yerr=[[yerr - float(mc["lo"])],
                          [float(mc["hi"]) - yerr]],
                    fmt="none", ecolor=C_A, elinewidth=1.2, capsize=3.0,
                    zorder=6)
        a1.annotate("exact 95% MC interval", (xerr, yerr),
                    xytext=(-6, -15), textcoords="offset points",
                    fontsize=6.5, color=C_A, ha="right", va="top")
    a1.set_ylim(0, 1.03)
    a1.set_xlabel("Injected local effect $\\delta$ (deg of roll)", labelpad=2)
    a1.set_ylabel("Probability the criterion fires", labelpad=2)
    panel(a1, "a", "Power of the criterion")
    if rc.get("delta80_status") == "ok":
        a1.axvline(mval(rc.get("delta80_deg")), color=C_ACC, lw=1.0)

    # (b) why: the corners that cannot enter the ranking at all
    pcd = A["corpus"]["episodes"]["per_corner_per_day"]
    ks = sorted(int(k) for k in pcd if k != "-1")
    na = [mval(pcd[str(k)]["a"]) for k in ks]
    cols = [C_A if n >= 2 else C_B for n in na]
    a2.bar(ks, na, color=cols, width=0.72)
    a2.axhline(2.0, color=C_GREY, ls="--", lw=0.9)
    # Wrapped, not one line: as a single line this annotation is wider than
    # the panel and ran off the right edge of the canvas, which is what made
    # the figure's trimmed box exceed the text block of the manuscript.
    a2.text(min(ks) - 0.3, max(max(na), 2.0) * 1.28,
            textwrap.fill("dashed line: two episodes, the minimum a corner "
                          "needs to enter the ranking", 38),
            fontsize=6.6, color=C_GREY, ha="left", va="top", linespacing=1.3)
    a2.set_xlabel("Corner identity $k$", labelpad=2)
    a2.set_ylabel("Episodes on day (a)", labelpad=2)
    a2.set_xticks([k for k in ks if k % 2 == 0])
    a2.set_xticklabels([str(k) for k in ks if k % 2 == 0], fontsize=7.0)
    a2.set_ylim(0, max(max(na), 2.0) * 1.35)
    panel(a2, "b", "Why $\\delta_{80}$ is undefined")

    der = rc.get("power_ceiling_derivation") or {}
    npair = der.get("n_corners_populated_both_days")
    nuse = der.get("n_corners_with_at_least_two_episodes_on_both_days")
    pmax = mval(rc.get("power_at_max_delta"))
    dmax = mval(rc.get("max_delta_deg"))
    vn = A["mde"].get("versus_n") or []
    n30 = vn[-1] if vn else {}
    n30_power = mval(n30.get("power_at_max_delta"))
    n30_mc = n30.get("power_at_max_delta_monte_carlo_interval") or {}
    attained = any(mval(e.get("mde_deg")) == mval(e.get("mde_deg"))
                   and np.isfinite(mval(e.get("mde_deg"))) for e in vn)
    lines = [
        f"The frozen criterion never reaches estimated power {tgt:g}: at "
        f"{dmax:g} deg, the pooled finite-simulation estimate is {pmax:.3f} "
        f"(exact 95% MC interval [{float(mc['lo']):.3f}, "
        f"{float(mc['hi']):.3f}]).",
        (f"Of the {npair} corners populated on both days, only {nuse} carry "
         f"two or more day-(a) episodes (blue in (b)); an orange corner has no "
         f"distinct within-corner information."),
        (f"This rankability constraint bounds the true conditional firing "
         f"probability at {float(ceil):.3f}; it does not cap a finite Monte "
         f"Carlo estimate. Estimates are never clipped."
         if isinstance(ceil, (int, float)) else ""),
    ]
    if n30_power is not None and n30_mc.get("lo") is not None:
        lines.append(
            f"At scaled $n=30$, the estimate is {n30_power:.4f} with exact "
            f"95% MC interval [{float(n30_mc['lo']):.4f}, "
            f"{float(n30_mc['hi']):.4f}]; the interval contains the bound.")
    if not attained:
        lines.append("Resampling more episodes per corner does not change the "
                     "probability bound, because duplication adds no distinct "
                     "episodes: $\\delta_{80}$ is undefined at every $n$ on "
                     "the grid.")
    note(fig, lines)
    save(fig, "fig6_mde.pdf")


# ---------------------------------------------------------------------------
HASH_LEDGER = "figure_hashes.json"


def _figure_digests() -> dict:
    """SHA-256 of every figure on disk, hashed exactly as the audit hashes it.

    tests.py recomputes the digest of each figures/*.pdf and compares it with
    the two rounds recorded in the ledger, so the ledger has to be produced by
    reading the same bytes the same way. Anything else drifts.
    """
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(FIGDIR.glob("*.pdf"))}


def write_hash_ledger(cfg: dict) -> int:
    """Regenerate every figure twice and record both rounds.

    The ledger used to be maintained by hand, which is why it went stale the
    moment the aggregate was rebuilt and the figures were redrawn from it: the
    bytes on disk moved and the recorded fingerprint did not. Writing it here,
    from the generator that produced those bytes, means a regeneration can no
    longer leave a fingerprint behind.

    The two rounds are separate processes on purpose. A second pass inside the
    same interpreter would share the figure-data cache in memory, the matplotlib
    font cache and the RNG state, so it would attest to less than it appears to.
    """
    rounds = []
    for k in (1, 2):
        print(f"ledger: generation round {k} ...")
        cp = subprocess.run([sys.executable, str(pathlib.Path(__file__).resolve())],
                            cwd=str(HERE), text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if cp.returncode:
            sys.stdout.write(cp.stdout)
            print(f"ledger: round {k} failed with exit code {cp.returncode}")
            return cp.returncode
        rounds.append(_figure_digests())
    first, second = rounds
    if set(first) != set(second):
        print(f"ledger: the two rounds wrote different figures: "
              f"{sorted(set(first) ^ set(second))}")
        return 1
    moved = [n for n in sorted(first) if first[n] != second[n]]
    if moved:
        # Not a bookkeeping problem: the same inputs produced different bytes.
        # Recording it would certify a determinism the package does not have.
        print("ledger: generation is NOT deterministic for "
              f"{moved}; ledger not written")
        return 1
    ledger = {
        "algorithm": "sha256",
        "source_date_epoch": int(cfg.get("reproducibility", {})
                                 .get("source_date_epoch", 0)),
        "written_by": "generate_figures.py --ledger",
        "rounds": {n: {"round_1": first[n], "round_2": second[n]}
                   for n in sorted(first)},
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / HASH_LEDGER).write_text(json.dumps(ledger, indent=2) + "\n",
                                       encoding="utf-8")
    print(f"ledger: {len(first)} figures, identical over two generations "
          f"-> results/{HASH_LEDGER}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--ledger", action="store_true",
                    help="regenerate every figure twice and record both "
                         "rounds in results/figure_hashes.json")
    a = ap.parse_args()
    if a.ledger:
        if a.only:
            print("--ledger records the whole figure set; drop --only")
            return 2
        return write_hash_ledger(ic.load_config())
    fam = style()
    print(f"generate_figures: font family {fam!r}")
    cfg = ic.load_config()
    _PDF_META.clear()
    _PDF_META.update(pdf_metadata(cfg))
    A = load_aggregate()
    D = figure_data(cfg, force=a.force)
    jobs = {"fig1": fig1_pipeline, "fig2": fig2_envelope, "fig3": fig3_indexing,
            "fig4": fig4_roc, "fig5": fig5_contrast, "fig6": fig6_mde,
            "fig7": fig7_cadence}
    for k, fn in jobs.items():
        if a.only and k not in a.only:
            continue
        print(f"{k} ...")
        fn(A, D, cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
