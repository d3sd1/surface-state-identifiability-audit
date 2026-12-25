# Reproducing the analysis

Reproducibility package of the manuscript *Auditing the Identifiability of Local
Road-Surface State from Production-ECU Motorcycle Telemetry: A Confounded
Two-Day Case Study* (submitted to Results in Engineering).

Auditing whether a local road-surface state is identifiable from production-ECU
motorcycle telemetry. This package measures day discrimination, acquisition
confounding and the failure boundary of the corner-level design; it does not
claim a damp-surface detector.

Everything the manuscript reports as a number comes from
`results/aggregated_results.json`, and everything in that file comes from
running `run_all.py` on the deposited telemetry. No number in the manuscript is
typed by hand.

---

## What this pipeline does NOT establish

Read this before the numbers, because it is the point of the paper.

1. **It does not detect a damp surface.** The corpus holds exactly one day with
   a declared damp surface. Day and surface are therefore the same factor, and
   every detector score is a measurement of *day discrimination*: an upper bound
   on what a surface detector trained on this corpus could achieve, not evidence
   that a surface state was read.
2. **It does not identify which corners were damp.** The rider's declaration
   names two damp corners but no corner indices, and none appear anywhere in the
   deposit. The frozen
   *primary* rank criterion is therefore **not evaluable** and is published with
   that status. No criterion chosen after seeing the data replaces it.
3. **It does not establish corner identity.** The frozen C1 indexing
   gate — template recovery ≥ 0.80 and lap-sequence monotonicity ≥ 0.95 —
   **fails at both circuits** on this corpus. Under the frozen analysis plan
   that removes design D1 (the corner-matched contrast) from the confirmatory
   set. D1 is still computed and published in full, because the corner ranking
   is an exploratory descriptive quantity, but it is flagged EXPLORATORY in the
   results file and may not be read as confirmatory.
4. **It does not show that the detector's separation is a property of the
   ride.** A detector given *only which features are missing*, never their
   values, reaches AUC 0.926 against the full detector's 0.990. Acquisition
   metadata alone already suffices for high day discrimination. AUC is not
   additive, so this is not a decomposition of the score and says nothing about
   how much grip contributes; the contribution of grip is unidentified. Read
   `detector.baselines.missingness_only` before reading
   `detector.leave_one_boot_segment_out.auc`.
5. **No cadence arm breaks the day/surface confound.** Four explicit estimands
   answer different acquisition questions and are never substituted for one
   another: fixed-corpus grid-only control (AUC 0.992), fixed-corpus
   matched-update roll-rate control (0.992), resegmentation on the degraded trace
   with every feature rebuilt (0.964), and the combined resegmentation plus
   matched-update control (0.967). The changed-corpus arms retain only
   $123\pm3$ deterministic one-to-one matches out of 338 nominal episodes;
   unmatched episodes stay unmatched. These arms measure sensitivity to specified
   cadence transformations. They neither decompose the score nor identify a causal
   contribution from acquisition or riding. They cannot identify surface because
   surface declaration and logger configuration changed together.
6. **It does not show the detector responds to anything localised.** The score
   separates acquisition days. The corner identity gate fails at both circuits,
   and the corner heterogeneity statistic responds just as strongly on the
   second circuit's same-day pair, where no surface change was declared. H
   carries no p-value: with two days the surface label admits no valid
   randomisation, so the frozen permutation null was withdrawn and replaced by
   two labelled reference distributions. The detector's two same-day
   controls, by contrast, sit at chance (AUC 0.464 and 0.494).
7. **It does not recover braking demand above the censoring level.** Front-brake
   pressure is right-censored at 55.76 bar — the day-(a) maximum — in every
   session, because the transducer saturates at 106.27 bar on day (b). Roughly
   12–16 % of day-(b) braking updates sit above that level and are discarded.
   Estimation under right censoring is not attempted here.

---

## Requirements

- Python 3.12 (the run used 3.12.14).
- CPU only. No GPU, no CUDA, no accelerator; nothing here would use one.
- About 3 GB of RAM if the five seeds run in parallel, 1 GB if they run in
  sequence.
- About 1 GB of free disk for the resampled-segment cache.
- The five telemetry sessions, each in `<root>/<slug>/` with `samples.csv.gz`
  and `updates.csv.gz`. They are the processed archives of two public deposits:

  ```bash
  mkdir -p telemetry && cd telemetry
  curl -L -o a.zip "https://zenodo.org/records/22755547/files/telemetry-navarra-processed.zip?download=1"
  curl -L -o b.zip "https://zenodo.org/records/21872051/files/telemetry-090826-processed.zip?download=1"
  unzip -q a.zip && unzip -q b.zip && cd ..
  export TELEMETRY_ROOT=$PWD/telemetry
  ```

  Without `TELEMETRY_ROOT` the default relative path in `config.json` is used.

## Setup

```bash
python -m venv .venv
. .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` is pinned to the exact versions of the environment that
produced the results in this directory; it was read from that environment, not
written from memory.

## Run everything

```bash
python run_all.py                       # five seeds, full protocol, all figures
```

`run_all.py` invokes `generate_figures.py` after writing the aggregate, so this
single command produces both results and figures from the new aggregate. Figure
runs reuse `results/figure_data.json` only when its fingerprint matches current
code, configuration and scientific aggregate. Both scripts are safe to re-run.
Useful flags:

```bash
python run_all.py --stage descriptive   # corpus, cadence, sensing envelope only
python run_all.py --stage indexing      # corner indexing only
python run_all.py --seeds 42            # one seed, for a smoke test
python run_all.py --workers 1           # seeds in sequence instead of parallel
python run_all.py --force               # ignore every cache and recompute
python run_all.py --no-figures          # stop after aggregate JSON
python generate_figures.py --only fig4  # regenerate one figure
```

### Caching, and what counts as valid

- `results/cache/*.npz` holds the 10 Hz resampling of every boot segment. It is
  a pure function of the deposited CSVs and is always reused.
- `results/corner_indexing.json` and `results/descriptive.json` are
  deterministic and are cached, but each carries a fingerprint of the code and
  the configuration blocks that produced it. If `index_corners.py`,
  `features.py` or the relevant part of `config.json` changes, the cache is
  **stale, not valid**, and is recomputed. This is not decoration: the file that
  was on disk before this run predated the last edit to `index_corners.py` and
  reported a template recovery of 0.716 where the current code produces 0.633.
- `results/per_seed/seed_<N>.json` holds one seed's stochastic results, so an
  interrupted run resumes where it stopped.
- `results/figure_data.json` carries a fingerprint of `generate_figures.py`, the
  feature/evaluation/indexing code, `config.json` and the scientific aggregate.
  A schema match alone is not accepted, so a changed aggregate or implementation
  cannot leave stale ROC traces in a regenerated figure.

## Expected output

```
results/descriptive.json          corpus sizes, broadcast cadences, envelope
results/corner_indexing.json      corner identity and the C1 gate, per circuit
results/per_seed/seed_*.json      one file per seed
results/aggregated_results.json   THE source of truth for the manuscript
results/round3_audits.json        round-3 audits (physical scale, decimation, arms, indexing sweep)
results/round4_audits.json        round-4 DECLARED POST-HOC sensitivities
results/figure_data.json          curves the aggregate does not carry
figures/fig1_pipeline.pdf         processing chain
figures/fig2_sensing_envelope.pdf what changed between days other than surface
figures/fig3_corner_indexing.pdf  lap period, phase folding, latitude check, C1
figures/fig4_roc_calibration.pdf  detector and baselines, ROC and reliability
figures/fig5_corner_contrast.pdf  D_k = -S_k with intervals, and the controls
figures/fig6_mde.pdf              power of the complete criterion and its ceiling
figures/fig7_cadence_controls.pdf separate grid, roll-rate, resegmented, combined arms
results/figure_hashes.json        two-generation SHA-256 reproducibility ledger
```

All figures are vector PDF, Latin Modern at 10 pt, drawn at the text width of
the target document class so nothing is rescaled at inclusion time. Colours are
Okabe-Ito with no red-green pair. Nothing is edited after it is written.

## Runtime and hardware

Measured on the machine that produced the committed results:

| | |
|---|---|
| CPU | AMD Ryzen Threadripper PRO 9985WX, 8 cores visible to the container |
| RAM | 14.7 GB |
| GPU | none, and none needed |
| OS / Python | Linux, CPython 3.12.14 |
| Five-seed analysis through aggregate (recorded 2026-09-21) | **587.46 s wall clock** |
| Complete one-command run, including fingerprint-triggered figure-curve recomputation | **about 951 s wall clock** |
| Parallel workers | 5, one frozen seed per worker |
| `generate_figures.py` with cached figure data | about 3 s |
| End-to-end cached rerun | about 10 min plus figure generation |

The measured 587.46 s analysis reused `results/descriptive.json` and
`results/corner_indexing.json`, then recomputed all five seed files because their
fingerprints no longer matched current code. A cold start also rebuilds the
resampled boot cache, so its runtime depends on storage throughput and is not
asserted here.

## Seeds

`42, 123, 456, 789, 1024`, as frozen in `config.json`. Every quantity in
`aggregated_results.json` carries `mean`, `std`, `min`, `max`, its five
`per_seed` values and a `deterministic` flag.

**`deterministic: true` means the five values are bit-identical**, which is the
case for every point estimate that touches no RNG: the detector's pooled
out-of-fold AUC, balanced accuracy and Brier score, the ablation AUCs, all
episode and corner counts, every $S_k$ and $D_k$ and $H$, and the whole descriptive block.
Their `std` is reported as exactly `0.0` and measures nothing. The seeds move
the cluster-bootstrap interval bounds, the reference exceedance fractions, the
cadence-matched decimation, the random pseudo-day split and the MDE resampling;
`determinism.stochastic_across_seeds` lists those. Nothing is given a fake
spread.

## Replicate counts, and the one reduction that was made

Headline statistics run at the frozen values on **every** seed:

| | configured | used |
|---|---|---|
| Cluster bootstrap | 2000 | 2000 |
| Reference draws per H (episode shuffle and segment shuffle) | 10000 | 10000 |
| MDE replicates | 400 | 400 |
| Seeds | 5 | 5 |

Two secondary computations are reduced, and both are recorded in
`config.json` (`sensitivity.reduction_note`) and in
`meta.replicate_reductions` of the results file:

1. **Sensitivity grid.** A full 3×3×3 factorial re-run of the whole pipeline,
   27 cells per seed, 135 in total. Its reference draws run at 2000 replicates
   instead of 10000 and its bootstrap is switched off. No interval and no
   exceedance fraction from the sensitivity grid is reported in the manuscript:
   the grid
   exists to show that the sign and the order of magnitude of the headline
   survive the episode thresholds and the censoring level.
2. **Nested refits inside the baselines and the ablation.** The 20
   permuted-feature refits, the 50 permuted-label refits and the 20 ablation
   refits run with the bootstrap switched off. Only their point estimates are
   reported, and those do not touch the RNG. The missingness-pattern baseline is
   recomputed separately **with** the full 2000-replicate bootstrap, because it
   is a headline number.

One resolution floor to keep in mind when reading the results: the permuted-day-
label baseline is averaged over 50 refits, which is fixed in `evaluate.py`, so
its exceedance resolution cannot go below 0.02. It is reported as measured.

## Where the frozen analysis plan lives

`config.json` is the single place where hyperparameters are set, and its legacy-
named `preregistration` block records the internally frozen design. No immutable
third-party registry holds that plan; the repository history is its only date
evidence, so this package makes no preregistration claim. Scientific decisions
that must not be renegotiated by anyone re-running this are:

- censoring of front-brake pressure at **55.76 bar in every session**;
- folds are **leave-one-boot-segment-out**, groups `session#boot_id`;
- the front-brake reference is the 95th percentile of censored pressure from
  **training acquisition segments only**, recomputed in every outer and inner fold;
- each outer-fold decision threshold maximises balanced accuracy on predictions
  collected from **inner out-of-fold training segments only**;
- the frozen permutation null permuted the day label **within each corner**;
  it was WITHDRAWN as invalid and replaced by two reference distributions
  (episode shuffle, anticonservative; whole-segment shuffle, cluster-preserving),
  neither of which is a p-value;
- `D_k = -S_k` is the oriented score, and `H = mean(two largest D_k) − median(D_k)`;
- the rank criterion is `m = 2` of the top `k = 3` of `D_k`, and it is **not
  evaluable** on this corpus;
- the MDE injects a roll **reduction** and a corner enters the ranking only with
  at least two **distinct** episodes per day after resampling;
- the resulting combinatorial ceiling, $\binom{7}{2}/\binom{10}{2}=0.4667$,
  bounds the true conditional firing probability. It does not bound each finite
  Monte Carlo estimate. With 400 simulations under each of five seeds, the
  scaled-$n=30$ diagnostic gives 969/2000 = 0.4845 and an exact 95% binomial
  Monte Carlo interval [0.4624, 0.5067]. The estimate is not clipped. This
  interval conditions on the realised corpus and simulation design; it is not
  uncertainty across physical days or riders.

Three provisions of the frozen plan were found to be wrong during execution and
were corrected: the ranking direction, the inference attached to `H`, and the
rankability test inside the MDE simulation. Each is recorded in `config.json`
under `preregistration.corrections_after_freezing` with the frozen text, the
correction and the reason. `tests.py::frozen_plan_corrections_are_recorded`
asserts that the record exists.

## Declared post-hoc sensitivities, and why they live in their own file

`round4_audits.py` computes four sensitivities that were asked for after the
frozen results were seen: robust alternatives to the Cohen's `d` of the corner
contrast, a fifth cadence arm on the vertical-acceleration channel, a flexible
learner on the missingness-only feature set, and the missingness baseline over
the whole 27-cell sensitivity grid.

They are deliberately kept out of the frozen pipeline rather than folded into
it. `run_all.py` calls `round4_audits.run` once, after the aggregate is already
written, and nothing in the aggregate, in any per-seed file or in any figure
reads `results/round4_audits.json`. Deleting that file and re-running leaves
every headline of the manuscript bit-identical; only the manuscript's post-hoc
subsection would fail to typeset, which is the intended failure mode.

The separation is the scientific point, not a packaging convenience:

- **Cohen's `d` remains the published estimator for the corner contrast.** The
  robust arms are reported beside it because a reader is entitled to know
  whether a less noise-sensitive estimator would have ordered the corners
  differently. Swapping the estimator after seeing which answer it gives is the
  practice the manuscript is about, and it is not done here.
- **The vertical cadence arm is a fifth arm, not a replacement for the frozen
  four.** It has no update-flow variant because both vertical features are grid
  statistics, so an update-flow estimand would have nothing to act on.
- **The flexible learner scores below the frozen linear baseline**, and is
  reported anyway. Only 4 of the 10 presence indicators vary on this corpus, and
  they vary between acquisition segments rather than inside them, so the
  comparison is a weak test of the model class and is described as one.
- **The grid recomputation costs about three minutes per seed**, which is why it
  is computed rather than declined; the earlier text that declared it not
  recomputed has been replaced by the range it actually takes.

`features.py` gained one argument for the vertical arm, `vacc_override`. When it
is `None` --- which is every path the frozen analysis takes --- the function
behaves exactly as it did before the argument existed, and
`tests.py::vacc_override_is_inert_when_absent` asserts that.

## Clock of the day-(a) session

The logged timestamps of `navarra_telemetry` (and of both circuit-B sessions) are
stretched by 550/64 = 8.594: the ECU runtime counter advances 0.1164 s per logged
second there, against 1.000 s in the two day-(b) archives. `run_all.py` and the
audits up to `revision_r1_audits.py` use the timestamps as deposited, so every
day-(a) duration, cadence and roll rate they report is in logged time.
`revision_r2_audits.py` repeats the main analysis with `ts` multiplied by 64/550:
AUC 0.897 instead of 0.990, presence-only 0.718 instead of 0.926, duration alone
0.454 instead of 0.857. Rescale `ts` before reusing these sessions.

## Analyses added in the second revision

`revision_r2_audits.py` writes `results/revision_r2_audits.json`: the model on the
two features whose channels share the logged cadence (x4, x7), brake fractions per
archive and pooled with one denominator, the logger-clock ratio per segment, and the
clock-corrected analysis. `run_all.py` calls it last; alone it takes about eight
minutes on one core.

## Analyses added in the first revision

`revision_r1_audits.py` writes `results/revision_r1_audits.json`. It answers the
first-round review with the frozen detector unchanged: retained segments and
episodes per class, riding time and laps per day, the longest episodes and
their largest roll-update gaps, a maximum-gap (staleness) criterion, all 84
segment-level relabellings with the nested detector refitted for each, paired
folds that hold out one segment of each day, the presence indicators by
mechanism, a model restricted to x4-x7 (x5 and x6 do differ in cadence; see the
second revision), the
uncensored brake distribution, the wheel-speed ratio under front/rear time
shifts, and a phase-tolerance sweep of the corner indexing. `run_all.py` calls
it after the round-4 audits; it can also be run alone in about three minutes.

## Fold key and legacy alias

The canonical result is `detector.leave_one_boot_segment_out`. The aggregate
also retains `detector.loso` as a backward-compatible alias for older readers;
it does **not** mean leave-one-session-out. True leave-one-session-out is not
evaluable: day (a) contributes one session, so holding it out leaves a
single-class training set, while holding out another session leaves a
single-class test set. See `detector.leave_one_session_out` for that explicit
status and reason.

## Files

| file | what it is |
|---|---|
| `config.json` | every hyperparameter, the frozen analysis plan, and the three recorded departures from it |
| `index_corners.py` | episodes and corner identity without GPS or wall clock |
| `features.py` | the ten per-episode sub-limit indices |
| `evaluate.py` | detector, four cadence controls, contrast, same-day controls, MDE |
| `round3_audits.py` | round-3 audits: physical-scale contrast, decimation loss, contrast under the cadence arms, corner-indexing parameter sweep |
| `round4_audits.py` | round-4 **declared post-hoc** sensitivities: robust estimators for the corner contrast, the vertical-acceleration cadence arm, a flexible learner on the missingness feature set, and the missingness baseline over the whole sensitivity grid. Nothing here feeds the frozen pipeline; see below. |
| `run_all.py` | one-command orchestrator; writes aggregate and regenerates figures |
| `generate_figures.py` | every figure, from the results and the data |
| `requirements.txt` | pinned to the environment that produced the results |
| `LICENSE` | MIT, the licence the manuscript declares for this package |

No decoder for the manufacturer's raw log format is included. The package
starts from the decoded `samples.csv.gz` / `updates.csv.gz` of the deposits,
which is the published form of the corpus, and nothing reported in the
manuscript requires an earlier stage.
