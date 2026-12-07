# Reproducing the manuscript

Run everything from the repository root after `python -m pip install -e '.[ml,dev]'`.
Commands below do real training; the synthetic tests do not require HuMIdb.
Paths in single quotes containing `<...>` are placeholders: replace them with
the actual directory printed by the preceding command. Do not select the newest
directory blindly if several experiments run concurrently.

The recipes freeze seed 2026 unless a three-seed comparison is explicitly shown.
They do not launch broad tuning sweeps. Keep output directories intact: source,
configuration, checkpoint and input checksums are checked before evaluation.
Only load trusted checkpoints and joblib files.

## Experiment map

| Manuscript experiment | Entry point / recipe |
| :-- | :-- |
| Cohort, oracle crop, shared alignment and filtering | `run_paper_experiments.py extract --recipe aligned` |
| Acquisition rate/gap audit | `audit_sequence_preprocessing.py` |
| Handcrafted baselines | `run_paper_experiments.py classical` |
| Common-cohort sensor ablation | `run_paper_experiments.py sensor-ablation` |
| Unsafe chronology control | `run_paper_experiments.py chronology` |
| Legacy MiniRocket and position comparison | `legacy` extraction; MiniRocket and transformer scripts |
| Selected corrected transformer P | `run_motion_transformer.py` + aligned configuration |
| Augmentation and contrastive rows | `run_contrastive_ablation.py` |
| Paired validation intervals, pair diagnostics | `summarize_contrastive_ablation.py` |
| S/M/U protocol table | `run_digit_protocol_comparison.py` |
| Three-seed derived channels / duration | `run_motion_context_ablation.py` |
| Paired derived-channel intervals | `analyze_motion_context_pairs.py` |
| Motion-stratum and removal tables | `run_digit_motion_strata.py` |
| Cohort counts, participant/session spread, pair errors, low-motion diagnostics | `report_paper_statistics.py` |
| Figures 1–3 | `make_paper_figures.py` |

The HuMIdb layout, file formats and exclusion rules are described in the
[data interface guide](DATA.md).

The numerical package is shared implementation, not a catalogue of every
experiment its helper functions could support. The public reproduction scope is
the recipes in this guide.

## 1. Prepare private data and extractions

```bash
DATA_ROOT=/path/to/HuMI
python scripts/run_paper_experiments.py extract --recipe aligned --data-root "$DATA_ROOT"
ALIGNED='output/paper/extractions/<printed-aligned-directory>'
```

The expected full-data aligned cohort has **19,628 recordings, 481 participants**.
Its frozen P split has 13,794/2,798/3,036 train/validation/test recordings. Split
assignment is made over the original 599 participant folders before eligibility
filtering. Do not recreate a random split over the filtered table.

Each extraction contains `features.csv`, `feature_catalog.csv`, QA and summary
files, `subject_split.json`, resolved configuration and timestamped events. Aligned
and legacy extractions also contain a `sequences/` tensor/manifest/audit bundle.
The raw dataset is not modified. Exact filenames are listed in the output artifact.

| Recipe | Sensors | Sequence treatment | Intended use |
| :-- | :-- | :-- | :-- |
| `aligned` | nacc, lacc, gyro, gravity | Shared overlap; anti-alias filtering; 128 points; no per-record standardization | Corrected transformer and metadata for its protocols |
| `legacy` | Same | Independent sensor timelines; interpolation only; per-sample z-score | Historical MiniRocket and positional ablation |
| `five-sensor` | Strict set + gravity + magnetometer | No tensor required | Same-cohort handcrafted sensor comparison |
| `accelerometer` | nacc | No tensor required | Historical acquisition-chronology control |

Handcrafted features in these recipes retain the **historical unfiltered 50-Hz
interpolation**, separately from tensor filtering. Changing this would make a new
experiment, not reproduce the published classical rows. The corrected model fits
its channel standardization only on the current training partition.

```bash
python scripts/audit_sequence_preprocessing.py --features "$ALIGNED"
```

This acquisition diagnostic reads **training** signal distributions only.

## 2. Corrected transformer and the original P test

```bash
python scripts/run_motion_transformer.py --features "$ALIGNED" \
  --config configs/experiments/digit_aligned_transformer_rtx2080.json --device cuda
P_RUN='output/digit_motion_study/transformers/<printed-model-directory>'
```

The model has 2 encoder layers, 4 attention heads, width 64, feed-forward width
256, dropout 0.15, 8-sample patches and stride 4. It jointly self-attends over
sensor/patch tokens with sinusoidal positions and sensor embeddings; there is no
separate cross-attention module. A 128-point stroke produces 31 tokens per sensor.

AdamW uses learning rate 0.0003, weight decay 0.01, label smoothing 0.05,
batch size 64 and mixed precision on CUDA. An inner participant-disjoint subset
of the outer training partition selects the epoch count (maximum 40, patience 8),
then the model is freshly fitted on all outer training data. The reference P
model selected 31 epochs. Training writes train/validation metrics, never test.

To open a **single, preselected** checkpoint without retraining:

```bash
sha256sum "$P_RUN/checkpoint.pt"
# Copy the printed hash, freezing the checkpoint BEFORE evaluating test.
CHECKPOINT_SHA='<printed-64-character-sha256>'
python scripts/evaluate_motion_final_test.py --run "$P_RUN" \
  --checkpoint-sha256 "$CHECKPOINT_SHA" --confirm-final-test --device cuda
P_TEST='<printed-final-test-artifacts-directory>'
```

The exclusive test-opening ledger prevents accidental reuse of the same output
root. It is a workflow safeguard, not a security boundary. Do not delete it or
vary output roots to tune against test results. This reproduces the original
selected-model workflow; the public paper's test results are already known, so
a new execution is a reproduction, not newly blinded confirmatory evidence.

## 3. Classical models and sensor comparison

```bash
python scripts/run_paper_experiments.py classical --features "$ALIGNED" --evaluate-test
```

This runs RBF-SVM (`C=10`, `gamma=scale`), random forest (500 trees,
`max_features=sqrt`) and XGBoost (400 trees, depth 4, learning rate 0.05).
All use training-fitted imputation/scaling and the same frozen P split; only
handcrafted motion columns enter the estimators. Phone metadata, chronology and
touch coordinates are not input features. Omit `--evaluate-test` for development
only; use `--model handcrafted-rbf-svm` (repeatable) to restrict the model list.

```bash
python scripts/run_paper_experiments.py extract --recipe five-sensor --data-root "$DATA_ROOT"
FIVE='output/paper/extractions/<printed-five-sensor-directory>'
python scripts/run_paper_experiments.py sensor-ablation --features "$FIVE" --evaluate-test
```

The six RBF-SVM arms select columns from **one** five-sensor extraction
(19,251 recordings / 474 participants), keeping cohort and splits unchanged.

The intentionally invalid acquisition shortcut has its own labelled command:

```bash
python scripts/run_paper_experiments.py extract --recipe accelerometer --data-root "$DATA_ROOT"
ACCEL='output/paper/extractions/<printed-accelerometer-directory>'
python scripts/run_paper_experiments.py chronology --features "$ACCEL" --evaluate-test
```

It uses explicit chronology controls, not digit-motion evidence. Never include
this model in a leaderboard of motion-only attack accuracy.

## 4. Historical sequence and positional comparisons

```bash
python scripts/run_paper_experiments.py extract --recipe legacy --data-root "$DATA_ROOT"
LEGACY='output/paper/extractions/<printed-legacy-directory>'
python scripts/audit_sequence_preprocessing.py --features "$ALIGNED" --reference "$LEGACY"
python scripts/run_paper_experiments.py minirocket --features "$LEGACY" --evaluate-test
python scripts/run_motion_transformer.py --features "$LEGACY" \
  --config configs/experiments/digit_transformer_rtx2080.json --device cuda
LEGACY_RUN='output/digit_motion_study/transformers/<printed-legacy-model>'
python scripts/run_motion_transformer.py --features "$LEGACY" \
  --config configs/experiments/digit_transformer_rtx2080.json --position none --device cuda
NO_POSITION_RUN='output/digit_motion_study/transformers/<printed-no-position-model>'
python scripts/evaluate_paper_comparisons.py --run "$LEGACY_RUN" --run "$NO_POSITION_RUN" \
  --authorize-retrospective-test --device cuda
```

MiniRocket uses 9,996 kernels (maximum 32 dilations), training-fitted PCA with
256 components and RBF-SVM (`C=10`). Its feature transform and reduction do not
fit on validation/test. This can use considerable CPU memory; run serially.
The historical transformer configuration uses learning rate **0.001**, unlike
the corrected 0.0003 recipe. Both position arms must use the same legacy input.

## 5. Augmentation and contrastive pretraining

```bash
python scripts/run_contrastive_ablation.py --features "$ALIGNED" \
  --config configs/experiments/digit_hard_negatives_rtx2080.json \
  --variants baseline augmented simclr supcon supcon_pairs supcon_hard \
  --seeds 2026 --device cuda
CONTRASTIVE='output/digit_motion_study/contrastive_studies/<printed-study-directory>'
python scripts/summarize_contrastive_ablation.py --study "$CONTRASTIVE"
python scripts/evaluate_paper_comparisons.py --study "$CONTRASTIVE" \
  --authorize-retrospective-test --device cuda
COMPARISONS='output/paper/comparisons/<printed-comparisons-directory>'
```

`summarize_contrastive_ablation.py` reads validation predictions only. It
writes paired participant-bootstrap intervals between all arms, such as SupCon
minus baseline (−0.64 points, [−2.48, 1.30] in the paper), and validation
errors within the declared digit pairs.

The runner freezes all six arms before training. Its baseline is the corrected P
recipe above; running it again is unnecessary if you only need one P checkpoint,
but keeping it in the suite makes the comparison self-contained. Test evaluation
loads each saved checkpoint, checks reproduced validation probabilities and
records the full checkpoint list/hashes before scoring. It does not retrain or
select a test winner.

- **Augmented:** synchronized non-wrapping shifts of up to 2 samples; small noise
  with scale 0.01 times training-channel variability; recomputed magnitudes.
- **SimCLR:** two views of one recording are positive, other recordings negative;
  no digit labels in the contrastive objective.
- **SupCon:** additionally uses same-digit positives across phone-model strings;
  different digits are negative. Same-digit examples excluded by the domain rule
  are ignored rather than made false negatives.
- **Manual negative pairs:** weights 4:9, 6:8, 3:6 and 1:7 by 2. These are declared
  hypotheses, not chosen from test confusions. Online hardness is disabled.
- **Online hard negatives:** weights minibatch negatives by detached cosine
  similarity with beta 2. Manual-pair weights are disabled.

Contrastive arms use 10 pretraining epochs per fitting stage, temperature 0.1,
projection dimension 64, followed by supervised fine-tuning. SupCon is supervised,
and additional pretraining compute must be acknowledged. The base JSON contains
both negative settings, but the suite activates them in **separate** arms.

## 6. Matched S/M protocols and whole-phone U

Use the unaugmented corrected P run above as the **recipe and epoch-budget source**,
not as pretrained weights. Each model below trains from scratch.

```bash
python scripts/run_digit_protocol_comparison.py prepare --source-run "$P_RUN"
SM_SUITE='output/digit_motion_study/protocol_comparisons/<printed-matched-suite>'
python scripts/run_digit_protocol_comparison.py extend-phone --suite "$SM_SUITE"
U_SUITE='output/digit_motion_study/protocol_comparisons/<printed-phone-suite>'
python scripts/run_digit_protocol_comparison.py run --suite "$SM_SUITE" \
  --authorize-exploratory-repartition --device cuda
python scripts/run_digit_protocol_comparison.py run --suite "$U_SUITE" \
  --authorize-exploratory-repartition --device cuda
python scripts/summarize_digit_protocols.py --suite "$SM_SUITE" --phone-suite "$U_SUITE"
```

These runners score validation/test after fitting, hence the explicit retrospective
authorization. The expected common cohort is 13,642 recordings / 333 participants /
49 phone models. S holds out people within model; M permutes S assignments within
model × digit to preserve counts; U assigns whole phone models. U's counts are
close to, but not exactly equal to, S/M. Group allocation seed remains 2026.
The protocol report covers S/M/U; P's separately frozen evaluation is in its own
test-opening directory and appears alongside them in the manuscript reference table.

If a new P training run selects a different epoch count, this script intentionally
inherits that count. To reproduce the published S/M/U exactly, first confirm
`selected_epochs=31`; otherwise report the budget difference rather than silently
calling it the published recipe.

## 7. Three-seed derivatives, integrals and duration

```bash
python scripts/run_motion_context_ablation.py prepare --features "$ALIGNED" \
  --config configs/experiments/digit_context_derivatives_rtx2080.json \
  --arm baseline --arm derivatives --arm derivatives_integrals --arm duration_control \
  --seeds 2026 2027 2028
P_CONTEXT='output/digit_motion_study/context_ablation/<printed-P-suite>'
python scripts/run_motion_context_ablation.py run --suite "$P_CONTEXT" --device cuda
python scripts/run_motion_context_ablation.py test --suite "$P_CONTEXT" \
  --authorize-retrospective-test --device cuda
python scripts/run_motion_context_ablation.py summarize --suite "$P_CONTEXT"
python scripts/analyze_motion_context_pairs.py --suite "$P_CONTEXT" --cluster-column subject_id

python scripts/run_motion_context_ablation.py prepare --features "$ALIGNED" \
  --config configs/experiments/digit_context_derivatives_rtx2080.json --phone-suite "$U_SUITE" \
  --arm baseline --arm derivatives_integrals --seeds 2026 2027 2028
U_CONTEXT='output/digit_motion_study/context_ablation/<printed-U-suite>'
python scripts/run_motion_context_ablation.py run --suite "$U_CONTEXT" --device cuda
python scripts/run_motion_context_ablation.py test --suite "$U_CONTEXT" \
  --authorize-retrospective-test --device cuda
python scripts/run_motion_context_ablation.py summarize --suite "$U_CONTEXT"
python scripts/analyze_motion_context_pairs.py --suite "$U_CONTEXT" --cluster-column phone_model
```

All arms use fixed 31-epoch supervised training, unchanged encoder depth/heads and
no augmentation or pretraining. Derivatives add linear-acceleration jerk and
gyroscope angular acceleration (20 channels total); integrated linear acceleration
adds three more (23 total). Derivatives/integrals use timestamp-derived duration,
so the duration-context arm checks a relevant side channel. Integrals are not
ground-truth velocity and cannot remove unobserved bias or initial-condition error.

Historical P's derivative+integral arm also included a constant, standardized-zero
portrait-orientation context. The public default omits that uninformative input.
The compatibility arm `orientation_derivatives_integrals` is retained solely to
recreate that historical implementation: substitute it for `derivatives_integrals`
in P if checking bit-level recipe differences. U uses the no-orientation arm.
Do not interpret constant portrait context as a measured orientation benefit.

## 8. Native-motion strata and removal controls (U)

```bash
python scripts/run_digit_motion_strata.py prepare --features "$ALIGNED" \
  --phone-suite "$U_SUITE" --data-root "$DATA_ROOT" --seeds 2026 2027 2028
MOTION='output/digit_motion_study/motion_stratification/<printed-motion-suite>'
python scripts/run_digit_motion_strata.py run --suite "$MOTION" --device cuda
python scripts/run_digit_motion_strata.py test --suite "$MOTION" \
  --authorize-retrospective-test --device cuda
python scripts/run_digit_motion_strata.py summarize --suite "$MOTION"
```

Preparation reads original timestamped signals to compute time-weighted dynamic
linear-acceleration RMS and gyroscope RMS, not a z-scored/resampled amplitude.
Training empirical distributions and thresholds define low/medium/high motion;
they are applied unchanged to the other splits. Uncertain QA cases remain an
explicit group. The all-data, no-low-motion and random-count-matched arms preserve
the original U group assignments and run three training seeds each.

Compare full-test and retained-test coverage separately, and compare all three
models on identical retained IDs. Do not force equal removal percentages using
separate validation/test quantiles: that would change the train-defined meaning
of low motion. Random removal matches no-low counts by training participant ×
digit, using its own frozen seed. Reports include confusion matrices, motion-bin
accuracy, sample coverage and paired phone-cluster differences.

## 9. Statistics quoted in the text and figures

Both scripts read saved artifacts only. They do not fit models or open a test.

```bash
python scripts/report_paper_statistics.py \
  --extraction "$ALIGNED" --extraction "$ACCEL" --extraction "$FIVE" \
  --final-test "$P_TEST" --motion-suite "$MOTION" --comparisons "$COMPARISONS"
```

This prints, as JSON:

- the cohort counts of each extraction (599 folders, 24,840 digit recordings,
  19,628 / 24,556 / 19,251 eligible recordings);
- the correlation between the mean gravity value and the mean accelerometer
  x axis (0.99);
- the per-participant and per-session accuracy of the frozen P test (all 75
  participants above 20%, 69.3% at or above 50%, sessions from 56.11% to
  60.56%);
- the low-motion diagnostics on U (median gyroscope RMS 0.127 rad/s, 8.9% near
  horizontal screens, median durations 0.84 s and 0.68 s for low and high motion);
- the test errors within the declared digit pairs for each contrastive arm
  (171 for SupCon and 165 with pair weighting).

```bash
MOTION_REPORT="$MOTION/<printed-report-directory>"
python scripts/make_paper_figures.py --data-root "$DATA_ROOT" --extraction "$ALIGNED" \
  --final-test "$P_TEST" --phone-context "$U_CONTEXT" --motion-report "$MOTION_REPORT"
```

The figures are written to `output/paper/figures/` as PDF and PNG. Fig. 1 uses
the recording `077/Sesion3/FINGER_5` by default (`--example` changes it). Fig. 2
pools the three U baseline seeds of the U context suite, and Fig. 3 reads the
motion report `results.csv`.

## Artifacts, uncertainty and release checks

Model runs contain configuration/provenance JSON, UTC event logs, checkpoints,
prediction tables, metrics and figures; suites additionally contain immutable
assignments, input checksums and source snapshots. Paths differ by runner, so use
the directory printed at completion. Figure generation is non-interactive and
uses light backgrounds.

Participant bootstrap intervals apply to P/S/M; use phone-model clusters for U.
For paired comparisons retain sample and training-seed pairing. Three training
seeds on one split do **not** establish robustness across new group partitions.

```bash
python -m pytest
python -m ruff check src scripts tests
```

Tests cover parsing, segmentation, filtering/alignment, split isolation,
contrastive masks/augmentations, derivative/integral construction, motion strata,
protocol assignment, checkpoint evaluation and public command recipes using
synthetic data. CUDA-specific tests skip on CPU-only hosts. Full reported scores
require local access to the same dataset copy and actual model training; no
precomputed private data are bundled to make CI appear to reproduce them.
