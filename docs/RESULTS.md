# Manuscript reference results

These are reported values from the 2026 manuscript and its reference experiment artifacts, not results recomputed while preparing this public release. Accuracies are percentages. Keep model, preprocessing, cohort, split and training budget together when comparing numbers.

## Baselines and contrastive comparison (P)

| Recipe | Validation | Test | Input |
| :-- | --: | --: | :-- |
| Handcrafted RBF-SVM | 39.67 | 39.72 | 406 features, strict + gravity |
| Handcrafted random forest | 35.95 | 37.85 | Same |
| Handcrafted XGBoost | 40.96 | 42.23 | Same; strongest reported handcrafted test result |
| MiniRocket + PCA(256) + RBF-SVM | 54.04 | 52.64 | Legacy sequence preprocessing |
| Legacy transformer | 56.75 | 55.67 | Legacy sequence preprocessing |
| Legacy transformer, no positional encoding | 35.67 | 35.97 | Same legacy input |
| Aligned transformer (selected baseline) | 60.29 | 57.74 | Aligned, filtered, unstandardized per-record input |
| Baseline + augmentation | 59.65 | 57.67 | Same corrected input |
| SimCLR pretraining | 57.65 | 56.49 | Same corrected input |
| SupCon, cross-model positives | 59.65 | 57.58 | Same corrected input |
| SupCon, manual negative pairs | 59.83 | 56.69 | Same corrected input |
| SupCon, online hard negatives | 58.97 | 57.61 | Same corrected input |

“—” means not tabulated here, not an inferred or zero result. One training seed (2026) for these rows. Selected P top-3 accuracy: 82.64%; macro-F1: 57.77%. Legacy and corrected rows differ in preprocessing and, for the transformer, learning rate; their difference is not a clean single-factor ablation. The positional comparison is within the legacy recipe only.

SupCon uses labels and is **supervised** contrastive learning, not label-free SSL. “Cross-device” in the configuration means cross-**phone-model** positives. It does not itself enforce model-disjoint evaluation. Pretraining adds compute: these are not compute-matched comparisons with the supervised baseline.

## Sensor ablation on one common five-sensor cohort

All six arms use the same 19,251 eligible recordings from 474 participants and a handcrafted RBF-SVM.

| Sensors | Test accuracy |
| :-- | --: |
| Gyroscope | 32.99 |
| Accelerometer (nacc) | 25.86 |
| Linear acceleration (lacc) | 24.76 |
| nacc + lacc + gyro | 38.23 |
| Strict set + gravity | 40.17 |
| Strict set + magnetometer | 37.49 |

Do not compare a single-sensor extraction's larger eligible population with this common-cohort ablation as though only the sensor changed. Gravity is exported as a scalar in this dataset; the four-sensor representation has 14 channels, not 16.

## Protocol comparison

| Protocol | New people? | New phone models? | Train / validation / test | Test accuracy | 95% interval |
| :-- | :--: | :--: | :-- | --: | :-- |
| P, original participant holdout | Yes | Not enforced | 13,794 / 2,798 / 3,036 | 57.74 | [54.31, 61.18] |
| S, shared models | Yes | No | 8,602 / 2,447 / 2,593 | 54.80 | [50.57, 58.69] |
| M, mixed recordings | No | No | 8,602 / 2,447 / 2,593 | 56.69 | [54.15, 59.22] |
| U, whole model holdout | Yes | Yes | 8,647 / 2,387 / 2,608 | 57.71 | [53.10, 61.59] |

Intervals resample participants for P/S/M and phone models for U, conditional on each trained model. S/M/U share 13,642 recordings, 333 participants and 49 phone models; U has 32/8/9 models per split. P covers 481 participants and 165 models. M has 323 test participants, 322 of whom also occur in training. It is a deliberate overlap comparison, not unseen-user generalization.

## Three training seeds, same split

Seeds: 2026, 2027, 2028. Values are mean ± sample standard deviation; these do not measure uncertainty across different group partitions.

| Protocol / input | Validation | Test |
| :-- | --: | --: |
| P baseline | 60.91 ± 1.26 | 57.75 ± 1.14 |
| P + derivatives | 60.85 ± 0.20 | 58.48 ± 0.54 |
| P + derivatives + integrals | 60.50 ± 1.14 | 58.54 ± 0.56 |
| P + duration context | 61.25 ± 1.90 | 58.54 ± 1.19 |
| U baseline | — | 58.77 ± 0.95 |
| U + derivatives + integrals | — | 58.13 ± 0.07 |

U paired difference: −0.64 percentage points, phone-cluster 95% interval [−2.23, 0.37]. Integrals are drift-prone motion proxies, not measured physical velocity. P's historical integral arm also carried an identically zero portrait-orientation context; the public recipe omits that constant context (see the reproduction note).

## Native-motion strata and filtering (U)

Motion groups use native, timestamp-weighted linear-acceleration and gyroscope RMS. Thresholds and empirical distributions are fitted on training data only, then reused unchanged on validation/test. Low motion is an observed signal property, **not** an inferred posture label.

| Test subset, all-data training | Three-seed mean accuracy |
| :-- | --: |
| Low motion | 57.54 |
| Medium motion | 64.65 |
| High motion | 54.81 |

On the identical non-low-motion test subset (1,688 recordings; 64.72% coverage):

| Training population | Three-seed mean accuracy |
| :-- | --: |
| All training recordings | 59.44 |
| Remove low-motion training recordings | 57.17 |
| Random removal, matched by participant × digit counts | 55.57 |

Low-motion removal minus all-data training: −2.27 percentage points, paired phone-cluster interval [−3.58, −1.43]. Compare predictions on the **same retained test IDs**; changing the test population alone cannot establish a training improvement. The random control isolates reduced training size/composition from the selected motion property. Motion effects are non-monotonic and support-state claims are unsupported.

## Acquisition controls and interpretation

- The deliberately unsafe chronology control reaches 99.72% test accuracy. It is not a motion-only result and is never a candidate attack model.
- The original four-sensor cohort has median native rate 196.51 Hz; 1.72% of training strokes have a native gap exceeding 10% of a sensor window. A 128-point representation does not restore missing bandwidth or fill gaps with real observations.
- All supplied recordings report portrait orientation; no useful orientation comparison is claimed.
- The study establishes digit-related information under oracle segmentation and fixed acquisition order. It does not isolate handwriting mechanics from every possible indirect task-phase cue, determine whether the phone was held or supported, or demonstrate arbitrary-password recovery.
