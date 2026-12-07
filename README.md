# Handwritten digit leakage from smartphone motion

<p align="center">
  <img src="assets/observation_pipeline.png" alt="Observation pipeline: motion sensors recorded during handwriting, signal conditioning, and digit classification" width="100%">
</p>

Reproduction code for the paper **Handwritten Digit Leakage from Smartphone Motion Sensors Across Unseen Users and Phone Models**, by Constantino Álvarez Casado, Erkka Rantahalvari, Matteo Pedone, Matti Matilainen, Manuel Lage Cañellas, Le Nguyen, Simo Hosio, Olli Silvén and Miguel Bordallo López.

**Repository and code:** Constantino Álvarez Casado, with assistance from ChatGPT Codex and Claude Opus 5.

**Paper:** preprint available at [arXiv:2609.32117](https://arxiv.org/abs/2609.32117) (2026).

Can smartphone motion reveal which digit a person writes on the screen? This repository measures that leakage in HuMIdb using accelerometer, linear-acceleration, gyroscope and gravity signals. It contains the experiments reported in the manuscript—not the wider exploratory research workspace.

## Main findings

| Evaluation | Test accuracy |
| :-- | --: |
| Participant holdout, frozen selected transformer (P) | 57.74% |
| New participants, known phone models (S) | 54.80% |
| Mixed recordings, overlapping people and models (M) | 56.69% |
| New participants **and** new phone models (U), one seed | 57.71% |
| U, three training seeds | 58.77 ± 0.95% |

Chance is 10%. The ± value is the standard deviation across training seeds, **not** a confidence interval. P uses the full eligible cohort; S/M/U use a smaller, common cohort and are not a ranking of protocol difficulty. Only the original frozen P test was confirmatory; the other comparisons are retrospective.

Simple augmentation and contrastive pretraining did not improve the selected baseline. Derivative/integral channels did not improve U consistently. Removing low-motion recordings reduced accuracy on the same retained test recordings: 59.44% for all-data training versus 57.17% after low-motion removal. Low motion is **not** a ground-truth label for a phone resting on a table.

See [reference results and interpretation](docs/RESULTS.md) for details.

## Install

Use Python **3.12**. Run commands from this repository's root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[ml,dev]'
python -m pytest
```

The models were developed for an **RTX 2080 (8 GB)**, using PyTorch 2.8.0, mixed precision and batch size 64. Install a PyTorch build compatible with your CUDA driver; `--device cpu` also works, more slowly. [requirements-paper.txt](requirements-paper.txt) records direct dependency versions from the reference environment; it is not a complete lockfile. The package retains the `humidb_research` import namespace for compatibility with its tested numerical implementation.

## Data

The experiments use the handwriting task of [HuMIdb](https://github.com/BiDAlab/HuMIdb) [(Acien et al., 2021)](https://doi.org/10.1016/j.engappai.2020.104058). The database is licensed by its authors: sign their license agreement and request access as described in the HuMIdb repository. This repository does **not** distribute the dataset, personal metadata, participant-level predictions, split membership or trained checkpoints. Dataset rights are separate from the MIT code license.

Point `--data-root` at the directory containing the participant folders, keeping the original layout:

```text
HuMI/<participant>/info.json
HuMI/<participant>/Sesion<n>/FINGER_<digit>/f_<digit>_touch.csv, swipe.csv
HuMI/<participant>/Sesion<n>/FINGER_<digit>/SENSORS/sensor_{nacc,lacc,gyro,grav,magn}.csv
```

Only the four motion streams (accelerometer, linear acceleration, gyroscope, gravity) enter the classifiers. The magnetometer is used only in the five-sensor comparison. Touch events are used **only to define and check the drawing interval**, not as classifier input. This is an oracle-segmented experiment, not an end-to-end sensor-only attack. From `info.json`, only the phone model and screen and canvas sizes are read. The phone model defines partitions and never enters a classifier.

The [data interface guide](docs/DATA.md) covers file formats, the parsing code, exclusion rules and expected cohort counts.

## Quick start: aligned transformer

```bash
# Extract once; prints the timestamped extraction directory.
python scripts/run_paper_experiments.py extract \
  --recipe aligned --data-root /path/to/HuMI

# Replace the placeholder with that printed directory.
ALIGNED='output/paper/extractions/<timestamp>-paper-aligned-<hash>'
python scripts/run_motion_transformer.py \
  --features "$ALIGNED" \
  --config configs/experiments/digit_aligned_transformer_rtx2080.json \
  --device cuda
```

Training scores development partitions only. The printed validation accuracy is **not** test accuracy. Freeze the configuration/checkpoint before explicitly opening the test; the [reproduction guide](docs/REPRODUCING.md) gives the command and the retrospective comparison workflow.

`--features` denotes a reusable extraction directory. Deep learning reads its **128-point multichannel signal tensors**, not the handcrafted feature columns. The corrected recipe aligns sensors to their shared time interval and applies anti-alias filtering before downsampling. Legacy preprocessing is retained separately only to reproduce the manuscript's historical comparisons.

## Reproduce the paper

The [step-by-step guide](docs/REPRODUCING.md) covers:

- RBF-SVM, random forest and XGBoost handcrafted baselines; common-cohort sensor ablations.
- MiniRocket + PCA + SVM and the legacy positional-encoding ablation.
- Aligned sensor-patch transformer; augmentation, SimCLR, SupCon and weighted negatives.
- P/S/M/U evaluation protocols; three-seed derivative/integral and duration controls.
- Native-motion strata, low-motion removal and sample-count-matched random removal.
- Explicit chronology shortcut control, acquisition-rate/gap audit and uncertainty estimates.
- Paired validation intervals of the contrastive variants, statistics quoted in the text, and the three paper figures.

Runs save UTC timestamps, configurations, split/tensor hashes, provenance, metrics, predictions and light-background figures beneath git-ignored `output/`. Some scripts also save source snapshots. Keep those artifacts private unless their participant-level contents have been reviewed for release.

```text
configs/       Dataset configuration and fixed model recipes
scripts/       Extraction, training, evaluation and reporting entry points
src/           Shared preprocessing, model and evaluation implementation
tests/         Synthetic regression tests; no HuMIdb download required
docs/          Data interface, reproduction instructions, reference results and limitations
assets/        Manuscript observation-pipeline figure
```

## Scope and limitations

The target is ten handwritten digits, not PIN entry or arbitrary typing. Digit order is fixed (0–9), drawing boundaries come from touch, and each participant used one physical phone. Model-disjoint evaluation tests new **phone model strings**, not device-independent causality. Support/posture is unannotated. Chronology is excluded from motion classifiers, but indirect acquisition shortcuts can remain. Results therefore describe leakage under these acquisition conditions, not demonstrated recovery of unconstrained real-world passwords.

The repository contains only the experiments reported in the paper. Tests and packaging checks are not a substitute for rerunning the full dataset. The listed accuracies are manuscript reference values, not newly produced release-validation results.

## Citation

Please cite the paper when using this code. The preprint is available at [arXiv:2609.32117](https://arxiv.org/abs/2609.32117). [CITATION.cff](CITATION.cff) supplies the citation metadata for GitHub, and [citation.bib](citation.bib) holds the same entry.

```bibtex
@article{casado2026handwritten,
  title={Handwritten Digit Leakage from Smartphone Motion Sensors Across Unseen Users and Phone Models},
  author={Casado, Constantino {\'A}lvarez and Rantahalvari, Erkka and Pedone, Matteo and Matilainen, Matti and Ca{\~n}ellas, Manuel Lage and Nguyen, Le and Hosio, Simo and Silv{\'e}n, Olli and L{\'o}pez, Miguel Bordallo},
  journal={arXiv preprint arXiv:2609.32117},
  year={2026}
}
```

Please also cite HuMIdb:

```bibtex
@article{acien2021humidb,
  author  = {Acien, Alejandro and Morales, Aythami and Fierrez, Julian and
             Vera-Rodriguez, Ruben and Delgado-Mohatar, Oscar},
  title   = {{BeCAPTCHA}: Behavioral bot detection using touchscreen and mobile
             sensors benchmarked on {HuMIdb}},
  journal = {Engineering Applications of Artificial Intelligence},
  volume  = {98},
  pages   = {104058},
  year    = {2021},
  doi     = {10.1016/j.engappai.2020.104058}
}
```

Cite also the original publications of the methods you use, such as MiniRocket, SupCon and SimCLR.

## License

[MIT](LICENSE) for this repository's code and accompanying repository-owned assets. HuMIdb and third-party dependencies retain their own licenses and access conditions.
