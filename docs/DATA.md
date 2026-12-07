# HuMIdb data interface

The experiments use the handwriting task of **HuMIdb** (Human Mobile
Interaction database), collected by the BiDA Lab at Universidad Autónoma de
Madrid [1]. This repository contains no HuMIdb files, and you must obtain the
database from its authors.

## Obtaining the database

HuMIdb is distributed under a license agreement. The procedure is described in
the [HuMIdb repository](https://github.com/BiDAlab/HuMIdb):

1. Sign the [license agreement](https://bidalab.eps.uam.es/static/licenses/HuMidb_License_Agreement.pdf)
   and e-mail a scanned copy to `atvs@uam.es`.
2. Send a request with the subject `[DATABASE: HuMIdb database]`, following the
   instructions in the HuMIdb repository.
3. Download the database with the credentials you receive.

Follow the license terms of the database authors. Derived artifacts, such as
extractions, predictions and checkpoints, contain participant identifiers and
remain subject to that license. Do not redistribute them.

## Expected layout

Point `--data-root` at the directory that contains the participant folders.
The code reads the original layout unchanged and never writes into it.

```text
HuMI/
├── 001/                          participant folder (anonymised ID)
│   ├── info.json                 phone and session metadata
│   ├── Sesion1/                  up to five sessions (original Spanish name)
│   │   ├── FINGER_0/             handwriting task for digit 0
│   │   │   ├── f_0_touch.csv     finger trajectory while drawing the digit
│   │   │   ├── swipe.csv         swipe that closes the task
│   │   │   └── SENSORS/
│   │   │       ├── sensor_nacc.csv   accelerometer including gravity
│   │   │       ├── sensor_lacc.csv   linear acceleration
│   │   │       ├── sensor_gyro.csv   gyroscope
│   │   │       ├── sensor_grav.csv   gravity (one value per row)
│   │   │       ├── sensor_magn.csv   magnetometer (sensor comparison only)
│   │   │       └── ...               other sensors, not read
│   │   ├── FINGER_1/ … FINGER_9/
│   │   └── KEYSTROKE/, TOUCH/, …     other tasks, not read
│   └── Sesion2/ …
└── 002/ …
```

A participant folder is recognised by its `info.json`. Sessions match
`Sesion*`, and only the `FINGER_0` to `FINGER_9` tasks are indexed. The
settings are in [configs/data.yaml](../configs/data.yaml).

## Files read and their format

All CSV files have no header and use whitespace as the delimiter. Timestamps are in
milliseconds, and orientation is 1 for portrait and 0 for landscape.

| File | Columns | Use in this repository |
| :-- | :-- | :-- |
| `sensor_nacc.csv`, `sensor_lacc.csv`, `sensor_gyro.csv` | timestamp, orientation, x, y, z | Classifier input |
| `sensor_grav.csv` | timestamp, orientation, value | Classifier input, treated as a scalar |
| `sensor_magn.csv` | timestamp, orientation, x, y, z | Five-sensor handcrafted comparison only |
| `f_<digit>_touch.csv` | timestamp, orientation, x, y, pressure, action (0 down, 2 move, 1 up) | Drawing interval only, never classifier input |
| `swipe.csv` | same as touch | Checks that the drawing interval ends before the closing swipe |
| `info.json` | `key=value` lines (not valid JSON) | Phone model, screen size and digit canvas size only |

Parsing is implemented in:

- `src/humidb_research/signals.py` for sensor files;
- `src/humidb_research/digits.py` for touch and swipe files;
- `src/humidb_research/metadata.py` for `info.json`;
- `src/humidb_research/dataset.py` for folder discovery.

Repeated timestamps are averaged before any resampling. Of the `info.json`
fields, only `model`, `screenWidth`, `screenHeight`, `numberWidth` and
`numberHeight` are read. The phone model defines the S, M and U partitions and
the SupCon positives, and it never enters a classifier. Personal fields such as
e-mail, age and gender are never read.

## From recordings to the analysed cohort

`scripts/run_paper_experiments.py extract` indexes every digit task and records
each exclusion with a reason code in `qa.csv`:

- a required sensor is missing or has no numeric rows;
- the touch stream gives no valid drawing interval (oracle segmentation);
- fewer than four samples remain after cropping.

A copy of the database with 599 participant folders has 24,840 digit
recordings. The four-sensor aligned cohort keeps 19,628 recordings from 481
participants and 165 phone model strings. The accelerometer-only cohort keeps
24,556 recordings from 597 participants, and the five-sensor cohort keeps
19,251 recordings from 474 participants. `scripts/report_paper_statistics.py`
recomputes these counts from each extraction. If your copy gives different
counts, it differs from the one used in the paper.

The P split is assigned over all participant folders before eligibility
filtering, with seed 2026 (70/15/15). It is saved as `subject_split.json` in
each extraction.

## Reference

[1] A. Acien, A. Morales, J. Fierrez, R. Vera-Rodriguez, and O. Delgado-Mohatar,
"BeCAPTCHA: Behavioral bot detection using touchscreen and mobile sensors
benchmarked on HuMIdb," *Engineering Applications of Artificial Intelligence*,
vol. 98, p. 104058, 2021. doi:[10.1016/j.engappai.2020.104058](https://doi.org/10.1016/j.engappai.2020.104058)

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
