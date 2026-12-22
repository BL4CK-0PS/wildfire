# FIRELINE BLACKOUT submission

Model `blackout-0.1.0`, candidate SHA-256 `9d1286a891d16299fd60a480e44fa69228157bcb2f0b4f2672de799879d7dd96`.
Synthetic benchmark. Blind accuracy is unknown: no authorised truth was available.

## Reproduce offline
Python 3.14.10 with `code/requirements.txt` installed. No network is needed.

    cd code
    python -m fireline.blackout.offline ../model <dataset_dir> <new_output_dir>

`<dataset_dir>` is the supplied dataset (not included). Inference never opens the truth file.
Compare `<new_output_dir>/manifest.json` prediction hashes with `audit/manifest.json`.

## Contents
model/ frozen parameters - config/ inference configuration - predictions/ submission CSVs
(one per scenario and checkpoint; C0000 is the south-west cell) - decisions/ state and action
summaries - metrics/ CAL01 evidence - audit/ - demo/ maps (affected, burning, new 60 min;
north up) - docs/ limitations and assumptions - code/ exactly what inference imports.
