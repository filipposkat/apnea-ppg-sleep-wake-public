# apnea-ppg-sleep-wake-public

Code for training and testing **TCnT**, a system that detects sleep apnea events
in overnight photoplethysmography (PPG) recordings. It has two networks, each a
temporal convolutional network (TCN) followed by a Transformer encoder:

| Network | Input | Output |
|---|---|---|
| **TCnT1** | Heart rate estimated from the PPG | Wake or sleep |
| **TCnT2** | PPG and the same heart rate | Normal breathing, central apnea, obstructive apnea, hypopnea, or oxygen desaturation only |

Both networks read 256 Hz signals in 300 s windows and give one prediction every
30 samples (about 0.12 s).

They were developed and tested on recordings from the Multi-Ethnic Study of
Atherosclerosis (MESA). This is research code, and its predictions are not a
medical diagnosis.

## Contents

| Path | Purpose |
|---|---|
| `mesa_prep.py` | Converts the MESA recordings to HDF5 and estimates heart rate |
| `mesa_inspect.py` | Plots a single recording |
| `data_preprocessing.py` | Prepares the subject split and the signal scaling |
| `tcnt1_*.py`, `tcnt2_*.py` | Train, test and tune each network |
| `system_testing.py` | Tests the two networks together |
| `configs/` | Settings of the final networks, and of the tuning runs |
| `models/` | Validation results of the final networks |
| `src/` | Data loading, network and evaluation code |

Not included:

- **Trained weights.**
- **MESA data.** Access can be requested from the
  [National Sleep Research Resource](https://sleepdata.org/datasets/mesa).
- **Probability calibration, the calibrated fusion of the two networks, and the
  estimation of the apnea–hypopnea index.** `system_testing.py` combines the
  uncalibrated outputs, so its scores are not those of the full system.

## Running the code

The pinned packages need Python 3.12 or 3.13:

```bash
pip install -r requirements.txt
```

By default, every script reads from and writes to `/Data`. To use other folders,
pass the options that `--help` lists and change the paths at the top of the files
in `configs/`. The networks run on a CUDA GPU, or on the CPU if there is none.

1. Put the MESA recordings (`.edf`) in `/Data/polysomnography/edfs` and the
   annotations (`.xml`) in `/Data/polysomnography/annotations-events-nsrr`. Then
   create the output folders:

   ```bash
   mkdir -p /Data/polysomnography/prep_res /Data/models/TCnT1/val_results /Data/models/TCnT2/val_results
   ```

2. Convert the recordings:

   ```bash
   python mesa_prep.py
   ```

3. Get the subject split of the final networks. Download
   `train_cross_test_split_ids.json` from
   [apnea-ppg-public](https://github.com/filipposkat/apnea-ppg-public/tree/main/train-test-id-splits)
   and convert it:

   ```python
   import json

   names = {"train": "train_ids", "val": "validation_ids", "test": "cross_testing_ids"}
   with open("train_cross_test_split_ids.json") as f:
       ids = json.load(f)
   split = {new: sorted(f"{i:04d}" for i in ids[old]) for new, old in names.items()}
   with open("/Data/polysomnography/prep_res/optimal_data_splits.json", "w") as f:
       json.dump(split, f)
   ```

   To draw a new split instead, skip this step and add `--no-load_splits` to the
   next command.

4. Prepare the split and the signal scaling:

   ```bash
   python data_preprocessing.py
   ```

5. Train the networks:

   ```bash
   python tcnt1_training.py
   python tcnt2_training.py
   ```

6. Test each network, and then both together:

   ```bash
   python tcnt1_testing.py
   python tcnt2_testing.py
   python system_testing.py
   ```

`tcnt1_tuning.py` and `tcnt2_tuning.py` search for hyperparameters with Optuna.
They are optional and need steps 1 to 4.

## Credits

The code was written by iliaxant for an undergraduate thesis, "Detection of Sleep
Apnea Events from Photoplethysmographic Signals Using Deep Learning".
