# C147A Final Project: sEMG Keystroke Decoding (emg2qwerty)

Code for our ECE C147A/C247A final project, "Recurrence, Sensors, and Data: What Matters for sEMG Keystroke Decoding."

Team: Alex Yoon, Charline Chen, Franco Cachay, Yashas Shashidhara

All experiments use the course repo ([Calvin-Pang/emg2qwerty](https://github.com/Calvin-Pang/emg2qwerty)), the single-user data for subject #89335547 (from the course Box link), and the provided train/val/test splits. All models were trained for 40 epochs on a Colab T4 GPU.

## Channel ablation (Yashas)

Report sections 2.4, 3.3, and 4.3.

**Files** (in `channel_ablation/`)
- `channel_ablation_submission.ipynb`: Colab notebook for all channel ablation runs
- `ch32.txt`, `ch16.txt`, `ch8.txt`, `ch4.txt`: full training output and final val/test CER for each run

**What it does**
- Step 2 adds a `ChannelMask` transform that zeros out dropped electrode channels, so the model and input shape stay the same. Kept electrodes are evenly spaced, with the same indices on both bands.
- Step 3 downloads the data from the course Box link.
- Step 4 has compatibility fixes so the repo runs on Colab's current library versions.
- Step 6 trains the baseline TDS model with 32, 16, 8, and 4 channels.

**Results**

| Channels (per band) | Val CER | Test CER |
|---|---|---|
| 32 (16) | 24.30 | 25.98 |
| 16 (8) | 33.45 | 33.69 |
| 8 (4) | 69.36 | 69.16 |
| 4 (2) | 98.43 | 98.64 |

**Notes**
- The 4-channel run was interrupted and resumed from its epoch 33 checkpoint (`hydra.job.chdir=True`).
- - Setup cells were cleaned up for readability (the same code changes, written out more readably). Results for all four runs are in the log files above, since the 32 and 16-channel cell outputs were cleared after a Colab reset.
- Note on error metrics: the repo's `IER` counts characters the model missed and `DER` counts extra characters it typed (see `emg2qwerty/metrics.py`).

## Baseline and LSTM (Charline)

TODO

## Hybrid TDS + GRU (Alex)

Report sections 2.3, 3.2, and 4.2.

**Files** (in `hybrid_tds_gru/`)
- `Hybrid_TDS_GRU.ipynb`: Colab notebook with the model code, config, training commands, checkpoint evaluation, and training curves
- `hybrid_h256_p0.2.txt`, `hybrid_h256_p0.3.txt`, `hybrid_h128_p0.2.txt`: full training output and final val/test CER for each run

**What it does**
- Section 2 writes `TDSGRUCTCModule`, which keeps the baseline TDS front end and adds a 2-layer bidirectional GRU before the output layer, plus its config (`model=tds_gru_ctc`).
- Section 3 has the three 40-epoch training runs (hidden 256 with dropout 0.2, hidden 256 with dropout 0.3, hidden 128 with dropout 0.2), shown with their original outputs.
- Section 4 re-evaluates the best checkpoint of each run on the validation and test sets.
- Section 5 plots the training curves.

**Results**

| Hidden | Dropout | Params | Val CER | Test CER |
|---|---|---|---|---|
| 256 | 0.2 | 8.0M | 15.60 | 16.38 |
| 256 | 0.3 (final) | 8.0M | 15.55 | 15.93 |
| 128 | 0.2 | 6.2M | 16.95 | 17.42 |

**Notes**
- The only training change from the baseline is gradient clipping at 1.0.
- At test time the GRU skips cuDNN, since full test sessions are too long for it. Both versions give the same output.

## Data efficiency (Franco)

We trained the same TDS model on 8 and 16 recordings from the same participant for 40 epochs, using the same validation and test recordings for both runs. We picked each checkpoint by its lowest validation character error rate (CER). You can see report Sections 2.5, 3.4, and 4.4 for more.

| Training sessions | Best validation CER | Test CER | Optimizer updates |
| ---: | ---: | ---: | ---: |
| 16 | 22.02% | 24.31% | 4,800 |
| 8 | 47.94% | 48.30% | 2,320 |

With 8 sessions, test CER rose by 23.99 percentage points, mostly because the model missed more characters. Using fewer sessions under the same 40-epoch budget also meant fewer optimizer updates. [Colab notebook](data_efficiency/data_efficiency_submission.ipynb) has the setup, training code, and figure, and the saved configs and logs are in [the 8-session run](data_efficiency/runs/train08/) and [the 16-session run](data_efficiency/runs/train16/).

