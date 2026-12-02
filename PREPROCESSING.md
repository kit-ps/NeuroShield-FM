# Data Preparation and Preprocessing

This document describes how the EEG data behind the released checkpoint and the
paper results was prepared. It complements the short summary in the
[README](README.md#most-important-preprocessing-assumptions).

## 1. Common preprocessing profile

All datasets go through the same steps, using MNE-Python, in this order:

1. Re-reference to the common average.
2. Apply 50 Hz and 60 Hz notch filters (line noise).
3. Band-pass filter to 1–45 Hz.
4. Resample to 500 Hz.
5. Cut fixed-length windows (see below) and store them as `float32`.
6. Before training or evaluation, convert to microvolts and run the
   amplitude quality control:
   - compute the 99.5th percentile of `|x|` over all channels and samples of
     the window;
   - reject the window if this value is below `0.5 µV` (flat) or above
     `400 µV` (dominated by artifacts);
   - otherwise clip all samples to `[-400, +400] µV`.

The notch filter and the 500 Hz sampling rate were chosen to match the
protocol of the multi-session EEG authentication baseline we compare against
(Fallahi et al., 2026).

## 2. Electrode positions

The model does not use digitized electrode positions (for example BIDS
CapTrak files). Each channel's 3D position is looked up by its normalized
channel name in a template montage from MNE-Python:

- `mne.channels.make_standard_montage("standard_1005")` for 10-20/10-10/10-5
  labels, with fixed template positions added for `O9` and `O10`;
- `mne.channels.make_standard_montage("biosemi256")` when a recording's labels
  match that montage better (for example BioSemi-style `A1`, `A2`, … labels).

Positions are in meters in MNE's template head frame. Inside the model they
are multiplied by `coord_scale = 100`.

A channel whose name is not in the template montage gets a zero position. Raw
EGI labels (`E1` … `E129`) therefore have to be mapped to 10-10 names first,
as done for PEERS below.

## 3. Foundation pre-training data

The foundation model was trained on:

| Dataset    | Source                         | Version |
|------------|--------------------------------|---------|
| TUH EEG    | Temple University EEG Corpus   | v2.0.1  |
| DVS-rsEEG  | OpenNeuro `ds005385`           | v1.0.3  |
| PREDICT    | OpenNeuro `ds005486`           | v1.0.1  |

- **Windows:** 4 s windows at random positions without overlap, at most 25 per
  recording, keeping a 1 s margin from the recording edges.
- **Channels:** channel labels are only cleaned: prefixes and suffixes such as
  `EEG ` and `-REF` are removed, labels are upper-cased, and non-EEG channels
  are dropped. No mapping table is used. The only renaming is the TUH
  convention `T1` → `FT9` and `T2` → `FT10`. The number of channels varies
  between recordings and headsets.
- **Split:** by subject, with no subject appearing in more than one split.
  The subject list is [`splits/foundation.csv`](splits/foundation.csv).

| Split      | Recordings | TUH EEG | DVS-rsEEG | PREDICT | Subjects |
|------------|-----------:|--------:|----------:|--------:|---------:|
| Train      | 64,786     | 14,233  | 580       | 152     | 14,965   |
| Validation | 1,774      | 376     | 14        | 4       | 394      |
| Test       | 1,564      | 378     | 14        | 3       | 395      |

  PREDICT subjects `sub-001` to `sub-008` were extracted twice (two
  independent random window draws) and entered the training set under two
  internal labels each, so training used 14,973 subject labels for 14,965
  people. All 16 labels are in the training split; none of these subjects
  appears in validation or test.

- **Training crops:** during training, each batch uses a random crop length
  between 200 and 1,000 samples (0.4–2 s), in steps of 100 samples.

## 4. PEERS (OpenNeuro `ds004395`, v2.0.0)

- **Channels:** for reproducibility and comparability, PEERS uses the same
  89 channels and electrode-to-label mapping as the baseline work, Fallahi et
  al. (2026), *Advancing Brainwave-Based Biometrics: A Large-Scale,
  Multi-Session Evaluation*, IEEE T-BIOM
  ([paper](https://doi.org/10.1109/TBIOM.2026.3666044),
  [code](https://github.com/kit-ps/NeuroShield)). That is a separate, earlier
  work by the same authors. Its repository `kit-ps/NeuroShield` is not this
  foundation-model repository. The mapping is in
  [`preprocessing/peers_channel_map.json`](preprocessing/peers_channel_map.json).
- **Windows:** each window starts at a word onset (`WORD` events in the BIDS
  `events.tsv`), with at most 100 windows per subject, session and task.
  - 1 s setting: 500 samples per window.
  - 4 s setting: 2,000 samples per window.
- **Split:** by subject, 230 train, 15 validation and 100 test subjects
  ([`splits/peers_ds004395.csv`](splits/peers_ds004395.csv)).
- **1 s and 4 s results:** both settings use the same 1,820 test recordings
  from the same 100 test subjects. With 4 s windows more windows exceed the
  400 µV limit (19,589 windows are rejected). As a result one test subject
  (`sub-LTP175`) has no windows left and is excluded, so the 4 s results
  cover 99 test subjects. One further subject keeps only a single session.

## 5. Released checkpoint

`ckpts_bw_replicate_varlen/replicate_best_trial_varlen_final.pth`

- Retraining of Optuna trial 150 (study `BrainAuth_SupConLoss`) with seed 192.
- The released file is the model state after the last training epoch
  (epoch 99), with a validation EER of 10.30% on the source validation
  subjects. No checkpoint selection was applied.
- The `best_val_eer_replicated` and `best_epoch_replicated` fields in
  `replicate_best_trial_varlen_meta.json` (10.28% at epoch 96) refer to a
  separate best-validation checkpoint that is not released.
- Training, hyperparameter search and model selection used only the train and
  validation subjects of TUH EEG, DVS-rsEEG and PREDICT. No PEERS or FRC-EEG
  data was used, and no test set was attached during the retraining.
- The models fine-tuned on PEERS and FRC-EEG are separate and not released.
- SHA-256:
  `ed40e281761299fdb6172e9b35bd4b7c780c5d38f3e6ce05068785bddd16b8ee`

## 6. Software versions

The training environment used Python 3.9.21, PyTorch 2.5.1, MNE 1.8.0,
NumPy 2.0.2 and SciPy 1.13.1.

## 7. Subject splits

Each file lists one subject per row with the columns `dataset`,
`subject_id` and `split`. Subject IDs are the original dataset IDs (TUH
subject codes, BIDS `sub-` labels, and the subject codes used by FRC-EEG,
BED and BALLADEER).

The foundation datasets are used only through their training and validation
subjects for training and hyperparameter search; their test subjects form
the FM Train-Test evaluation. The evaluation datasets (PEERS, FRC-EEG, BED,
BALLADEER) are split independently. Their training and validation subjects
are used only for fine-tuning, and their test subjects only for the final
evaluation.

| File | `dataset` value | Train | Validation | Test |
|------|-----------------|------:|-----------:|-----:|
| [`splits/foundation.csv`](splits/foundation.csv) | `TUH-EEG` | 14,233 | 376 | 378 |
| | `ds005385` (DVS-rsEEG) | 580 | 14 | 14 |
| | `ds005486` (PREDICT) | 152 | 4 | 3 |
| [`splits/peers_ds004395.csv`](splits/peers_ds004395.csv) | `ds004395` (PEERS) | 230 | 15 | 100 |
| [`splits/frc_eeg.csv`](splits/frc_eeg.csv) | `FRC-EEG` | 15 | 5 | 10 |
| [`splits/bed.csv`](splits/bed.csv) | `BED` | 8 | 3 | 10 |
| [`splits/balladeer.csv`](splits/balladeer.csv) | `BALLADEER` | 107 | 6 | 10 |

The PEERS split is the same for the 1 s and the 4 s settings.

Sources of the evaluation datasets other than PEERS:

- **FRC-EEG:** *EEG dataset of Fusion relaxation and concentration moods*,
  Mendeley Data v1, [doi:10.17632/8c26dn6c7w.1](https://doi.org/10.17632/8c26dn6c7w.1).
- **BED:** *BED: A New Data Set for EEG-Based Biometrics*, IEEE Internet of
  Things Journal, 2021, [doi:10.1109/JIOT.2021.3061727](https://doi.org/10.1109/JIOT.2021.3061727).
- **BALLADEER:** *A Multimodal Dataset for Neurophysiological and AI
  Applications*, Scientific Data, 2026,
  [doi:10.1038/s41597-026-06758-7](https://doi.org/10.1038/s41597-026-06758-7).
