---
title: Model Specifications
parent: Model Training
layout: home
nav_order: 2
---

# Model Specifications
{: .no_toc }

The technical settings of every model iteration, without the reasons behind
them. Why each change was made, and what it showed, is on
[Model Iterations](model-iterations.html). The settings come from the
iteration boxes in the
[report log](https://github.com/backseat-sloppy/drone-acoustic-detection/blob/master/docs/REPORT.md)
and, from iteration 16 on, from the saved run files in `artifacts/runs/`.

<details open markdown="block">
  <summary>Contents</summary>
  {: .text-delta }
- TOC
{:toc}
</details>

## Shared settings

Unless a row below says otherwise, every iteration used these settings.

| Setting | Value |
|---|---|
| Audio | 16 kHz mono |
| Window | 1 s |
| Hop | 0.5 s when scoring during development, 0.125 s in the tests and the live tools |
| Frontend (MFE) | 64 log-mel bands, 50 Hz to 8 kHz, 25 ms frames, 10 ms stride, 100 frames per 1 s window |
| Normalisation | Level normalisation per window, then per-band standardisation |
| Optimiser | AdamW, learning rate 2e-3, weight decay 1e-2, one-cycle schedule, batch 64 |
| Augmentation | Random equalisation and SpecAugment |
| Threshold | Frozen at 5 % false-positive windows on validation data |

## Network architectures

| Network | Parameters | Structure |
|---|---|---|
| DS-CNN (the "small CNN") | 22,530 | Depthwise-separable convolution blocks |
| CRNN | 739,747 | Three convolution blocks (32, 64, 128 channels), bidirectional GRU (96 units per direction), attention pooling |
| DS-CNN wide | 113,922 | 128 channels, 6 blocks |
| CRNN wide | 2,954,051 | Convolutions 64, 128, 256 channels, GRU 192 units |
| PANNs Cnn14_16k | Pretrained on AudioSet | 2048-dimensional embedding before the classifier |
| Edge Impulse CNN | Not recorded | MFE frontend and the default 1D CNN of Edge Impulse Studio |

## Iterations 1-24: real recordings

All models in this part were trained on pooled real recordings. *Pool* means
every recording rig (Nightjar, d3set, Glasgow, the FPV campaigns, and near
drones from DDL and DroneNoise) with FSD50K as other sounds. *Leave one out*
means one rig held out at a time. *simdist* is the recipe with simulated
distance, where a near drone is mixed in at a lower level. Speed perturbation
is 0.8 to 1.25 wherever it is used.

| Iteration | Model | Training data | Recipe and augmentation | Frontend and window | Training windows | Seeds | Threshold |
|---|---|---|---|---|---|---|---|
| 1 | DS-CNN | DDL drones out to 250 m against FSD50K | 75 % of drone windows mixed into a background at +5 to +20 dB, level removed | MFE, 1 s | 200,000 | 0 | Not recorded |
| 2 | DS-CNN | DDL drones within 50 m and DroneNoise near the pass-by, against FSD50K | Every drone window buried in a background, down to 5 dB below it | MFE, 1 s | 200,000 | 0-2 | Not recorded |
| 3 | DS-CNN | Nightjar and d3set (drone and no-drone from the same rig), DDL and DroneNoise near drones, FSD50K | Drones out to 200 m in fixed shares per range bin, with and without simulated distance, one rig held out | MFE, 1 s | 200,000 | 0-2 | 10 % |
| 4 | DS-CNN | As iteration 3 (rescored, not retrained) | Average of k consecutive windows (k = 1, 2, 4, 8), and a 2 s window arm | MFE, 1 s and 2 s | 200,000 | 0-2 | 10 % |
| 5 | DS-CNN | Pool, leave one out | simdist, with and without speed perturbation | MFE, 1 s | 200,000 | 0-2 | 10 % |
| 6 | DS-CNN | Pool, nothing held out | simdist, speed perturbation | MFE, 1 s | 200,000 | 0 | 5 % |
| 7 | Edge Impulse CNN | Nightjar | Edge Impulse Studio defaults | MFE, 1 s, hop 0.125 s | Not recorded | Not recorded | Frozen on a validation session |
| 8 | Edge Impulse CNN | Nightjar, FPV, DDL, Lund, DroneNoise and Halmstad, d3set held out | Every clip scaled to -30 dBFS RMS | MFE, 1 s, hop 0.125 s | Not recorded | Not recorded | 5 % on a validation session |
| 9 | DS-CNN | Pool, leave one out | simdist, speed perturbation | MFE, MFCC (20) or linear spectrogram (64 ms frame, 509 bins) | 200,000 | 0-2 | 5 % |
| 9 (final models, entry 096) | DS-CNN and CRNN ("it9" models) | Pool, nothing held out | simdist, speed perturbation | MFE, 1 s | 200,000 | 0 | 5 % (CRNN: 0.483) |
| 10 | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded |
| 11 | DS-CNN, then CRNN | Pool, nothing held out and leave one out | Steady noise (slope -12 to +3 dB/octave, and random-phase copies of rig backgrounds) as 15 % of negatives and under 30 % of drones at -5 to +15 dB | MFE, 1 s | 200,000 | 0-2 | 5 % |
| 12 | CRNN | Pool, nothing held out and leave one out | FSD50K confusers (3,369 clips of vehicles, engines, tools, fans, insects and water) as 25 % of negatives and under 30 % of drones, both at -5 to +15 dB | MFE, 1 s | 200,000 | 0-2 | 5 % |
| 13 | PANNs Cnn14_16k, frozen, with logistic regression | Pool, nothing held out and leave one out | simdist, speed perturbation, each window scaled to one RMS | PANNs' own log-mel, 1 s | 200,000 | 0-2 | 5 % |
| 14 | PANNs Cnn14_16k, fine-tuned | Pool, nothing held out | Linear probe for the first 10 % of steps, then the whole network: backbone 1e-4, head 1e-3, AdamW, cosine decay, batch 32 | PANNs' own log-mel, 1 s | 200,000 | 0 | 5 % |
| 15 | No training. it9 CRNN and CNNs | None | Decision stage: causal median of the last 8 scores, and the mean of several networks | MFE, 1 s, hop 0.125 s | None | None | it9 thresholds |
| 16 | DS-CNN and CRNN | Pool, nothing held out | simdist, speed perturbation. Four arms: 600,000 windows, 2 s window, wide networks, 128 mel bands on a 50 ms frame | MFE, 1 s or 2 s | 200,000 or 600,000 | 0-2 | 5 % |
| 17 | DS-CNN and CRNN | Pool, nothing held out | simdist, speed perturbation | MFE, 2 s | 600,000 | 0-2 | 5 % |
| 18 (It9B) | CRNN | Pool, nothing held out | simdist, speed perturbation, drone windows weighted 2 in the loss | MFE, 1 s | 200,000 | 0 | 10 % |
| 19 | DS-CNN and CRNN | Pool, nothing held out | simdist plus pink or brown noise as 15 % of negatives (`simdist_colour`) | MFE, 1 s | 600,000 | 0-2 | 5 % |
| 20 | DS-CNN and CRNN | Pool, nothing held out | As iteration 16's 600,000 arm | MFE with a Butterworth bandpass (80 Hz to 6 kHz) or a Wiener gain | 600,000 | 0-2 | 5 % |
| 21 (UAV16) | DS-CNN and CRNN | Pool plus UAV16 (one channel, its 28 backgrounds as negatives, two batches held out) | `simdist_colour` | MFE, 1 s | 600,000 | 0-2 | 5 % |
| 22 (UAV16) | DS-CNN and CRNN | As iteration 21, with only UAV16's 4 plain-environment recordings as negatives | `simdist_colour` | MFE, 1 s | 600,000 | 0-2 | 5 % |
| 21 (cars) | DS-CNN and CRNN | Pool, nothing held out | simdist plus FSD50K road vehicles as 25 % of negatives and under 30 % of drones | MFE, 1 s | 600,000 | 0-2 | 5 % |
| 22 (frontend) | DS-CNN and CRNN | Pool, nothing held out | simdist | PCEN (T 60 ms) in place of the log | 600,000 | 0-2 | 5 % |
| 23 (2 s) | DS-CNN and CRNN | Pool, with and without UAV16 | `simdist_colour` | MFE, 2 s | 600,000 | 0-2 | 5 % |
| 23 (relabel) | CRNN | Pool, Nightjar relabelled | simdist and `simdist_colour` | MFE, 1 s | 600,000 | 1 | 5 % |
| 24 | DS-CNN and CRNN | Pool without UAV16, plus MAD war audio | `simdist_colour` plus MAD as 25 % of negatives and under 30 % of drones | MFE, 2 s | 600,000 | 0-2 | 5 % |
| 25 (colour) | CRNN | Pool, Nightjar relabelled | `simdist_colour` plus pink or brown noise under 30 % of drones at -5 to +15 dB | MFE, 1 s | 600,000 | 1 | 5 % |

## Iterations 25-32: simulated world

From iteration 25, no rig recording is used in training. Every model in this
part shares the settings below, and the table lists what each iteration added.

| Setting | Value |
|---|---|
| Drones | Glasgow hover recordings (24 drones at 1 m and 5 m), 20 for training and 4 for validation, 2 s crops, rate 0.8 to 1.25 |
| Flight path | Approach or fly-by at 0 to 60 m/s, 10 to 400 m, height 5 to 120 m, microphone at 1.5 m. Direct path and one ground reflection, each with 1/r spreading, Doppler and ISO 9613-1 air absorption |
| Scenes | FSD50K-dev beds of background, wind or war (a third each). With p = 0.4, a war or distractor confuser at -10 to +15 dB |
| SNR | -20 to +10 dB in-band |
| Families | One scene without a drone, then the same scene with the drone at three SNRs (75 % drone windows) |
| Chain twins | Half of the no-drone windows carry Glasgow's own no-drone recording, sent along the same path |
| Network | CRNN |
| Training windows | 600,000 |
| Validation | Simulated, held-out drones and sounds |

| Iteration | Added or changed | Model | Seeds | Threshold |
|---|---|---|---|---|
| 25 (simulator) | The simulated world above | CRNN and DS-CNN | 0 | 5 % |
| 26 | UAV16 hovers within 15 m as a second drone source (20 recordings for training, 16 for validation), and UAV16's plain-environment recordings as a second twin source | CRNN | 0 | 5 % |
| 27 | Quiet scenes as 20 % of scenes: a quarter digital silence, the rest a noise floor at -90 to -50 dB, 70 % with one confuser at 10 to 50 dB over the floor | CRNN | 0-2 | 5 % |
| 28 | Iteration 27, plus road vehicles driving past as 30 % of confusers (102 FSD50K stems, height 0.3 to 2 m, closest approach 2 to 40 m, 3 to 30 m/s) | CRNN | 0-2 | 5 % |
| 29 | Iteration 27, plus steady noises (coloured noise and synthetic wind) as 10 % of beds and 25 % of confusers | Not trained | None | None |
| 30 | Iteration 27, with one drone copy per family (50 % drone windows) | CRNN | 0-2 | 5 % on iteration 27's validation set (seed 1: 0.4646) |
| 30.5 | Iteration 30, with half the training windows convolved with the impulse response measured in the Test 3 room (2026-11-23) | CRNN | 0-2 | 5 % on iteration 27's validation set (seed 0: 0.4539) |
| 32 | Iteration 30, with half the families given random acoustic paths (RT60 0.05 to 0.8 s, direct-to-reverberant 15 to -5 dB, pre-delay 1 to 10 ms) and a real noise floor 30 to 60 dB below the scene | CRNN | 0-2 | 5 % on iteration 27's validation set |

The final models are it30 (seed 1) and it30.5 (seed 0).
