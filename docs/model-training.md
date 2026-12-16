---
title: Model Training
layout: home
nav_order: 5
has_children: true
---

# Model Training
{: .no_toc }

How the detector was trained: the data, the development process and the final
training setup. Every iteration is summarised under
[Model Iterations](model-iterations.html).

<details open markdown="block">
  <summary>Contents</summary>
  {: .text-delta }
- TOC
{:toc}
</details>

## Data

All training data came from public recordings. The raw downloads were never
modified, and all preparation produced derived copies.

The final models were trained only on drones from the Glasgow dataset (Diao et
al., 2022) and other sounds from FSD50K (Fonseca et al., 2022). The other
datasets below were used during development.

### Drone recordings

| Dataset | Source |
|---|---|
| Acoustic UAV Field Recordings: UAV, FPV and Electric UAV | Zenodo (2026) |
| DDL: drone detection and localisation from multi-channel audio | Safavi et al. (2025) |
| DroneNoise Database | Ramos-Romero et al. (2024) |
| Drone authentication via acoustic fingerprint (Glasgow), used for the final models | Diao et al. (2022) |
| D3set: drone delivery detection dataset | IntRoLab (2025), Marcoux & Grondin (2026) |
| Nightjar field recordings | joshruby (2026) |
| A dataset for multi-sensor drone detection (Halmstad) | Svanström et al. (2021) |
| Detection and localization of drones using sound and vision (Lund) | Tegler et al. (2025) |

### Non-drone recordings

| Dataset | Source |
|---|---|
| FSD50K, used for the final models | Fonseca et al. (2022) |
| Military Audio Dataset (MAD) | Kim et al. (2024) |

Full references are listed under [Sources](sources.html).

### Test data

The test data was kept apart from all training:

- **ITU ARIS**, a public dataset, used in the Real Drone Test.
- **The AAU drones**: two drones recorded in an anechoic chamber, acquired from
  a professor at Aalborg University, used in the Modified Drone Test and the
  Physical Test.

How test data is kept apart is described under
[Evaluation Methods](evaluation-methods.html#keeping-test-data-apart).

## Development process

The detector was developed iteratively, following the scientific method: build
a system, test it in an experiment, evaluate the result, and revise the system.
Each iteration was evaluated by looking at several metrics together and
comparing them with earlier versions of the system: recall, false alarm rate,
time before impact (TBI) and vulnerability to distractors. Such experiment-driven iteration is standard practice in machine learning,
where a model's efficacy can only be determined by training and testing it.

Each iteration changed a single factor, so a failed iteration ruled out one
explanation rather than leaving several open. Of the 34 experiments run, most
changed the training data, that is, which recordings were used and how
training windows were built. Fewer changed the network or the frontend.

The iterations are summarised under [Model Iterations](model-iterations.html),
and the technical settings of each are listed under
[Model Specifications](model-specifications.html).

## Final training

The final detector was trained in a simulated outdoor environment:

- Hover recordings of 24 drones (Diao et al., 2022), 20 for training and 4 for
  validation, were sent through a simulated flight path at 10-400 m distance
  and 5-120 m height, with spherical spreading, Doppler shift, atmospheric
  absorption (ISO 9613-1) and ground reflection.
- They were mixed at -20 dB to +10 dB signal-to-noise ratio (SNR) into
  background, wind and war recordings from FSD50K.
- Every scene appears both with and without a drone, so the background carries
  no information about the label.
- Speed changes (0.8 to 1.25), random equalisation, level normalisation and
  SpecAugment are intended to keep the network from relying on drone size,
  microphone or loudness.

The CRNN was trained with AdamW and a one-cycle schedule on 600,000 windows.
Its threshold was fixed before testing at 5 % false-positive windows on
simulated validation data.

Two versions were tested: it30, trained as described above, and it30.5, with
half its training windows passed through the impulse response of the room used in
the Physical Test.

The network and the steps that turn audio into a confidence are described
under [Processing Pipeline](pipeline.html).
