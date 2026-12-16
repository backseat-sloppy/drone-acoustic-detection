---
title: Running the Detector
layout: home
nav_order: 8
---

# Running the Detector
{: .no_toc }

How to set up the code from the
[GitHub repository](https://github.com/backseat-sloppy/drone-acoustic-detection)
and run the final detector on your own audio.

<details open markdown="block">
  <summary>Contents</summary>
  {: .text-delta }
- TOC
{:toc}
</details>

## Setup

The project uses [uv](https://docs.astral.sh/uv/) for its Python environment.
From the root of the repository:

```powershell
uv sync --group dev --extra dl   # environment, with torch
uv run pytest                    # tests
```

The trained models are in the repository, under `artifacts/models/`, with the
thresholds they froze on validation under `artifacts/runs/`.

## Run the final detector on WAV files

The final detector is the it30.5 CRNN (see [Processing Pipeline](pipeline.html)).
To run it over WAV files, or folders of them, with its frozen threshold:

```powershell
uv run dad wav FILES --detector artifacts/models/it30_5_ir_s0_crnn.pt --threshold-from artifacts/runs/it30_5_ir_s0.json
```

For it30, use `it30_half_s1_crnn.pt` and `it30_half_s1.json`. Add
`--out scores.csv` to save the confidence and the answer for every window.

## Run it on a live microphone

```powershell
uv run dad live --list-devices
uv run dad live --device 2 --detector "artifacts/models/it30_5_ir_s0_crnn.pt@0.4539"
```

`--device` takes the index or part of the name from the list. The number after
`@` is the threshold. `scripts/live_gui.py` takes the same options and shows a
rolling spectrogram, each detector's confidence and an alarm light.

## Inspect the frontend

```powershell
uv run dad info    # the frozen frontend settings
uv run dad bench   # time per stage of the pipeline
```

## Get the training data

The raw datasets are not in the repository. `scripts/download_datasets.ps1`
downloads the public ones into `data/`, untouched and checked against the
checksums their hosts publish. Their provenance and licences are listed in
`docs/datasets.md` in the repository.

The ITU ARIS recordings are for testing only: they are never used for
training, as background audio in training, or for tuning, and the code
enforces this.
