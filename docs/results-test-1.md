---
title: "Test 1: Real Drone Test"
parent: Results
layout: home
nav_order: 1
---

# Test 1: Real Drone Test
{: .no_toc }

*How do distractors affect the system's confidence, comparing drone and
no-drone windows? (RQ1)*

The 35 ITU ARIS drones were played at 60 dB, with each distractor off or at one
of ten levels. A second run played 35 Fraunhofer recordings of a Phantom 4
drone the same way. The setup is described under
[Evaluation Methods](evaluation-methods.html#test-1-real-drone-test).

> The written results will be added here when they are final in the project paper. The explorer and figures under [Explore the results](#explore-the-results) are already complete.
{: .text-grey-dk-000 }

<details open markdown="block">
  <summary>Contents</summary>
  {: .text-delta }
- TOC
{:toc}
</details>

## Separation of drone and no drone

To be added.

## The effect of each distractor

To be added.

## What the results mean

To be added.

## Explore the results

The explorer below holds every drone round of Test 1, for two data sets:

- **ITU ARIS**: the 35 ten-second ITU ARIS drone clips.
- **Fraunhofer**: 35 ten-second recordings of a Phantom 4 drone, flying
  linear, random and static paths.

In each, every clip was played at 60 dB over the war soundscape with every
combination of the four distractors, each off or at one of ten levels, and
started at eleven times. Both detectors, it30 and it30.5, were run. The
explorer opens with it30.5, the version the project reports for Test 1, and
loads it30 when you tick it. Each detector's data is about 7 MB, so the first
load takes a moment.

Pick a data set, a metric and a setting to plot it against, and narrow the
rounds with the filters. A distractor is drawn as a line over its ten levels,
with a dotted line for the same rounds without it. Every figure is computed in
your browser from the summed results of the run, so it matches what a pass
over the rounds gives.

The explorer is for looking around. The results the project reports are the
ones above, chosen before the test was run. A small group of rounds can show a
striking number by chance, so check the round count next to any figure you
use.

<link rel="stylesheet" href="{{ '/assets/results/explorer.css' | relative_url }}">
<div class="rx" data-name="test1" data-load="1" data-x="wind (Pd)" data-sets='[{"name": "ITU ARIS", "src": "{{ "/assets/results/test1/itu_aris/" | relative_url }}"}, {"name": "Fraunhofer", "src": "{{ "/assets/results/test1/fraunhofer/" | relative_url }}"}]'></div>
<script src="{{ '/assets/results/explorer.js' | relative_url }}" defer></script>

The data files are built from the run folders with
`scripts/report_results/build_explorer_data.py`. The Fraunhofer run was saved
in two parts that overlap by a few thousand rounds. Each round is counted once,
and the overlapping copies were checked to be identical.

### Figures the explorer cannot filter

These figures need the score of every window, not only each round's result at
the frozen threshold, so they are drawn once over all rounds of each run with
`scripts/report_results/build_static_figures.py`. The numbers behind each
figure are in the CSV file linked under it. Test 1 plays recordings as they
are, with no impact, so there is no time before impact. The trade-off figures
show the share of drone rounds detected and the delay from the drone's start
to the first alarm instead.

#### ITU ARIS

![ROC curves of it30.5 and it30 over all ITU ARIS rounds, on a linear and a logarithmic false-positive axis]({{ '/assets/results/test1/itu_aris/figures/roc.svg' | relative_url }})

Each curve compares one detector's confidence on every drone window with its
confidence on every no-drone window, over all rounds. The dots mark each
detector at its frozen threshold. The area under the curve (AUC) for each
group of rounds is:

| Rounds | it30.5 | it30 |
|---|---:|---:|
| All rounds | 0.472 | 0.423 |
| No distractors | 0.593 | 0.558 |
| Only wind | 0.522 | 0.478 |
| Only cars | 0.527 | 0.487 |
| Only helicopter | 0.555 | 0.514 |
| Only insects | 0.572 | 0.518 |
| All distractors on | 0.464 | 0.415 |

"Only" means that distractor at any of its ten levels with the other three off.
Over all rounds:

| Detector | AUC | Hit rate at 0.1 % FPR | Hit rate at 1 % FPR | Hit rate at its threshold | FPR at its threshold |
|---|---:|---:|---:|---:|---:|
| it30.5 | 0.472 | 12.4 % | 14.5 % | 14.2 % | 0.77 % |
| it30 | 0.423 | 8.8 % | 11.9 % | 11.6 % | 0.79 % |

These are window rates pooled over all rounds, so they differ from the
explorer's window recall and FPR, which are averaged round by round. The CSV
also gives each distractor on with the others as set, as the test GUI groups
them.
[Download roc_auc.csv]({{ '/assets/results/test1/itu_aris/figures/roc_auc.csv' | relative_url }})

![Share of drone rounds detected, and the mean delay to the first alarm, against the false-positive rate as each detector's threshold moves, ITU ARIS]({{ '/assets/results/test1/itu_aris/figures/threshold_tradeoff.svg' | relative_url }})

Each curve moves one detector's threshold from high to low. A drone round is
detected when an alarm comes from a window that is at least half drone before
the clip ends. The delay is taken over the rounds that are detected, and it is
not drawn where fewer than 100 rounds are. The dots mark each detector at its
frozen threshold.
[Download threshold_tradeoff.csv]({{ '/assets/results/test1/itu_aris/figures/threshold_tradeoff.csv' | relative_url }})

#### Fraunhofer

![ROC curves of it30.5 and it30 over all Fraunhofer rounds, on a linear and a logarithmic false-positive axis]({{ '/assets/results/test1/fraunhofer/figures/roc.svg' | relative_url }})

The same figure for the Fraunhofer recordings. The AUC for each group of rounds
is:

| Rounds | it30.5 | it30 |
|---|---:|---:|
| All rounds | 0.539 | 0.545 |
| No distractors | 0.738 | 0.752 |
| Only wind | 0.607 | 0.620 |
| Only cars | 0.633 | 0.658 |
| Only helicopter | 0.716 | 0.729 |
| Only insects | 0.717 | 0.725 |
| All distractors on | 0.525 | 0.528 |

Over all rounds:

| Detector | AUC | Hit rate at 0.1 % FPR | Hit rate at 1 % FPR | Hit rate at its threshold | FPR at its threshold |
|---|---:|---:|---:|---:|---:|
| it30.5 | 0.539 | 0.21 % | 0.65 % | 0.56 % | 0.77 % |
| it30 | 0.545 | 0.10 % | 0.53 % | 0.43 % | 0.79 % |

The no-drone windows are the same in both data sets, the war soundscape and the
distractors without a drone, so the false-positive rates at the thresholds are
the same as for ITU ARIS.
[Download roc_auc.csv]({{ '/assets/results/test1/fraunhofer/figures/roc_auc.csv' | relative_url }})

![Share of drone rounds detected, and the mean delay to the first alarm, against the false-positive rate as each detector's threshold moves, Fraunhofer]({{ '/assets/results/test1/fraunhofer/figures/threshold_tradeoff.svg' | relative_url }})

The trade-off for the Fraunhofer recordings, drawn as for ITU ARIS.
[Download threshold_tradeoff.csv]({{ '/assets/results/test1/fraunhofer/figures/threshold_tradeoff.csv' | relative_url }})
