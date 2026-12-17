---
title: "Test 2: Modified Drone Test"
parent: Results
layout: home
nav_order: 2
---

# Test 2: Modified Drone Test
{: .no_toc }

*How can the classification threshold be tuned to maximise TBI while allowing
a minimal false alarm rate? (RQ2)*

The two AAU drones were flown virtually straight at the listener at three
levels, 21 speeds and ten pitch factors. The setup is described under
[Evaluation Methods](evaluation-methods.html#test-2-modified-drone-test).

> The written results will be added here when they are final in the project paper. The explorer and figures under [Explore the results](#explore-the-results) are already complete.
{: .text-grey-dk-000 }

<details open markdown="block">
  <summary>Contents</summary>
  {: .text-delta }
- TOC
{:toc}
</details>

## The threshold trade-off

To be added.

## Time before impact and approach speed

To be added.

## Detection and signal-to-noise ratio

To be added.

## What the results mean

To be added.

## Explore the results

The explorer below holds every drone round of Test 2: four detectors, the two
drones AnechoicDrone_1 and AnechoicDrone_2, three drone levels, 21 speeds, ten
pitch factors and every
combination of the four distractors, each round started at eleven times.
Pick a metric and a setting to plot it against, and narrow the rounds with the
filters. Every figure is computed in your browser from the summed results of
the run, so it matches what a pass over the rounds gives.

The explorer is for looking around. The results the project reports are the
ones above, chosen before the test was run. A small group of rounds can show a
striking number by chance, so check the round count next to any figure you
use.

<link rel="stylesheet" href="{{ '/assets/results/explorer.css' | relative_url }}">
<div class="rx" data-src="{{ '/assets/results/test2/' | relative_url }}" data-name="test2"></div>
<script src="{{ '/assets/results/explorer.js' | relative_url }}" defer></script>

The data files are built from the run folder with
`scripts/report_results/build_explorer_data.py`.

### Figures the explorer cannot filter

These figures need the score of every window, not only each round's result at
the frozen threshold, so they are drawn once over all rounds of the run with
`scripts/report_results/build_static_figures.py`. The numbers behind each
figure are in the CSV file linked under it.

#### ROC curves

![ROC curves of the four detectors over all rounds of Test 2, on a linear and a logarithmic false-positive axis]({{ '/assets/results/test2/figures/roc.svg' | relative_url }})

Each curve compares one detector's confidence on every drone window with its
confidence on every no-drone window, over all rounds. The dots mark each
detector at its frozen threshold. The area under the curve (AUC) for the
rounds with each distractor is:

| Rounds | it30.5 | it30 | it19 | it9 |
|---|---:|---:|---:|---:|
| All rounds | 0.681 | 0.672 | 0.678 | 0.580 |
| No distractors | 0.763 | 0.776 | 0.746 | 0.512 |
| All distractors on | 0.663 | 0.643 | 0.686 | 0.622 |
| Wind on | 0.675 | 0.664 | 0.676 | 0.584 |
| Cars on | 0.676 | 0.666 | 0.673 | 0.604 |
| Helicopter on | 0.668 | 0.657 | 0.687 | 0.596 |
| Insects on | 0.678 | 0.667 | 0.678 | 0.579 |

"On" means at either of its two levels, with the other distractors as set, so
"Cars on" includes the cars at 5 dB. Over all rounds:

| Detector | AUC | Hit rate at 0.1 % FPR | Hit rate at 1 % FPR | Hit rate at its threshold | FPR at its threshold |
|---|---:|---:|---:|---:|---:|
| it30.5 | 0.681 | 18.2 % | 25.0 % | 25.2 % | 1.02 % |
| it30 | 0.672 | 15.8 % | 26.3 % | 23.3 % | 0.55 % |
| it19 | 0.678 | 1.4 % | 4.3 % | 14.0 % | 4.32 % |
| it9 | 0.580 | 1.6 % | 5.6 % | 22.3 % | 9.29 % |

These are window rates pooled over all rounds, so they differ from the
explorer's window recall and FPR, which are averaged round by round.
[Download roc_auc.csv]({{ '/assets/results/test2/figures/roc_auc.csv' | relative_url }})

#### Confidence before impact

![Mean confidence of the four detectors over the drone file with the impact at 10 seconds, and its mean 3 to 7 seconds before impact by speed]({{ '/assets/results/test2/figures/confidence_over_time.svg' | relative_url }})

![Mean confidence over the drone file for five speeds, one panel per detector]({{ '/assets/results/test2/figures/confidence_by_speed.svg' | relative_url }})

The mean confidence at each moment of the drone file, with the impact at
10 s, over every drone round: both drones, all levels, pitch factors, start
times and backgrounds. The first figure pools all speeds and gives the mean
3 to 7 s before impact for each speed. The second shows five of the 21 speeds
for each detector.
[Download confidence_over_time.csv]({{ '/assets/results/test2/figures/confidence_over_time.csv' | relative_url }})
(every detector, speed and moment, with the middle half of the rounds).

#### Trade-off curves

![Share of drone rounds detected at least 3 seconds before impact, and the mean time before impact, against the false-positive rate as each detector's threshold moves]({{ '/assets/results/test2/figures/threshold_tradeoff.svg' | relative_url }})

Each curve moves one detector's threshold from high to low. The false-positive
rate is the share of no-drone windows at or above the threshold, the same rate
the frozen thresholds were set with and the ROC curves above use. With a
0.125 s hop, a rate of 1 % is 288 alarming windows per hour of no-drone audio.
The mean time before impact is taken over the rounds that are detected, and it
is not drawn where fewer than 100 rounds are. The dots mark each detector at
its frozen threshold.
[Download threshold_tradeoff.csv]({{ '/assets/results/test2/figures/threshold_tradeoff.csv' | relative_url }})
(every threshold in steps of 0.001). The file also counts separate false
alarms per hour, where a run of consecutive alarming no-drone windows is one
alarm, as the test GUI counts them.
