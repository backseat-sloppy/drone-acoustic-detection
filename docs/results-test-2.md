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

The results below are for it30.5. The other three detectors are shown in the
explorer and figures.

<details open markdown="block">
  <summary>Contents</summary>
  {: .text-delta }
- TOC
{:toc}
</details>

## The threshold trade-off

The threshold moves the detector between catching drones early and raising
few false alarms. A false alarm is a run of consecutive false-positive
windows. Three thresholds show the trade-off:

| Threshold | Mean / median TBI (s) | False-positive windows | Drone windows caught | Approaches caught ≥ 3 s before impact |
|---|---:|---:|---:|---:|
| 0.454, preset on validation data | 4.00 / 3.62 | 1.022 % | 26.1 % | 56.5 % |
| 0.631, mean TBI of 3 s | 3.00 / 2.25 | 0.108 % | 19.0 % | 35.8 % |
| 0.707, 80 % caught before impact | 2.69 / 1.88 | 0.055 % | 16.5 % | 28.3 % |

TBI (time before impact) runs from the first alarm to the impact and counts
only the approaches caught before impact. Only the preset threshold was
chosen before the test. The other two were read off the test data, so they
describe the trade-off rather than a setting that could be deployed.

At the preset threshold, 56.5 % of the approaches are caught at least 3 s
before impact, at about 180 false alarms per hour. Raising the threshold to
0.631, where the mean TBI is 3 s, cuts the false-positive windows tenfold, to
about 21 false alarms per hour, while about 35 % of the approaches are still
caught at least 3 s before impact. The [trade-off curves](#trade-off-curves)
below show every threshold in between.

## Time before impact and approach speed

The mean TBI falls steadily with approach speed, by about a third from 80 to
180 km/h. At the preset threshold it falls from 5.0 s to 3.3 s. At the
threshold that gives a mean TBI of 3 s, drones faster than about 120 km/h are
on average detected less than 3 s before impact. The mean counts only the
drones detected before impact, so the drop is partly hidden by the lower
detection rate at high speeds. To see it, plot *Mean time before impact*
against speed in the explorer below.

## Detection and signal-to-noise ratio

Detection rises steeply between −25 and −5 dB window SNR (the level of the
drone against the noise in each window). Most drone windows lie around
−24 dB, where only 10–15 % are detected. Per approach, the mean TBI grows from
2.5 to 6.7 s as the round SNR rises from −17 to +1 dB.

## What the results mean

**RQ2: earlier warnings cost more false alarms.** No threshold gave both early
warnings for most drones and few false alarms. Which balance is best depends
on what a warning is for. If one to two seconds is enough to jump aside
(Verner, 2026), a strict threshold may be useful, but it falls far short of
the 30 seconds that Kværnø (2026) considers optimal. The experts also disagree
on the cost of a false alarm. Kværnø prefers false alarms to late warnings,
while Købsted (2026) warns that they weaken trust. Even 21 false alarms per
hour would probably be too many for continuous use. The trade-off is
therefore reported here rather than a recommended threshold.

**The limit is the sound itself.** A distant drone is far quieter than its
surroundings, and a faster one leaves less time once it becomes audible.
Adjusting the threshold cannot remove this limit. Better detection at low SNR
is needed.

The thresholds other than the preset were chosen on the test data, so they
show the shape of the trade-off rather than the performance to expect at
those settings (Kriegeskorte et al., 2009).

## Explore the results

The explorer below holds every drone round of Test 2: four detectors, the two
drones AnechoicDrone_1 and AnechoicDrone_2, three drone levels, 21 speeds, ten
pitch factors and every
combination of the four distractors, each round started at eleven times.
Pick a metric and a setting to plot it against, and narrow the rounds with the
filters. Every figure is computed in your browser from the summed results of
the run, so it matches what a pass over the rounds gives.

The explorer is for looking around. The results discussed above start from a
model and threshold chosen before the test was run. A small group of rounds can show a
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
