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

35 Fraunhofer recordings of a DJI Phantom 4 drone in flight were played at
60 dB, with each distractor off or at one of ten levels. The setup is
described under
[Evaluation Methods](evaluation-methods.html#test-1-real-drone-test). The
results below are for it30.5.

An earlier run played the 35 ITU ARIS drone clips the same way. It is not
discussed below, but it is kept in the explorer and figures for comparison.

<details open markdown="block">
  <summary>Contents</summary>
  {: .text-delta }
- TOC
{:toc}
</details>

## Separation of drone and no drone

Over all rounds of the Fraunhofer test, most of them with all four
distractors on, it30.5 separates drone windows from no-drone windows only
slightly better than chance. The area under the ROC curve (AUC) is 0.54. At
low false-positive rates the curve lies below the diagonal, so the small gain
comes from the part of the curve far from the validation threshold. At its
threshold of 0.454, fixed before the test on simulated validation data, it
catches 0.56 % of the drone windows at a false-positive rate of 0.77 %.

Without distractors, where the only background is the war soundscape at
60 dB, the AUC rises to 0.74. The detector then ranks drone windows above
no-drone windows reasonably well, but it still catches only 0.50 % of the
drone windows, with no false alarms. The mean confidence on drone windows is
0.062 against a threshold of 0.454, and even the highest-scoring 1 % of drone
windows stay below the threshold.

| Fraunhofer, it30.5 | AUC | Drone windows caught | False-positive windows |
|---|---:|---:|---:|
| All rounds | 0.54 | 0.56 % | 0.77 % |
| No distractors | 0.74 | 0.50 % | 0 % |

The ROC curves are under [Figures the explorer cannot filter](#fraunhofer).

## The effect of each distractor

Raising each distractor alone, with the other three off, shows how it
changes the mean confidence. Without distractors the mean confidence is 0.062
with a drone and 0.029 without one. The explorer below draws the same curves:
pick Fraunhofer, set the metric to *Mean confidence on drone windows* or *on
no-drone windows*, and plot it against a distractor's level. The explorer
gives confidence in percent, so 0.062 reads as 6.2 %.

- **Up to 35 dB**, no distractor changes the confidence when a drone is
  present.
- **Wind and cars** at 50 dB raise the confidence slightly with a drone, to
  0.091 and 0.077, but they raise it more without one.
- **Cars** raise the confidence without a drone the most, to 0.164 at 50 dB,
  so windows without a drone then score higher than windows with one.
- **The helicopter** changes neither.

These are mean confidences with one distractor at a time, for a single model
and 35 recordings of one drone type. They do not cover the combinations of
distractors that make up most of the test.

## What the results mean

**RQ1: the distractors reduce separation, but they do not explain the missed
drones.** Without distractors the ranking is fair, with an AUC of 0.74, yet
only 0.50 % of the drone windows are caught. With distractors the AUC falls to
0.54, while the share caught is practically unchanged at 0.56 %. The low
recall is already there without them. The mean confidence on drone windows is
0.062 against a threshold of 0.454, so the threshold set on simulated
validation data does not carry over to these recordings.

A lower threshold would not be enough with distractors present. The ROC curve
lies below the diagonal at low false-positive rates, where more no-drone
windows than drone windows would trigger an alarm. RQ1 can therefore be
answered for separation, which the distractors reduce to near chance, but not
for their effect on detections at the chosen threshold.

**Why almost every drone is missed.** Since the drones are missed even without
distractors, the cause must lie in the model or the recordings. The model
learned from a single drone type, hovering close to one microphone in one
quiet room (Diao et al., 2022), and was validated on the same dataset.
Validation could therefore show that it had learned this dataset, but not
that it had learned drones in general.

This points to shortcut learning (Geirhos et al., 2020), where a model relies
on features that happen to follow the label. A follow-up check supports this:
noise without a drone was classified as a drone when it was filtered to match
the average spectrum of the training drones. The model seems to rely partly on
overall tone colour, which also depends on microphone, room and distance. A
new headset or terrain could then change its confidence as much as a drone
does. Drone type, distance and field noise were not tested separately, so
their individual roles remain unknown.

**The choice of model.** it30.5 was selected on pilot tests of Test 3, the
first test to be performed, and kept for Tests 1 and 2 so that all three
describe the same system. This favours the AnechoicDrones over the Fraunhofer
recordings. Switching to a model that did better in Test 1 would have turned
the test into a selection step and inflated its result (Kriegeskorte et al.,
2009).

## Explore the results

The explorer below holds every drone round of Test 1, for two data sets:

- **Fraunhofer**: 35 ten-second recordings of a Phantom 4 drone, flying
  linear, random and static paths. This is the run discussed above.
- **ITU ARIS**: the 35 ten-second ITU ARIS drone clips, for comparison.

In each, every clip was played at 60 dB over the war soundscape with every
combination of the four distractors, each off or at one of ten levels, and
started at eleven times. Both detectors, it30 and it30.5, were run. The
explorer opens with it30.5, the version discussed above, and
loads it30 when you tick it. Each detector's data is about 7 MB, so the first
load takes a moment.

Pick a data set, a metric and a setting to plot it against, and narrow the
rounds with the filters. A distractor is drawn as a line over its ten levels,
with a dotted line for the same rounds without it. Every figure is computed in
your browser from the summed results of the run, so it matches what a pass
over the rounds gives.

The explorer is for looking around. The results discussed above start from a
model and threshold chosen before the test was run. A small group of rounds can show a
striking number by chance, so check the round count next to any figure you
use.

<link rel="stylesheet" href="{{ '/assets/results/explorer.css' | relative_url }}">
<div class="rx" data-name="test1" data-load="1" data-x="wind (Pd)" data-sets='[{"name": "Fraunhofer", "src": "{{ "/assets/results/test1/fraunhofer/" | relative_url }}"}, {"name": "ITU ARIS", "src": "{{ "/assets/results/test1/itu_aris/" | relative_url }}"}]'></div>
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

#### Fraunhofer

![ROC curves of it30.5 and it30 over all Fraunhofer rounds, on a linear and a logarithmic false-positive axis]({{ '/assets/results/test1/fraunhofer/figures/roc.svg' | relative_url }})

Each curve compares one detector's confidence on every drone window with its
confidence on every no-drone window, over all rounds. The dots mark each
detector at its frozen threshold. The area under the curve (AUC) for each
group of rounds is:

| Rounds | it30.5 | it30 |
|---|---:|---:|
| All rounds | 0.539 | 0.545 |
| No distractors | 0.738 | 0.752 |
| Only wind | 0.607 | 0.620 |
| Only cars | 0.633 | 0.658 |
| Only helicopter | 0.716 | 0.729 |
| Only insects | 0.717 | 0.725 |
| All distractors on | 0.525 | 0.528 |

"Only" means that distractor at any of its ten levels with the other three off.
Over all rounds:

| Detector | AUC | Hit rate at 0.1 % FPR | Hit rate at 1 % FPR | Hit rate at its threshold | FPR at its threshold |
|---|---:|---:|---:|---:|---:|
| it30.5 | 0.539 | 0.21 % | 0.65 % | 0.56 % | 0.77 % |
| it30 | 0.545 | 0.10 % | 0.53 % | 0.43 % | 0.79 % |

These are window rates pooled over all rounds, so they differ from the
explorer's window recall and FPR, which are averaged round by round. The CSV
also gives each distractor on with the others as set, as the test GUI groups
them.
[Download roc_auc.csv]({{ '/assets/results/test1/fraunhofer/figures/roc_auc.csv' | relative_url }})

![Share of drone rounds detected, and the mean delay to the first alarm, against the false-positive rate as each detector's threshold moves, Fraunhofer]({{ '/assets/results/test1/fraunhofer/figures/threshold_tradeoff.svg' | relative_url }})

Each curve moves one detector's threshold from high to low. A drone round is
detected when an alarm comes from a window that is at least half drone before
the clip ends. The delay is taken over the rounds that are detected, and it is
not drawn where fewer than 100 rounds are. The dots mark each detector at its
frozen threshold.
[Download threshold_tradeoff.csv]({{ '/assets/results/test1/fraunhofer/figures/threshold_tradeoff.csv' | relative_url }})

#### ITU ARIS

![ROC curves of it30.5 and it30 over all ITU ARIS rounds, on a linear and a logarithmic false-positive axis]({{ '/assets/results/test1/itu_aris/figures/roc.svg' | relative_url }})

The same figure for the ITU ARIS clips. The AUC for each group of rounds
is:

| Rounds | it30.5 | it30 |
|---|---:|---:|
| All rounds | 0.472 | 0.423 |
| No distractors | 0.593 | 0.558 |
| Only wind | 0.522 | 0.478 |
| Only cars | 0.527 | 0.487 |
| Only helicopter | 0.555 | 0.514 |
| Only insects | 0.572 | 0.518 |
| All distractors on | 0.464 | 0.415 |

Over all rounds:

| Detector | AUC | Hit rate at 0.1 % FPR | Hit rate at 1 % FPR | Hit rate at its threshold | FPR at its threshold |
|---|---:|---:|---:|---:|---:|
| it30.5 | 0.472 | 12.4 % | 14.5 % | 14.2 % | 0.77 % |
| it30 | 0.423 | 8.8 % | 11.9 % | 11.6 % | 0.79 % |

The no-drone windows are the same in both data sets, the war soundscape and the
distractors without a drone, so the false-positive rates at the thresholds are
the same as for Fraunhofer.
[Download roc_auc.csv]({{ '/assets/results/test1/itu_aris/figures/roc_auc.csv' | relative_url }})

![Share of drone rounds detected, and the mean delay to the first alarm, against the false-positive rate as each detector's threshold moves, ITU ARIS]({{ '/assets/results/test1/itu_aris/figures/threshold_tradeoff.svg' | relative_url }})

The trade-off for the ITU ARIS clips, drawn as for Fraunhofer.
[Download threshold_tradeoff.csv]({{ '/assets/results/test1/itu_aris/figures/threshold_tradeoff.csv' | relative_url }})
