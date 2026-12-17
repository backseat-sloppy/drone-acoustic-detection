---
title: "Test 3: Physical Test"
parent: Results
layout: home
nav_order: 3
---

# Test 3: Physical Test
{: .no_toc }

*How much of the system's performance in the virtual tests carries over to a
physical setup with loudspeakers, a room and FalCom microphones? (RQ3)*

The two AAU drones and the distractors were played through a 39-speaker array
in a sound-padded room at GN, and the same rounds were mixed digitally for
comparison. The setup is described under
[Evaluation Methods](evaluation-methods.html#test-3-physical-test).

> The written results will be added here when they are final in the project paper. The explorer and figures under [Explore the results](#explore-the-results) are already complete.
{: .text-grey-dk-000 }

<details open markdown="block">
  <summary>Contents</summary>
  {: .text-delta }
- TOC
{:toc}
</details>

## Physical against virtual

To be added.

## False alarms

To be added.

## What the results mean

To be added.

## Explore the results

The explorer below holds every round of Test 3 twice: as it was played through
the speaker array and recorded by the FalCom microphones (physical), and as the
same sounds mixed digitally (virtual). That gives 240 drone rounds and 8
no-drone rounds per version: the two AnechoicDrones at five speeds, each
started at three times, over the eight backgrounds, all at a drone level of
80 dB at 1 m with wind at 25 dB in every round.

The two versions are drawn side by side for one detector at a time. The
explorer opens with it30.5, the version the project reports for Test 3. The
summary table gives the physical minus the virtual value. Below the chart, the
round-by-round view pairs each physical round with its virtual twin, so you can
see which rounds changed, not only how the averages moved.

The explorer is for looking around. The results the project reports are the
ones above, chosen before the test was run. Test 3 has few rounds, so check the
round count next to any figure you use.

<link rel="stylesheet" href="{{ '/assets/results/explorer.css' | relative_url }}">
<div class="rx" data-src="{{ '/assets/results/test3/' | relative_url }}" data-name="test3" data-series="version" data-x="speed_kmh"></div>
<script src="{{ '/assets/results/explorer.js' | relative_url }}" defer></script>

The data files are built from the two run folders with
`scripts/report_results/build_explorer_data.py`. The physical run also played
two further drones, Steady_10 and Steady_07. They are left out here, as in the
project paper.

### Figures the explorer cannot filter

These figures need the score of every window, not only each round's result at
the frozen threshold, so they are drawn once over all rounds of both versions
with `scripts/report_results/build_static_figures.py`. They show it30.5. The
CSV file under each figure holds it30 as well.

#### ROC curves

![ROC curves of it30.5 for the physical and the virtual version of Test 3, on a linear and a logarithmic false-positive axis]({{ '/assets/results/test3/figures/roc.svg' | relative_url }})

Each curve compares it30.5's confidence on every drone window with its
confidence on every no-drone window, over all rounds of one version. The dots
mark the frozen threshold. The area under the curve (AUC) for each group of
rounds is:

| Rounds | Physical | Virtual |
|---|---:|---:|
| All rounds | 0.806 | 0.770 |
| No distractors | 0.823 | 0.836 |
| Only cars | 0.840 | 0.847 |
| Only helicopter | 0.820 | 0.795 |
| Only insects | 0.812 | 0.766 |
| All distractors on | 0.795 | 0.686 |

Wind plays in every round, so "no distractors" means wind and the war
soundscape only, and "only" means that distractor on with the other two off.
Over all rounds:

| Version | AUC | Hit rate at 0.1 % FPR | Hit rate at 1 % FPR | Hit rate at its threshold | FPR at its threshold |
|---|---:|---:|---:|---:|---:|
| Physical | 0.806 | 16.5 % | 43.2 % | 46.9 % | 1.46 % |
| Virtual | 0.770 | 16.0 % | 32.8 % | 43.8 % | 5.24 % |

These are window rates pooled over all rounds, so they differ from the
explorer's window recall and FPR, which are averaged round by round. The
project paper's recall also counts the windows that overlap the drone's start
as drone windows, so it is a little lower.
[Download roc_auc.csv]({{ '/assets/results/test3/figures/roc_auc.csv' | relative_url }})

#### Confidence before impact

![Mean confidence of it30.5 over the drone file with the impact at 10 seconds, physical against virtual, one panel per speed]({{ '/assets/results/test3/figures/confidence_over_time.svg' | relative_url }})

The mean confidence at each moment of the drone file, with the impact at
10 s, over the 48 drone rounds at each speed in each version: both drones, the
three start times and the eight backgrounds.
[Download confidence_over_time.csv]({{ '/assets/results/test3/figures/confidence_over_time.csv' | relative_url }})
(every version, detector, speed and moment, with the middle half of the rounds).

#### Trade-off curves

![Share of drone rounds detected at least 3 seconds before impact, and the mean time before impact, against the false-positive rate as the threshold moves, physical against virtual]({{ '/assets/results/test3/figures/threshold_tradeoff.svg' | relative_url }})

Each curve moves it30.5's threshold from high to low in one version. The
false-positive rate is the share of no-drone windows at or above the threshold.
Each version has 35.6 minutes of no-drone audio, about 17,100 windows, so the
curves stop at a rate of about 0.00006, one alarming window. The mean time before impact is taken over
the rounds that are detected, and it is not drawn where fewer than 100 rounds
are. The dots mark the frozen threshold.
[Download threshold_tradeoff.csv]({{ '/assets/results/test3/figures/threshold_tradeoff.csv' | relative_url }})
(every threshold in steps of 0.001, with separate false alarms per hour).
