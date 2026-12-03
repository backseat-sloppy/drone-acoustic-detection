# Findings: live demo test (test 3, speaker array)

Draft for the project report. Sources: the two run folders

- `artifacts/complete_test/FINAL TEST/FINAL_PHYS_COMPLETE_no_Steady_10_Steady_07` (array)
- `artifacts/complete_test/FINAL TEST/FINAL_PHYS_COMPLETE_VirtualEdition_no_Steady_10_Steady_07` (virtual)

Numbers are from their `summary.csv` and `rounds.csv` (report entries 300, 304, 310 and 319).
Nothing was scored again for this text.

## Test conditions

| | |
|---|---|
| Plan | `plan_modified`: 20 s rounds, the drone flies in and hits at the microphone (closest 1 m, Doppler, ground reflection, outdoor reverb), 80 dB at 1 m |
| Drones | Two of our own recordings, `drone1_2` and `drone_2`, 120 rounds each (5 speeds 80-180 km/h x 3 start times x 8 backgrounds) |
| Background | War soundscape (60 dB) and wind (25 dB) in every round; cars (10 dB), helicopter (50 dB) and insects (30 dB) each on or off, all 8 combinations |
| No-drone rounds | 8 (one per background) |
| Array run | 39-speaker array driven by REAPER, recorded by two microphones (Fireface inputs 9 and 10) and averaged, 2026-11-25 |
| Virtual run | The same plan mixed digitally (no speakers, room or microphones), same war track (`mix.wav`), same digital SNR in every round |
| Detectors | it30 CRNN half s1 and it30.5 CRNN ir s0, each at its own frozen threshold (0.4646 and 0.4539) |
| Windows | 1 s window, 125 ms hop (from the window count per round); the drone phase lasts 1 s past impact (buffer) |
| Digital SNR of the drone rounds | mean -4.0 dB (range -9.9 to +7.9 dB) |

**Important limitations, to state in the report:**

1. **This is a selected subset.** The full test had four drones (488 rounds). The two ITU ARIS drones
   (Steady_07 and Steady_10) were left out *after* their results were seen: Steady_10 was almost never
   detected (recall 0.003) and Steady_07 poorly (0.18-0.23). The numbers below describe our own two drones
   only, under conditions the detectors handle best. The full 488-round result (entry 300) remains the
   result of record and should be reported beside these: recall 0.29, drone rounds detected 72 %.
2. **No baselines.** `comb` and `lgbm` were not in the plan, so there is nothing to compare against.
3. **Only 8 no-drone rounds** (about 160 s of audio per detector). The false-alarm figures for rounds
   without a drone rest on very little data; the larger no-drone sample is the parts of the drone rounds
   before the drone (17 112 windows).
4. One room, one position, one day, one playback gain.
5. Whether `drone1_2` and `drone_2` (or recordings from the same sessions) were in the detectors' training
   data has not been checked here. If they were, the results are optimistic.

## Finding 1: the drone is almost always detected before impact

| Array | it30 | it30.5 |
|---|---|---|
| Drone rounds with an alarm before impact | 239/240 (99.6 %) | 237/240 (98.8 %) |
| Time before impact of the first alarm, mean / median | 6.1 s / 7.0 s | 5.8 s / 7.0 s |
| Rounds with the first alarm at least 3 s before impact | 206/240 (86 %) | 191/240 (80 %) |
| Recall (share of drone windows over the threshold) | 0.49 | 0.47 |
| Precision | 0.96 | 0.97 |

The detectors raise an alarm in almost every approach, typically around 6-7 s before impact, which lies in
or above the 3-7 s band of test 2. Recall per window is under 0.5: the confidence crosses the threshold
early but does not stay above it for the whole approach. The "first alarm" is the first window above the
threshold that is at least half drone; a single crossing counts, so a spurious crossing during the drone
phase is also counted as a detection.

## Finding 2: confidence separates drone from no drone

| Array, mean confidence | it30 | it30.5 |
|---|---|---|
| Drone windows | 0.475 | 0.442 |
| No-drone windows in the drone rounds | 0.060 | 0.060 |
| No-drone rounds | 0.048 | 0.048 |

Judged as test 3 is judged (confidence high with a drone, low without), the drone's mean confidence is
about eight times the no-drone confidence. With a mean around 0.45 against thresholds of 0.45-0.46,
however, the confidence during an approach is only moderately high.

## Finding 3: false alarms are rare per window, but common per round

| Array | it30 | it30.5 |
|---|---|---|
| False positive rate, all no-drone windows | 2.1 % (354/17 112) | 1.5 % (250/17 112) |
| False positive rate, the 8 no-drone rounds | 0.9 % (11/1224) | 0.6 % (7/1224) |
| No-drone rounds with at least one false alarm | 3/8 | 2/8 |
| Drone rounds with a false alarm before or after the drone | 42 % | 34 % |

it30.5 gives about 30 % fewer false alarms than it30 at almost the same recall and lead time. Its
detection comes slightly later (mean 5.8 s against 6.1 s before impact).

## Finding 4: the helicopter is the hardest distractor; cars and insects matter little

Array, 120 drone rounds per row (30 for the first two rows):

| Condition | it30: recall / mean s before impact / rounds with a false alarm | it30.5: recall / mean s / false alarm |
|---|---|---|
| No distractors (war + wind only) | 0.59 / 7.6 s / 63 % | 0.58 / 7.3 s / 53 % |
| All three distractors | 0.36 / 4.9 s / 13 % | 0.33 / 4.3 s / 10 % |
| Helicopter off / on | 0.60 / 0.39, 7.2 / 5.1 s | 0.58 / 0.35, 7.0 / 4.6 s |
| Cars off / on | 0.49 / 0.49, 6.1 / 6.2 s | 0.46 / 0.47, 5.9 / 5.8 s |
| Insects off / on | 0.51 / 0.48, 6.4 / 5.8 s | 0.48 / 0.45, 6.2 / 5.5 s |

The helicopter (50 dB) lowers recall by about 0.2 and the lead time by about 2 s; it is the only
distractor with a clear effect on detection. Cars at 10 dB have no visible effect. The share of rounds with
a false alarm is *higher* without the helicopter (66 % against 18 % for it30). A likely reading, not tested,
is that the helicopter lowers the confidence overall, including on the war sounds that cause false alarms.

## Finding 5: the drone recordings differ

| Array | it30: recall / mean s before impact | it30.5 |
|---|---|---|
| `drone1_2` | 0.60 / 6.9 s | 0.56 / 6.5 s |
| `drone_2` | 0.39 / 5.3 s | 0.38 / 5.1 s |

Speed matters less: recall falls from about 0.60 at 80 km/h to about 0.40 at 180 km/h (both detectors).
With four drone recordings in the full test, one detected well, one moderately, one poorly and one almost
never, the drone sound itself is the largest source of variation in this test.

## Finding 6: the physical array gives better results than the digital simulation

| | it30: array | it30: virtual | it30.5: array | it30.5: virtual |
|---|---|---|---|---|
| Recall | 0.49 | 0.41 | 0.47 | 0.44 |
| False positive rate, all no-drone windows | 2.1 % | 7.5 % | 1.5 % | 5.2 % |
| Precision | 0.96 | 0.87 | 0.97 | 0.92 |
| Alarm before impact | 239/240 | 237/240 | 237/240 | 236/240 |
| Mean s before impact | 6.1 | 5.5 | 5.8 | 5.4 |
| Drone rounds with a false alarm | 42 % | 54 % | 34 % | 49 % |

Paired over the same 240 drone rounds (95 % bootstrap over rounds; the rounds share two drone files, so
the intervals are too narrow): array minus virtual recall +0.080 (0.062 to 0.099) for it30 and +0.030
(0.011 to 0.050) for it30.5; false positive rate -5.6 points (-7.2 to -4.1) and -3.9 points (-5.1 to -2.7).

The same audio gives fewer false alarms and higher recall when it is played through the speakers and
recorded. The ablation of entry 306 points to the room as the cause of the false-alarm difference: the
echo and spreading over 39 speakers account for about half, and the room's noise floor for the rest. A
hypothesis, not tested, is that the networks were trained on real recordings, which have echo and a noise
floor, whereas the digital mix has digital silence and dry gunshots. In the virtual run insects cause many
false alarms (83 % of rounds with insects, 25 % without, it30); in the array run they do not (43 % and 42 %).
For the report: a purely digital test underestimates the detectors here, so digital results are a
conservative estimate of behaviour in a real acoustic setting, at least in this room.

## Finding 7: thresholds set by the number of false alarms allowed

The detectors' own thresholds (0.45-0.46) give 120-180 false alarms in the 35.6 minutes of no-drone audio
on the array, about 200-300 an hour. The tables below move the threshold up until only N false alarms remain.

**Definitions.**
- *No-drone audio:* the 8 no-drone rounds plus the parts of every drone round before the drone and after impact + 1 s:
  17 112 hops of 125 ms = 35.6 min per detector, all backgrounds.
- *False alarm:* one event, a run of consecutive no-drone hops at or above the threshold (a burst of 20 windows
  above the threshold is one false alarm, not 20).
- *Threshold for N:* the lowest threshold that leaves at most N events, placed halfway between two neighbouring
  no-drone scores.
- *Caught:* the approach has a window at or above the threshold that is at least half drone and ends no later
  than impact. *Time before impact:* from that first window to impact, over the caught approaches. The longest
  possible is about 9.3 s (80 km/h) down to 8.5 s (180 km/h).
- *Per hour:* N / 35.6 min x 60. N = 1 is therefore 1.7 an hour.

**These thresholds are chosen on the test data itself.** They show what each detector *can* do on this
test (an operating curve, like an ROC curve). They are not a validated setting: a threshold for deployment
must be set on validation audio and then checked on new test audio. With only 35.6 min of no-drone audio,
"0 false alarms" means fewer than about 1 in 35 min. It does not mean none.

### Speaker array

| False alarms (per hour) | it30: threshold | caught | at least 3 s before | mean / median s before impact | it30.5: threshold | caught | at least 3 s before | mean / median s |
|---|---|---|---|---|---|---|---|---|
| 0 (0) | 0.9978 | 100/240 (42 %) | 40 | 2.7 / 2.3 | 0.9818 | **144/240 (60 %)** | 74 | 3.2 / 3.0 |
| 1 (1.7) | 0.9974 | 110/240 (46 %) | 43 | 2.7 / 2.3 | 0.9815 | 145/240 (60 %) | 74 | 3.2 / 3.0 |
| 2 (3.4) | 0.9964 | 119/240 (50 %) | 55 | 3.1 / 2.5 | 0.9770 | 153/240 (64 %) | 80 | 3.4 / 3.0 |
| 3 (5.0) | 0.9955 | 130/240 (54 %) | 59 | 3.1 / 2.4 | 0.9759 | 156/240 (65 %) | 81 | 3.4 / 3.0 |
| 5 (8.4) | 0.9916 | 157/240 (65 %) | 80 | 3.5 / 3.0 | 0.9640 | 171/240 (71 %) | 89 | 3.6 / 3.1 |
| 10 (17) | 0.9697 | 197/240 (82 %) | 121 | 4.2 / 3.9 | 0.9407 | 188/240 (78 %) | 106 | 4.0 / 3.4 |
| 20 (34) | 0.9343 | 209/240 (87 %) | 138 | 4.7 / 4.9 | 0.8671 | 209/240 (87 %) | 133 | 4.6 / 4.3 |
| 50 (84) | 0.7570 | 234/240 (98 %) | 171 | 5.3 / 5.9 | 0.6419 | 233/240 (97 %) | 168 | 5.3 / 5.6 |
| own threshold: 180 / 119 (303 / 200) | 0.4646 | 239/240 | 206 | 6.2 / 7.0 | 0.4539 | 237/240 | 191 | 5.8 / 7.0 |

### Virtual (digital mix), the same rounds

| False alarms (per hour) | it30: threshold | caught | at least 3 s before | mean / median s | it30.5: threshold | caught | at least 3 s before | mean / median s |
|---|---|---|---|---|---|---|---|---|
| 0 (0) | 0.9994 | 27/240 (11 %) | 7 | 2.2 / 2.1 | 0.9984 | 51/240 (21 %) | 18 | 2.5 / 1.9 |
| 1 (1.7) | 0.9964 | 111/240 (46 %) | 55 | 3.2 / 2.9 | 0.9975 | 77/240 (32 %) | 27 | 2.7 / 2.0 |
| 2 (3.4) | 0.9919 | 142/240 (59 %) | 83 | 3.7 / 3.4 | 0.9961 | 109/240 (45 %) | 35 | 2.7 / 2.0 |
| 3 (5.0) | 0.9903 | 145/240 (60 %) | 88 | 3.8 / 3.4 | 0.9952 | 116/240 (48 %) | 40 | 2.8 / 2.1 |
| 5 (8.4) | 0.9896 | 148/240 (62 %) | 91 | 3.8 / 3.4 | 0.9821 | 163/240 (68 %) | 81 | 3.4 / 2.9 |
| 10 (17) | 0.9823 | 168/240 (70 %) | 103 | 4.0 / 3.6 | 0.9654 | 186/240 (78 %) | 99 | 3.5 / 3.3 |
| 20 (34) | 0.9688 | 179/240 (75 %) | 113 | 4.1 / 3.9 | 0.9219 | 209/240 (87 %) | 118 | 3.8 / 3.4 |
| 50 (84) | 0.9089 | 205/240 (85 %) | 138 | 4.5 / 4.9 | 0.8388 | 217/240 (90 %) | 137 | 4.3 / 3.9 |
| own threshold: 333 / 270 (560 / 454) | 0.4646 | 237/240 | 185 | 5.5 / 6.3 | 0.4539 | 236/240 | 184 | 5.4 / 5.8 |

![Drones caught against false alarms](figures/live_demo_caught_vs_false_alarms.png)

**What the sweep shows.**

1. **it30.5 on the array catches 60 % of approaches with no false alarm at all** in 35.6 min, on average 3.2 s
   before impact. it30 catches 42 % there. Below about 5 false alarms an hour, it30.5 is clearly the better
   detector. From about 10 an hour upwards the two are equal.
2. **The own thresholds are far too low for an alarm.** They catch everything, but give one false alarm
   every 12-18 s of no-drone audio. Raising the threshold to about 0.97-0.99 removes nearly all false alarms
   and keeps 60-80 % of the catches.
3. **Fewer false alarms cost warning time as well as catches.** At 0-1 false alarms the drone is caught on average
   about 3 s before impact (median 2.3-3.0 s). At 50 false alarms it is about 5.3 s, and at the own threshold 6 s. The
   detectors are confident only close to impact. A high threshold catches the drone in its last seconds.
4. **The confidence scale is crowded near 1.** The useful thresholds for few false alarms lie between 0.96 and
   0.998. From 0 to 10 false alarms the threshold moves only from 0.998 to 0.970 (it30) and from 0.982 to
   0.941 (it30.5). The threshold is therefore sensitive, and a threshold carried over from
   another room or recording chain can shift the false-alarm rate a lot.
5. **The array is easier than the digital mix at strict thresholds.** With no false alarm, the virtual run
   catches 11-21 % against 42-60 % on the array. In the digital mix a few very confident no-drone events (at
   0.998-0.999) set the bar. Which sounds they are was not checked. Finding 6 suggests insects and the dry war shots.
6. **Per group at 2 false alarms (array):** `drone1_2` is caught in 78/120 and 90/120 approaches (it30, it30.5),
   `drone_2` in 41/120 and 63/120. With the helicopter on, 48/120 and 57/120 are caught, and with it off 71/120 and 96/120.
   At 80 km/h 35/48 and 37/48 are caught, at 180 km/h 15/48 and 20/48. Faster approaches are caught less often at strict thresholds.

## Summary for the report

- On our own two drone recordings in the speaker array, both CRNNs warned before impact in 99 % of
  approaches, on average 6 s before, with mean drone confidence 0.44-0.48 against 0.05-0.06 without a drone.
- it30.5 (trained with the measured microphone impulse response) gives about 30 % fewer false alarms than
  it30 at the same recall; it30 warns slightly earlier.
- The helicopter is the distractor that matters; cars and insects at these levels barely do.
- The physical test was easier for the detectors than the digital one, mostly through fewer false alarms.
- These numbers exclude the two ITU ARIS drones, which were removed after their results were seen. On the
  full test with all four drones, recall is 0.29 and 72 % of drone rounds are detected; Steady_10 is
  almost never detected. That is the headline result, and the gap between our recordings and the ITU ARIS
  drones is itself a finding: performance depends strongly on the drone.
