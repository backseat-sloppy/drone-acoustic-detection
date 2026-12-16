---
title: Method
layout: home
nav_order: 3
---

# Method
{: .no_toc }

The project combined two kinds of method. Expert interviews were used to define
the problem: what a detector must do to be useful for a soldier at the front.
An iterative, experimental development process was used to find the best
detector for that problem, and three tests were designed to judge the result.

<details open markdown="block">
  <summary>Contents</summary>
  {: .text-delta }
- TOC
{:toc}
</details>

## Expert interviews to define the problem

The project started from a broad problem statement: *"How can a machine
learning detection system be developed to detect drones for military
headsets?"* To narrow it down, three Danish experts in drones and counter-drone
systems were interviewed:

| Expert | Background |
|---|---|
| Major Jarl Købsted | Head of a newly formed drone and counter-drone department in the Royal Danish Air Force, who introduced the Air Force's first counter-drone systems |
| Thorbjørn Verner | Engineer at the defence technology company FalCom, with ten years in the Danish frogman corps |
| Ole Kværnø | Retired brigadier general and director of the National Centre for Defence Robotics and Autonomy |

The interviews were semi-structured. They followed a prepared guide on the role
of drones in war, current counter-drone sensors, environmental factors, and how
a warning should work, and they followed up on what the interviewee raised.
Each interview was recorded with the interviewee's consent and transcribed in
full in Danish (see [Interview Transcriptions](interview-transcriptions.html)).
The interviews took place in July, October and December 2026. The stated
purpose, given at the start of each interview, was *"to help define a more
specific problem statement, where we clarify gaps in our problem statement that
lie outside our expertise"*.

The interviews were chosen over a literature-only approach because the
operational questions (how much warning is enough, how many false alarms are
acceptable, what a soldier does with an alarm) are not answered in the acoustic
detection literature, which reports accuracy on recordings. The table shows how
the main statements of the interviews were turned into design decisions.

| What the experts said | Design decision |
|---|---|
| Ukrainian soldiers ask for a warning 1 to 2 s before a drone hits, so they can jump aside. They should not look for the drone or try to shoot it (Verner) | Detect presence only. Localisation, tracking and drone type are out of scope. The output is one warning, not a direction. |
| "Time is the crucial factor". Time is far more important than accuracy, and false positives are preferable to late warnings (Kværnø) | How early a drone is detected is a research question of its own (RQ2), measured as the time before impact (TBI) in the Modified Drone Test. |
| Many false positives make operators stop trusting the system, so that a real drone is dismissed (Købsted) | False alarms are counted as events a soldier would experience, and their cost is weighed against the warning time (RQ2). |
| Fibre-optic FPV drones cannot be detected by RF sensors (Købsted, Verner) | A passive acoustic sensor, which works regardless of how the drone is controlled. |
| For an acoustic sensor, background noise has a huge influence (Købsted). At the front there is "smoke, noise and dirt" and drone noise all the time (Kværnø) | A war soundscape plays in every test round, with distractors on top. |
| FPV drones fly at 200 to 300 km/h. A headset may hear one at about 200 m, which at 200 km/h leaves a few seconds (Verner) | Warnings are judged against 3 s before impact: 200 m at 200 km/h is 3.6 s. The test speeds (80 to 180 km/h) lie below the speeds reported for FPV drones. |
| The detector should decide in under half a second, scanning short windows continuously (Verner) | 1 s windows with a new decision every 125 ms. |

The experts did not agree on everything. Kværnø would accept false positives to
gain time, while Købsted warned that false positives destroy trust. The
trade-off between the two is what the Modified Drone Test asks: how the
classification threshold can be tuned to maximise TBI while allowing a minimal
false alarm rate.

## An iterative development process

The detector was developed through 35 iterations between 9 October and
26 November 2026. Each iteration followed the same loop: **hypothesis, change
one thing, train, evaluate, record, decide the next step**. Every step was
recorded in a lab notebook (the project's
[report log](https://github.com/backseat-sloppy/drone-acoustic-detection/blob/master/docs/REPORT.md),
about 440 entries). By rule, an entry was written before the next step started
and was never rewritten. A wrong entry was corrected by a new one.

Each iteration opened with a box written *before* any training. It stated what
changed from the previous iteration, why (the evidence), what was kept the
same, the hypothesis, and how it would be judged, with the measurement and its
pass mark. All 35 iteration boxes state the change, the reason, the hypothesis
and the judging rule, and 34 also state what was kept the same (iteration 1 had no
predecessor). The verdict was then taken against that rule, also when the rule
failed narrowly. Fixing the rule first keeps a result from being read in
whatever way looks best afterwards.

Before a large decision (a new model family, a new frontend, a changed
evaluation protocol, or abandoning a line of work) a structured critique was
held, called the *council*. Three independent reviewers were given the same
brief: a Devil's Advocate looking for flaws, a Scholar comparing the plan with
published practice without knowing the project, and a Problem Solver proposing
the simplest working alternative. The team weighed their answers and decided.
Sixteen councils were held, and 14 of the 35 iterations started with one.

### What the iterations changed

The table classifies the iterations by what they changed and by the outcome of
their own pre-stated rule. The classification is in
`scripts/report_method/iterations.csv` and is counted by
`scripts/report_method/tally.py`.

| What was changed | Iterations | Rule held | Held in part | Failed | Other |
|---|---|---|---|---|---|
| Training data (recipes, negatives, simulation, room response) | 20 | 4 | 0 | 13 | 2 failed narrowly but carried forward, 1 without verdict |
| Training settings (window length, data size, loss weight) | 4 | 1 | 3 | 0 | |
| Model family (Edge Impulse CNN, pretrained PANNs) | 4 | 0 | 0 | 4 | |
| Frontend (MFCC, linear spectrogram, bandpass, Wiener, PCEN) | 3 | 0 | 0 | 3 | |
| Decision stage (averaging, median filter) | 2 | 0 | 0 | 2 | |
| Labels (relabelled Nightjar segments) | 1 | 0 | 0 | 1 | |
| Final-model training (not an experiment) | 1 | | | | |
| **Total** | **35** | **5** | **3** | **23** | **3** |

Three patterns stand out.

1. **Most hypotheses failed.** Of 34 experiments, 8 (24 %) met their rule fully
   or in part, and 23 (68 %) failed. A failed iteration was not wasted. It ruled
   out a direction under controlled conditions and was recorded with the same
   care as a success.
2. **The gains came from the data, not from the architecture.** Every attempt to
   replace the model family (4), the frontend (3) or the decision stage (2)
   failed, so the small convolutional networks on a 64-band log-mel spectrogram
   stayed, with the CRNN as the main model. All successes came from changes to
   the training data and training settings. Examples are pooling all recording
   rigs with speed perturbation (iteration 5), a 2 s window (iterations 16 and
   17), a simulated outdoor world built from clean drone recordings
   (iteration 25), and, for the Physical Test, training audio played through the
   measured impulse response of the test room (iteration 30.5).
3. **The process corrected itself.** By iteration 12, three different
   training-data recipes reached the same separation (AUC 0.932 against 0.930)
   and only moved the operating point. The log concluded that the training-data
   levers had run out on the pooled recordings. That led first to pretrained
   models (iterations 13 and 14, which failed and were followed by a council on
   what to do next). Later it led to the simulated world (iteration 25, after
   its own council), the line the final model comes from.

### Who started an iteration

Twelve of the experiments were started by the previous result alone. The other
22 were started at the request of a team member or the supervisor, usually also
citing evidence. The two kinds did equally well: 3 of 12 evidence-led and 5 of
22 requested iterations met their rule fully or in part (25 % and 23 %).
Requests became more common as the tests came closer: 9 of the first 17
experiments against 13 of the last 17.

### Exceptions

Iterations 30 and 30.5 failed their rules narrowly. For example, iteration
30.5's faint-drone confidence through the room was 0.749 against the bar of
0.750. They were still carried forward, because their main effect was clear:
iteration 30 halved the confidence without a drone (0.193 to 0.102) at
unchanged AUC, and iteration 30.5 removed most of the room's effect on the
detector: through the room, confidence without a drone was 0.111 against
iteration 30's 0.163. This is the clearest case of a pre-stated rule being
overridden. The last iteration, 32, added random acoustic paths and a real
noise floor to the training and failed, so the final models are those of
iterations 30 and 30.5.

## What was weighted, and why

What counted as "better" changed during the project, each time for a stated
reason.

| Period | What was weighted | Why |
|---|---|---|
| 9-14 Oct | Separation on a recording chain the model had never seen: false alarms at 95 % recall, target 5 % | Iteration 1 reached a validation AUC of 0.99 while its score *rose* with distance to the drone. It had learned the recording equipment, not the drone. |
| 14-21 Oct | Recall at 100 to 200 m | The operational scenario: an alarm at least 3 s before impact, which at about 50 m/s means about 150 m |
| 21 Oct - 9 Nov | MoSCoW requirements R1-R5: detect a drone, recall 95 %, at most 5 % false positives, precision 95 %, and a warning 3 s before impact | The coming real test. Range was no longer the main concern. |
| From 9 Nov | Confidence with a drone as high as possible, then confidence without a drone as low as possible, with the war soundscape first, then wind, then cars, helicopter and insects | Decided by Nicolai and Mads (9 Nov). Numeric pass marks were dropped: models were compared with each other under identical conditions instead. |
| Final test | Three research questions: the effect of distractors (RQ1), how early a drone is detected and at what cost in false alarms (RQ2), and how much of the virtual performance carries over to a physical setup (RQ3) | No single metric could combine recall, false alarms, TBI and distractors without weighting them, and the experts gave different priorities. The trade-offs are reported instead (see [Purpose of the Project](purpose-of-project.html)). |

The weighting follows the interviews. Confidence with a drone came first because
a missed or late warning costs the soldier the chance to take cover (Verner,
Kværnø). Confidence without a drone came second because false alarms destroy
trust (Købsted). The war soundscape is the main background because it is the
environment the detector is meant for.

## Keeping the evaluation honest

Four rules applied to every iteration:

- **Split by recording, never by clip.** Neighbouring windows from one
  recording share the microphone, the site and the background, so a random
  split measures recognition of the recording, not of the drone. Data was split
  by session or by recording rig. In most iterations one whole rig was held out
  and never trained on.
- **Tune on validation, not on test.** Model choices, thresholds and early
  stopping used a validation split from the training sources. Each detector's
  threshold was fixed on simulated validation data before any test.
- **A sealed test set.** The ITU ARIS recordings used in the tests were never
  used for training, as background audio, or for tuning. The rule is enforced
  in code. To tune without touching ITU ARIS, a development copy of an earlier
  version of the Real Drone Test was built from drone recordings no model was
  trained on (Lund and Halmstad).
- **Baselines.** During development, new models were compared with two simple
  detectors: a harmonic comb filter with no training, and a LightGBM model on
  MFCC statistics. A neural network that cannot beat them is not worth its
  complexity. The baselines were not included in the final test runs.

## Testing methodology

The detector was judged in three tests, the Real Drone Test, the Modified Drone
Test and the Physical Test, described under
[Evaluation Methods](evaluation-methods.html). They run from the most
controlled to the most realistic, and each answers a question the others
cannot.

All three tests used the same model. They read 1 s windows of 16 kHz audio
every 125 ms and recorded the detector's confidence for every window. Every
round stores when the drone is present, which drone it is, and which
backgrounds are on, so windows with and without a drone can be separated
afterwards and grouped by any of these.

### How to read the data

- **Confidence is a score, not a probability.** A confidence of 0.7 does not
  mean a 70 % chance of a drone. It is only meaningful compared with the same
  detector's confidence without a drone, or with another detector under
  identical conditions.
- **Windows are not independent samples.** With a 1 s window and a 125 ms hop,
  each moment of audio is in eight windows, and all windows of one round share
  one recording and one background. A percentage over thousands of windows
  therefore looks far more precise than it is. The number that limits how far a
  result generalises is the number of drone recordings, not the number of
  windows.
- **Use the measured SNR, not the set level.** A level set in the test plan is
  not the signal-to-noise ratio the detector meets. A war soundscape is loud
  only part of the time, so the measured SNR can differ a lot from the set
  levels.
- **The test data may not steer the design.** The ITU ARIS recordings and the
  test backgrounds only score finished models. If a test result is used to
  choose a model or a threshold, that result is no longer an unbiased test.
