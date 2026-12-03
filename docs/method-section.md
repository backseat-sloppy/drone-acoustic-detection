# Method (draft for the report)

Draft of the method section of the P7 report, written to sit before the findings (`docs/findings-live-demo-test.md`).
Every number comes from `docs/REPORT.md`, the interview transcriptions in `docs/Transcriptions/`, or
`scripts/report_method/tally.py` (run: `uv run python scripts/report_method/tally.py`). Points the authors must
check or fill in are marked **[CHECK]**. Report entry 322 logs this draft.

---

## 5 Method

The project combined two kinds of method. Expert interviews were used to define the problem: what a detector
must do to be useful for a soldier at the front. An iterative, experimental development process was used to
find the best detector for that problem, and three tests were designed to judge the result. This section
describes each, why it was chosen, and what it was meant to show.

### 5.1 Research methodology

#### 5.1.1 Expert interviews to define the problem

The project started from a broad problem statement: *"How can a machine learning detection system be developed
to detect drones for military headsets?"* To narrow it down, three Danish experts in drones and counter-drone
systems were interviewed:

| Expert | Background |
|---|---|
| Major Jarl Købsted | Head of a newly formed drone and counter-drone department in the Royal Danish Air Force (Flyverkommandoen); introduced the Air Force's first counter-drone systems |
| Thorbjørn Verner | Engineer at the defence technology company FalCom; ten years in the Danish frogman corps |
| Ole Kværnø | Retired brigadier general; director of the National Centre for Defence Robotics and Autonomy |

The interviews were semi-structured. They followed a prepared guide on the role of drones in war, current
counter-drone sensors, environmental factors, and how a warning should work, and they followed up on what the
interviewee raised. Each interview was recorded with the interviewee's consent and transcribed in full in Danish
(Appendix **[CHECK: appendix number]**). The interviews took place on **[CHECK: dates]**. The stated purpose,
given at the start of each interview, was *"to help define a more specific problem statement, where we clarify
gaps in our problem statement that lie outside our expertise"*.

The interviews were chosen over a literature-only approach because the operational questions (how much warning
is enough, how many false alarms are acceptable, what a soldier does with an alarm) are not answered in the
acoustic detection literature, which reports accuracy on recordings (Section 3). Table 4 shows how the main
statements of the interviews were turned into design decisions.

| What the experts said | Design decision |
|---|---|
| Ukrainian soldiers ask for a warning 1 to 2 s before a drone hits, so they can jump aside; they should not look for the drone or try to shoot it (Verner) | Detect presence only. Localisation, tracking and drone type are out of scope. The output is one warning, not a direction. |
| "Time is the crucial factor"; time is far more important than accuracy, and false positives are preferable to late warnings (Kværnø) | Confidence *with* a drone is ranked first; time before impact is a test of its own (test 2). |
| Many false positives make operators stop trusting the system, so that a real drone is dismissed (Købsted) | Confidence *without* a drone is ranked second, and false alarms are counted as events a soldier would experience (test 3). |
| Fibre-optic FPV drones cannot be detected by RF sensors (Købsted, Verner) | A passive acoustic sensor, which works regardless of how the drone is controlled. |
| For an acoustic sensor, background noise has a huge influence (Købsted); at the front there is "smoke, noise and dirt" and drone noise all the time (Kværnø) | The war soundscape is the main test background; distractors come second. |
| FPV drones fly at 200 to 300 km/h; a headset may hear one at about 200 m, which at 200 km/h leaves a few seconds (Verner) | Test speeds up to 200 km/h. The 3 s warning target (Section 2) matches this: 200 m at 200 km/h is 3.6 s. |
| The detector should decide in under half a second, scanning short windows continuously (Verner) | 1 s windows with a new decision every 125 ms. |

The experts did not agree on everything. Kværnø would accept false positives to gain time, while Købsted warned
that false positives destroy trust. The project resolved this with a ranking rather than a single number:
confidence with a drone comes first and confidence without a drone second (Section 5.1.3). The trade-off itself
is shown by the threshold analysis of the findings (Section 7.4).

#### 5.1.2 An iterative development process

The detector was developed through 34 iterations between 9 October and 25 November 2026. Each iteration
followed the same loop: **hypothesis, change one thing, train, evaluate, record, decide the next step**. Every
step was recorded in a lab notebook (the project's report log, 430 entries). By rule, an entry was written
before the next step started and was never rewritten; a wrong entry was corrected by a new one.

Each iteration opened with a box written *before* any training. It stated what changed from the previous
iteration, why (the evidence), what was kept the same, the hypothesis, and how it would be judged, with the
measurement and its pass mark. All 34 iteration boxes state the change, the reason, the hypothesis and the
judging rule; 33 also state what was kept the same (iteration 1 had no predecessor). The verdict was then taken
against that rule, also when the rule failed narrowly. Fixing the rule first keeps a result from being read in
whatever way looks best afterwards.

Before a large decision (a new model family, a new frontend, a changed evaluation protocol, or abandoning a line
of work) a structured critique was held, called the *council*. Three independent reviewers were given the same
brief: a Devil's Advocate looking for flaws, a Scholar comparing the plan with published practice without
knowing the project, and a Problem Solver proposing the simplest working alternative. The team weighed their
answers and decided. Sixteen councils were held, and 13 of the 34 iterations started with one.

**What the iterations changed.** Table 5 classifies the iterations by what they changed and by the outcome of
their own pre-stated rule. The classification is in `scripts/report_method/iterations.csv`.

| What was changed | Iterations | Rule held | Held in part | Failed | Other |
|---|---|---|---|---|---|
| Training data (recipes, negatives, simulation, room response) | 19 | 4 | 0 | 12 | 2 failed narrowly but carried forward; 1 without verdict |
| Training settings (window length, data size, loss weight) | 4 | 1 | 3 | 0 | |
| Model family (Edge Impulse CNN, pretrained PANNs) | 4 | 0 | 0 | 4 | |
| Frontend (MFCC, linear spectrogram, bandpass, Wiener, PCEN) | 3 | 0 | 0 | 3 | |
| Decision stage (averaging, median filter) | 2 | 0 | 0 | 2 | |
| Labels (relabelled Nightjar segments) | 1 | 0 | 0 | 1 | |
| Final-model training (not an experiment) | 1 | | | | |
| **Total** | **34** | **5** | **3** | **22** | **3** |

Three patterns stand out.

1. **Most hypotheses failed.** Of 33 experiments, 8 (24 %) met their rule fully or in part, and 22 (67 %)
   failed. A failed iteration was not wasted. It ruled out a direction under controlled conditions and was
   recorded with the same care as a success.
2. **The gains came from the data, not from the architecture.** Every attempt to replace the model family
   (4), the frontend (3) or the decision stage (2) failed, so the small convolutional networks on a 64-band
   log-mel spectrogram stayed, with the CRNN as the main model. All successes came from changes to the training data and training settings. Examples are pooling
   all recording rigs with speed perturbation (iteration 5), a 2 s window (iterations 16 and 17), a simulated
   outdoor world built from clean drone recordings (iteration 25), and, for the test in the speaker array,
   training audio played through the measured impulse response of the array room (iteration 30.5).
3. **The process corrected itself.** By iteration 12, three different training-data recipes reached the same
   separation (AUC 0.932 against 0.930) and only moved the operating point. The log concluded that the
   training-data levers had run out on the pooled recordings. That led first to pretrained models (iterations
   13 and 14, which failed and were followed by a council on what to do next). Later it led to the simulated
   world (iteration 25, after its own council), the line the final model comes from.

**Who started an iteration.** Twelve of the experiments were started by the previous result alone. The other 21
were started at the request of a team member or the supervisor, usually also citing evidence. The two kinds did
equally well: 3 of 12 evidence-led and 5 of 21 requested iterations met their rule fully or in part (25 % and
24 %). Requests became more common as the tests came closer: 8 of the first 16 experiments against 13 of the last 17.

**Exceptions.** The last two iterations, 30 and 30.5, failed their rules narrowly. For example, iteration 30.5's
faint-drone confidence through the room was 0.749 against the bar of 0.750. They were still carried forward,
because their main effect was clear: iteration 30 halved the confidence without a drone (0.193 to 0.102) at
unchanged AUC, and iteration 30.5 removed most of the room's effect on the detector: through the room,
confidence without a drone was 0.111 against iteration 30's 0.163. The team carried them forward, and this is
reported as such. It is the clearest case of a pre-stated rule being overridden.

#### 5.1.3 What was weighted, and why

What counted as "better" changed four times during the project, each time for a stated reason. The changes are
recorded in the log as 16 requirement entries.

| Period | What was weighted | Why |
|---|---|---|
| 9-14 Oct | Separation on a recording chain the model had never seen: false alarms at 95 % recall, target 5 % | Iteration 1 reached a validation AUC of 0.99 while its score *rose* with distance to the drone. It had learned the recording equipment, not the drone. |
| 14-21 Oct | Recall at 100 to 200 m | The operational scenario: an alarm at least 3 s before impact, which at about 50 m/s means about 150 m |
| 21 Oct - 9 Nov | MoSCoW requirements R1-R5: detect a drone; recall 95 %; at most 5 % false positives; precision 95 %; a warning 3 s before impact | The coming real test; range was no longer the main concern |
| From 9 Nov | Confidence with a drone as high as possible, then confidence without a drone as low as possible; war soundscape first, then wind, then cars, helicopter and insects; judged in three tests (Section 5.2) | Decided by Nicolai and Mads (9 Nov). Numeric pass marks were dropped: models are compared with each other under identical conditions instead. |

The final weighting follows the interviews. Confidence with a drone comes first because a missed or late warning
costs the soldier the chance to take cover (Verner, Kværnø). Confidence without a drone comes second because
false alarms destroy trust (Købsted). The war soundscape is the main background because it is the environment
the detector is meant for. Wind comes second, and cars, helicopter and insects third.

> **[CHECK]** Section 2 lists three numeric success criteria (including "at most one false alarm per hour"),
> while the final weighting has no numeric pass marks. Decide which applies, or say in Section 2 that the
> criteria are the operational aims of the live demo test and that the models are ranked by confidence.

#### 5.1.4 Keeping the evaluation honest

Four rules applied to every iteration:

- **Split by recording, never by clip.** Neighbouring windows from one recording share the microphone, the site
  and the background, so a random split measures recognition of the recording, not of the drone. Data was split
  by session or by recording rig. In most iterations one whole rig was held out and never trained on.
- **Tune on validation, not on test.** Model choices, thresholds and early stopping used a validation split from
  the training sources. Each detector's threshold was fixed on validation before any test.
- **A sealed test set.** The ITU ARIS recordings used in the tests were never used for training, as background
  audio, or for tuning. The rule is enforced in code. To tune without touching ITU ARIS, a development copy of
  test 1 was built from drone recordings no model was trained on (Lund and Halmstad).
- **Baselines.** New models were compared with two simple detectors: a harmonic comb filter with no training,
  and a LightGBM model on MFCC statistics. A neural network that cannot beat them is not worth its complexity.

### 5.2 Testing methodology

The detector was judged in three tests. They run from the most controlled to the most realistic, and each answers
a question the others cannot. For each test, this section gives the design, why it was built that way, what it was
meant to show, and how its data should be read.

| | Test 1: Real drones | Test 2: Time before impact | Test 3: Natural environment |
|---|---|---|---|
| Question | Is confidence high with a real drone and low without one, in war and with distractors? | How high is confidence in the seconds before impact? | How does the detector behave outside a virtual test? |
| Drone | Real ITU ARIS recordings, never trained on | A real recording "flown" at the microphone | Two of the project's own recordings, played through speakers |
| Sound path | Digital mix | Digital mix with distance and air absorption | Speakers, room and microphones |
| Controls | Drone level, war level, distractors | Speed, background levels | Distractors, speed, start time; a virtual twin |
| Main measure | Mean confidence with and without a drone | Mean confidence 3 to 7 s before impact | Drones caught before impact, time before impact, false alarms per hour |
| Depends on a threshold | No | No | Yes |

#### 5.2.1 What all three tests share

**Design.** All three tests used the same model. They read 1 s windows of 16 kHz audio every 125 ms and recorded
the detector's confidence, between 0 and 1, for every window. Every round stores when the drone is present, which
drone it is, its speed and level, and which backgrounds are on. Windows with and without a drone can therefore be
separated afterwards and grouped by any of these. All levels are real sound pressure levels (dB SPL). In the test
files, digital full scale corresponds to 110 dB SPL.

**Why.** Each sound is mixed in at its own level, so the tests control how loud the drone is compared with its
background. That decides whether the drone can be heard at all. Using one model and one measure in all three tests
makes the results comparable, and the tests differ only in the conditions.

**How to read the data.**
- **Confidence is a score, not a probability.** A confidence of 0.7 does not mean a 70 % chance of a drone. It is
  only meaningful compared with the same detector's confidence without a drone, or with another detector under
  identical conditions. The distance between the two confidences matters more than either one alone.
- **Windows are not independent samples.** With a 1 s window and a 125 ms hop, each moment of audio is in eight
  windows, and all windows of one round share one recording and one background. A percentage over thousands of
  windows therefore looks far more precise than it is. The number that limits how far a result generalises is the
  number of drone recordings, not the number of windows.
- **Use the measured SNR, not the set level.** A level set in the plan is not the signal-to-noise ratio the
  detector meets. In test 1, a war soundscape set 30 dB above the drone gave a median measured SNR of -13.9 dB,
  because the war is loud only part of the time. Results should be read against the measured SNR when possible.
- **The test data may not steer the design.** The ITU ARIS recordings and the test backgrounds only score finished
  models. If a test result is used to choose a model or a threshold, that result is no longer an unbiased test, and
  the report must say so.
- **Report the baselines.** A neural network's result means little unless the untrained comb detector and the
  LightGBM baseline are reported under the same conditions. **[CHECK]** The runs of record for tests 1 and 3 did
  not include the baselines (entries 179 and 300). Say so in the findings.

#### 5.2.2 Test 1: Real drone test

**Design.** The 35 drone recordings of the ITU ARIS dataset, cut to their first 10 s, are mixed into a war
soundscape fixed at 90 dB SPL. The drone is mixed at 100, 90, 80, 70 and 60 dB SPL, from 10 dB louder than the war
to 30 dB quieter. Distractors are added on top in order of priority: wind first, then cars, helicopter and insects.
Every background is also played without a drone, so each drone round has a matching no-drone round.

> **[CHECK]** The test 1 run of record (report entry 179, 9-10 November) differs from this specification. It used
> 10 `steady_peek` excerpts of ITU ARIS with the drone fixed at 60 dB SPL. The war soundscape was varied from 30 to
> 90 dB SPL, and wind (25 to 50 dB) and cars (20 to 50 dB) at 10 levels each plus off, giving 1331 backgrounds.
> Rounds lasted 40 s. Describe the run whose results the findings report.

**Why it was done like this.**
- *Real drones that were never heard in training.* The main risk found in development is that a model learns the
  recording equipment instead of the drone. In iteration 1, a validation AUC of 0.99 hid a score that rose with
  distance to the drone. Test 1 therefore uses real drones from a dataset recorded with other equipment, kept
  sealed throughout development.
- *A level ladder instead of one level.* Stepping the drone against a fixed war level shows *where* detection
  breaks down, not just whether it works at one setting.
- *Matched no-drone rounds.* Every background is also played alone, so confidence without a drone is measured in
  exactly the same sound. A distractor that raises confidence by itself is caught.
- *Distractors in priority order.* This follows the ranking of the backgrounds: war first, wind second, then cars,
  helicopter and insects.

**What we wanted from it.** The two confidences of the ranking, confidence with a drone and confidence without
one, as a function of drone level and of each distractor. It was the most important test of the project, because
it judges the first-priority condition on real drones.

**How to read the data.**
- Read the two confidences together, for each background. A detector "holds" in a background when its confidence
  with a drone stays well above its confidence without one in that same background. A distractor fails when its
  no-drone confidence approaches the drone confidence. In the run of record, this happened with cars: the it9 CRNN
  scored 76.7 % on cars alone against 80.2 % with a drone and cars.
- The mean confidence needs no threshold, so it ranks models fairly. It does not say how often an alarm would
  sound. That is a question for test 3.
- Look at each drone file, not only at the mean. The files differ a lot (at war 90 dB in the run of record,
  Steady_05 scored 30 % and Steady_07 above 91 % for the it9 CRNN). A mean over a few files can hide that the
  detector misses a whole type of drone.
- The test shows how the detector separates a drone from a background in a digital mix. It does not include a
  real microphone, a room, or distance. A result here is an upper bound on what to expect in the field.

#### 5.2.3 Test 2: Time before impact (modified drone)

**Design.** A real drone recording is treated as a drone heard at 1 m and flown in a straight line at the
microphone. The last sample of the file is the moment of impact. At each moment, the distance follows from the
speed and the time left. The level is lowered for that distance by spherical spreading and air absorption
(ISO 9613-1). Doppler shift can be switched on. The tester chooses the speeds, between 50 and 200 km/h. The result
is the mean confidence from 3 to 7 s before impact, with every second counted equally, shown beside the curve of
confidence over time. At 150 km/h, a drone 7 s from impact is about 290 m away.

> **[CHECK]** The run of record (report entries 187-191, 10 November) used ITU ARIS Steady_07 at 80 dB SPL at 1 m,
> 8 speeds from 100 to 150 km/h, Doppler on and pitch randomness on. The war soundscape ran from 30 to 120 dB SPL,
> wind from 25 to 50 dB or off, and cars from 1 to 20 dB or off.

**Why it was done like this.**
- *Warning time is what the interviews asked for.* A soldier needs a warning in time to take cover, so the test
  measures confidence as a function of time before impact, not only whether the drone is detected at all.
- *A simulated approach.* A recording of a passing drone cannot show warning time, because the drone's distance
  at each moment is unknown. A steady recording with the physics of distance applied gives a known distance at
  every moment.
- *3 to 7 s before impact.* The window starts at the 3 s warning target and covers the seconds before it, where a
  warning still leaves time to react.
- *Speeds up to 200 km/h*, covering the FPV speeds the interviews described.

**What we wanted from it.** How high the confidence is in the seconds that decide whether a soldier is warned in
time, and how this depends on speed and background.

**How to read the data.**
- Faster drones are further away at the same time before impact (at 7 s, about 160 m at 80 km/h and 350 m at
  180 km/h). So a lower mean confidence at a high speed is expected, and it shows the effect of distance rather
  than a fault of the model. Compare speeds on the curve, not only on the single mean.
- The mean over 3 to 7 s does not tell when an alarm would first sound. A mean of 0.4 can come from a confidence
  that crosses the threshold at 6 s or one that never does. The time of the first alarm is measured in test 3.
- The figure pools all backgrounds, including rounds where the drone is buried. In the run of record, war levels
  above about 110 dB SPL exceed full scale without being clipped, so those rounds are optimistic (entry 187). Read
  the result for each background level.
- The approach is a model of an approach. It has distance loss and air absorption, but no ground reflection, wind
  gusts or change in motor sound as the drone dives. It tests the detector's sensitivity to level and distance more
  than the dynamics of a real attack.

#### 5.2.4 Test 3: Natural environment simulation (live demo test)

**Design.** The detector ran live on a laptop while sound was played from a 39-speaker surround array in a
semi-anechoic room at GN, driven from REAPER.
- Two microphones in the array picked up the sound field, and the detector received their average (Fireface
  inputs 9 and 10).
- Each round lasted 20 s. A war soundscape (60 dB, gunshots and human movement) and wind (25 dB) were always on.
  Cars (10 dB), a helicopter (50 dB) and insects (30 dB) were switched on and off in all 8 combinations.
- Two of the project's own drone recordings were played at 80 dB at 1 m. They approached and hit the microphone at
  80, 105, 130, 155 and 180 km/h, starting 0, 4 or 8 s into the round.
- This gave 2 × 5 × 3 × 8 = 240 drone approaches and 8 rounds without a drone.
- The same plan was also run virtually, with the same war track, feeding the digital mix straight to the detector.

The scoring used three rules:
- A drone counts as *caught* when the confidence crosses the detector's threshold before impact. *Time before
  impact* is measured from the first such window to impact.
- A *false alarm* is a run of consecutive no-drone windows above the threshold, counted once however long it lasts.
  False alarms were counted in all audio without a drone, 35.6 minutes per detector. This covers the 8 no-drone
  rounds and the parts of the drone rounds before the drone and from 1 s after impact.
- Windows that straddle the drone's start or end count as neither drone nor no drone.

**Why it was done like this.**
- *A real acoustic chain.* Tests 1 and 2 are digital mixes, with no loudspeaker, room, microphone noise or
  clipping. Test 3 is the only test where the sound reaches the detector through a real chain. Because the risk of
  learning the recording chain was known from development, it is the honest check of whether the detector works
  outside the computer. For the same reason, the final model was trained partly through the measured response of
  the array room (iteration 30.5).
- *A virtual twin.* The same plan, digitally, separates what the physical path changes from what the plan itself
  does.
- *A full factorial of the distractors.* Every combination of cars, helicopter and insects is played, so each
  distractor's effect can be read on its own and in combination.
- *Five speeds and three start times.* The speeds lie within the range the interviews described, and together they
  vary how long each approach lasts and where in the round it falls.
- *Scoring as a soldier would experience it.* What matters is the first warning, after which the soldier takes
  cover (Verner), so the test records when the first alarm comes. A soldier experiences a false alarm as one event,
  not as a number of windows, and repeated false alarms destroy trust (Købsted), so false alarms are counted as
  events per hour.

**What we wanted from it.** How the product behaves in the setting closest to use: how many approaches are caught,
how early, and how many false alarms this costs per hour. It also shows how much a purely virtual test under- or
over-estimates the detector.

**How to read the data.**
- **Every result depends on the threshold.** Caught approaches, time before impact and false alarms all change with
  it. The results at each detector's own threshold, fixed on validation before the test, are the test result.
  Thresholds chosen afterwards for a given number of false alarms describe an operating curve on the test data.
  They show the trade-off, but they are not validated settings.
- **240 approaches are two drones.** The approaches are variations of two recordings, so the result describes these
  two drones in this room. Differences between conditions are best read within the design (helicopter on against
  off, with everything else the same), not as independent samples. Bootstrap intervals over rounds are too narrow,
  because the rounds share recordings.
- **Few false alarms cannot be shown with 35.6 minutes.** Zero false alarms in 35.6 minutes does not mean zero per
  hour: the 95 % upper bound is about 5 per hour. Statements about false alarms per hour are estimates from little
  audio.
- **False alarms merge.** Two alarms close together become one when the threshold is lowered, so the count is not
  smooth in the threshold. Read the false-alarm figures together with the false-positive rate per window.
- **The physical/virtual difference is the acoustic chain.** Both runs used the same war track and the same digital
  SNR in every round. Any difference between them therefore comes from the speakers, the room, the microphones and
  their averaging, not from the plan (report entry 304).
- **The microphone setup is a condition.** The detector heard the average of two microphones, which is about 4 dB
  quieter than one microphone and about 6 dB quieter at 1 to 4 kHz (entry 292). Results from this test are not
  directly comparable with single-microphone results.

> **[CHECK]** The full test 3 plan had 488 rounds with two further ITU ARIS drones (Steady_07 and Steady_10). They
> were left out after their results had been seen. Say so here or in Section 7.8.
