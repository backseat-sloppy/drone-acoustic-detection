---
title: Evaluation Methods
layout: home
nav_order: 6
---

# Evaluation Methods
{: .no_toc }

<details open markdown="block">
  <summary>Contents</summary>
  {: .text-delta }
- TOC
{:toc}
</details>

## What is measured

The detector reads the audio in short windows that overlap. For every window it
outputs a **confidence** between 0 and 1 that a drone is present. A window is
1 second of audio, and a new window starts every 125 ms (the *hop*).

A **threshold** turns the confidence into a yes or no. It was fixed at a 5 %
false-positive window rate on simulated validation data before testing, and
never on test data.
Two versions of the final detector were tested: one trained as described under
[Processing Pipeline](pipeline.html), and one with half its training windows
passed through the impulse response of the room used in test 3.

A test round is a stretch of audio where it is known exactly when a drone is
present, so the windows with and without a drone can be told apart afterwards.

The final test was split into three parts, each designed to answer one of the
[research questions](purpose-of-project.html#aim-and-research-questions):

| Test | Research question |
|---|---|
| [Test 1: Real Drone Test](#test-1-real-drone-test) | RQ1: How do battlefield distractors affect the model's ability to separate drone from no drone? |
| [Test 2: Modified Drone Test](#test-2-modified-drone-test) | RQ2: How early before impact can the model detect an approaching drone, and how does earlier detection affect the number of false alarms? |
| [Test 3: Physical Test](#test-3-physical-test) | RQ3: How much of the virtual performance carries over to loudspeakers, a room and real microphones? |

The time from the first alarm to impact is the **time before impact** (TBI).
A **false alarm** is a run of consecutive false-positive windows, counted once
however long it lasts.

## Sound levels

All levels in the tests are real sound pressure levels in **dB SPL**, the
level a microphone would measure. In every test file, digital full scale
corresponds to 110 dB SPL, so a drone at 80 dB SPL is 30 dB below full scale.

Each sound is mixed in at its own level. This lets the tests control how loud
the drone is compared with its background, which decides whether it can be
heard at all.

## Distractors

Every part of the test included **distractors**: sounds that share frequencies
with drones, are relevant at the frontline and could disrupt detection. Based
on iterative testing and expert interviews, four were chosen: cars, wind,
helicopters and insects.

All four were tuned in PureData to give several parameter settings. Cars,
helicopters and insects start from a recorded sound, while wind is generated
entirely in PureData. A war soundscape played in every test round.

## Test 1: Real Drone Test

*Question:* how do distractors affect the system's confidence, comparing
drone and no-drone windows? (RQ1)

The goal was to measure how much the distractors matter, using real drone
recordings with no modification.

- **Drones:** 35 clips of 10 s from Fraunhofer IDMT field recordings of a DJI
  Phantom 4 in static, linear and random flight, within about 80 m of the
  microphones (Yang & Bitzer, 2025). The clips contain natural background
  noise and were chosen as those with the clearest drone sound. They were never
  used in training and were played at 60 dB.
- **Distractors:** each either off or at one of ten levels from 5 to 50 dB
  (3 to 30 dB for insects).
- **Run:** virtually, in 5,651,426 rounds.

An earlier run of the same test used the 35 ITU ARIS drone recordings. Its
results are kept on the [Test 1 page](results-test-1.html) for comparison.

## Test 2: Modified Drone Test

*Question:* how can the classification threshold be tuned to maximise TBI
while allowing a minimal false alarm rate? (RQ2)

The test simulated the AAU drones flying straight at the listener and measured
the time before impact (TBI).

- **Drones:** two drones recorded in an anechoic chamber, acquired from a
  professor at Aalborg University (the *AAU drones*). In each round they were
  modified to match the direction and speed of the approach.
- **Drone levels:** 70, 75 and 80 dB at 1 m.
- **Speeds:** 21 speeds from 80 to 180 km/h.
- **Pitch:** ten pitch factors from 0.8 to 1.25.
- **Distractors:** each either off or at one of two levels.
- **Run:** virtually, in 1,122,741 rounds.

## Test 3: Physical Test

*Question:* how much of the system's performance in the virtual tests carries
over to a physical setup with loudspeakers, a room and FalCom microphones?
(RQ3)

The test moved the setup into a real acoustic chain. It is the only test in
which the sound passes through real loudspeakers, a room and microphones
before it reaches the detector.

| Part | What is used |
|---|---|
| **Room** | A sound-padded room at GN |
| **Playback** | A 39-speaker array, playing drones, distractors and the war soundscape |
| **Microphones** | FalCom microphones |
| **Drones** | The AAU drones at 80 dB at 1 m, at five speeds from 80 to 180 km/h |
| **Distractors** | Wind at 25 dB in every round. Cars (10 dB), the helicopter (50 dB) and insects (30 dB) each either on or off, giving 8 backgrounds |
| **Size** | 248 rounds |

### Spatialization

The point sources are placed with Vector Base Amplitude Panning (VBAP;
Pulkki, 1997). VBAP places a virtual source between the loudspeakers by
setting their amplitudes.

- **Layout.** The 39 speakers lie on a dome around the microphones, which
  stand at its centre: 1 speaker at 90° elevation, 6 at 60°, 10 at 30°,
  12 at 0° and 10 at −30°. Azimuth is counted anticlockwise from the front
  (90° = left), and the conventions were checked by ear at the array.
- **Triangles.** The convex hull of the 39 speaker directions splits the dome
  into 74 triangles of three speakers each.
- **Gains.** For a source direction, the three gains of a triangle solve
  "gains × speaker directions = source direction". The triangle whose
  smallest gain is largest contains the source and is used. Its gains are
  clipped at zero and scaled to unit power, so the loudness stays the same
  wherever the source is.
- **Updates.** A moving source gets new gains every 10 ms, interpolated
  linearly in between. A REAPER plugin (`drone_array_vbap.jsfx`) does the
  same in real time with the same triangles.

How each sound in a round is placed:

| Sound | Placement |
|---|---|
| **Drone** | One VBAP source. Its direction stays fixed for the round, since the approach is a straight dive: a random azimuth and 5–40° up |
| **War soundscape** | Each track (talk, footsteps, shots and so on) is its own VBAP source at ear height. The scene faces one random direction per round, and the tracks sit within ±12° of it |
| **Wind** | Every speaker, each playing from its own point in the loop. The copies are uncorrelated, so the sound is diffuse and the level at the centre equals the layer's level |
| **Cars, helicopter, insects** | Fixed speakers: cars on speaker 21 (left, at ear height), the helicopter on 11 (30° up), insects on 33 and 35 (30° down, near the ground) |

The virtual tests' ground reflection and outdoor reverb are left out here,
since the room adds its own. The code is in `scripts/reaper_array.py`
(`vbap`) and `scripts/reaper_live.py` (`spatial`), and REPORT entries 248
and 286–287 record how it was built and checked.

The same rounds were also mixed digitally, so the physical and virtual results
can be compared round for round.

Only results at the threshold fixed on validation data are unbiased, since
thresholds chosen afterwards are fitted to the test data. The test's
35.6 minutes of audio without a drone cannot demonstrate a rate as low as one
false alarm per hour.

## Comparing the tests

Tests 1 and 2 are fully virtual. Test 3, although played through real
loudspeakers, a room and microphones, still simulates the approach from
stationary recordings in one room on one day.

- Because the Fraunhofer recordings carry their own background noise and the AAU
  recordings do not, Test 1 and Tests 2-3 should not be compared directly.
- Test 3 used other drone and distractor levels than Test 2, so its numbers
  should be compared between its physical and virtual versions, not with
  Test 2.
- One short war recording was repeated throughout, and training and test
  backgrounds were of the same kinds, so robustness to unseen sounds is not
  tested.
- The test speeds lie below the 200 to 300 km/h reported for FPV drones.

## Keeping test data apart

A test result is only meaningful if the model has never seen the test audio, or
anything close to it. The project follows a few fixed rules:

Split by recording, never by clip
: Short clips cut from the same recording sound alike. If some of them are used
  for training and others for testing, the test is too easy. Data is therefore
  always divided by whole recording session or source.

Tune on validation, not on test
: Model choices, thresholds and when to stop training are decided on a
  validation set taken from the training sources. The test sources are only
  used to report a finished model.

ITU ARIS is for testing only
: The ITU ARIS recordings used in the earlier run of test 1 are never used for training, for
  background audio in training, or for tuning. This rule is also enforced in
  the code. The recordings were listened to during development, and results on
  them state that.

A development copy of test 1
: To tune without touching ITU ARIS during development, a copy of an earlier
  version of test 1 was built from other drone recordings (the Lund and Halmstad datasets), with the same war
  soundscape and distractors. None of the models are trained on these
  recordings. Figures from the copy are development figures, not results.

## Reporting a result

Every reported number states the conditions it was measured under: which test
and sources, the background and levels, the window and hop, and how many
drone and no-drone windows it covers.
