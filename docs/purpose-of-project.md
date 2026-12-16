---
title: Purpose of the Project
layout: home
nav_order: 2
---

# Purpose of the Project
{: .no_toc }

<details open markdown="block">
  <summary>Contents</summary>
  {: .text-delta }
- TOC
{:toc}
</details>

## Motivation

Drones have become a dominant weapon in modern warfare. In the Russia–Ukraine
war, Ukrainian and Western sources attribute 70–80 % to upwards of 90 % of
Russian casualties to drones, and drones are increasingly used against
infrastructure and military bases. Counter-drone systems detect and localise
drones with acoustic, visual,
radio-frequency (RF) or radar sensors, often in combination, at the cost of
size, price and maintenance.

For the individual soldier at the front, such systems are rarely an option.
Portable detectors exist, but they are RF-based and fail against wired and
autonomous drones, which emit no radio link. Acoustic sensing is passive,
cheap, works in darkness and hears drones regardless of how they are
controlled.

Interviews with three Danish counter-drone experts (see the
[transcriptions](interview-transcriptions.html)) set the requirements:

- A warning of one to two seconds lets a soldier take cover, which matters
  more than shooting the drone down. The warning is measured as the time
  before impact (TBI).
- Frequent false alarms make operators ignore the system.
- Any solution must add no weight to an already heavily loaded soldier.

A communication headset, already worn and already fitted with microphones,
meets the last requirement. The project was carried out in collaboration with
GN and its subsidiary FalCom, a manufacturer of military headsets.

The sources for this section are cited in the [full paper](index.html)
and listed under [Sources](sources.html).

## Aim and research questions

Earlier work gives little evidence on how early drones can be detected and on
the effect of specific distractors. The aim of the project is therefore to
determine to what extent a machine learning model can detect an approaching
drone from sound early and reliably. More specifically, it investigates whether
a compact neural network can detect approaching first-person-view (FPV) drones
from sound early and reliably enough to serve as a warning.

Three research questions address this aim:

1. **RQ1:** How do battlefield distractors affect the model's ability to
   separate drone from no drone?
2. **RQ2:** How early before impact can an acoustic machine learning model
   detect an approaching drone, and how does earlier detection affect the
   number of false alarms?
3. **RQ3:** How much of the virtual performance carries over to loudspeakers,
   a room and real microphones?

The detector outputs a *confidence* between 0 and 1 for every short window of
audio, and a threshold turns it into a yes or no. Testing uses whole datasets
withheld from training, since a conventional split can hide shortcut learning,
where a model recognises the recording setup rather than the drone.

## The three tests

The final test was split into three parts, each designed to answer one
research question. Every test includes distractors: sounds that share
frequencies with drones, are relevant at the frontline and could disrupt
detection. They are described in detail under
[Evaluation Methods](evaluation-methods.html).

| Test | Answers | What it asks |
|---|---|---|
| **1. Real Drone Test** | RQ1 | How do distractors affect the system's confidence, comparing drone and no-drone windows? |
| **2. Modified Drone Test** | RQ2 | How can the classification threshold be tuned to maximise TBI while allowing a minimal false alarm rate? |
| **3. Physical Test** | RQ3 | How much of the system's performance in the virtual tests carries over to a physical setup with loudspeakers, a room and FalCom microphones? |

## Scope

In scope
: Detecting the presence of an approaching drone from sound, in real time.

Out of scope
: How the user is alerted, localising or tracking the drone, and identifying
  the drone model. The original goal of running the detector on a
  microcontroller in the FalCom headset was dropped after iterations 7 and 8.

## Comparing models during development

During development, each iteration was evaluated by looking at several
metrics together and comparing them with earlier versions of the system. These
metrics included recall, false alarm rate, TBI and vulnerability to
distractors. No single metric combined them, since that would require a
weighting of each aspect, and the expert interviews showed different priorities
between users. Iterations were therefore compared case by case, relying on the
group's overall judgement.

For part of the development, models were ranked by their confidence alone. The
order of importance was:

1. Confidence when a drone is present.
2. Confidence when no drone is present, with distractors.

The backgrounds were ranked the same way. The war soundscape was the main
condition, wind was secondary, and cars, helicopters and insects came after
that.
