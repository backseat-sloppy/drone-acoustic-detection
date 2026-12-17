---
title: Home
layout: home
nav_order: 1
---
<div class="text-center" markdown="1">
<h1 class="fw-700 mt-2">Machine Learning System for Acoustic Drone Detection</h1>

<h3 class="fw-700 mt-5">Authors</h3>
<div style="display:flex; flex-wrap:wrap; justify-content:center; gap:0.2rem 1rem;">
  <span style="flex:0 0 14rem;">Mads Krusager</span>
  <span style="flex:0 0 14rem;">Marius Frederik Qvarnstrøm</span>
  <span style="flex:0 0 14rem;">Nicolai Lennart Larsson</span>
  <span style="flex:0 0 14rem;">Mathias Kofoed Hansen</span>
  <span style="flex:0 0 14rem;">Pedro Lira Coutinho</span>
</div>

<h3 class="fw-700 mt-2">Supervisor</h3>
<p>Razvan Paisa</p>

<h4 class="fw-700 mt-2">Aalborg University Copenhagen, Medialogy 7th Semester Project, Group 706</h4>
</div>

---

This page contains documentation for a project on acoustic drone detection developed as a semester project in the 7th semester of Medialogy at Aalborg University in Copenhagen, in collaboration with GN and its subsidiary FalCom. For a full overview of the project, please see the bottom of this page for the paper written as part of the project. The code is on [GitHub](https://github.com/backseat-sloppy/drone-acoustic-detection).

| Page | Contents |
|---|---|
| [Purpose of the Project](purpose-of-project.html) | Motivation, the aim and the three research questions |
| [Method](method.html) | The expert interviews, the iterative development process and how the evaluation was kept honest |
| [Processing Pipeline](pipeline.html) | How audio becomes a confidence, step by step, and the final network |
| [Model Training](model-training.html) | The data, the development process and the final training setup |
| [Model Iterations](model-iterations.html) | Every iteration of the development, what was tried and what it taught us |
| [Model Specifications](model-specifications.html) | The technical settings of every model iteration |
| [Evaluation Methods](evaluation-methods.html) | The distractors and the three tests, one per research question |
| [Results](results.html) | The results of the three tests, one page per test |
| [Running the Detector](running-the-detector.html) | How to set up the code and run the final detector on files or a live microphone |
| [Appendix](appendix.html) | Interview transcriptions, sources and the AI disclosure |

---

<h3 class="fw-700">Project Abstract</h3>

Drones have become a dominant weapon in modern warfare, and most portable detectors rely on radio signals, which wired and autonomous drones do not emit. Acoustic sensing is passive, low-cost and hears drones regardless of how they are controlled. No study was found that measures how specific battlefield distractors affect an acoustic drone detector, or how long before impact it warns of an approaching first-person-view drone. In collaboration with GN and FalCom, this paper investigates to what extent a machine learning-based system can detect an approaching drone from sound early and reliably. A convolutional recurrent neural network was trained in a simulated outdoor environment and evaluated in three tests. In the first, on field recordings, distractors reduced the area under the ROC curve from 0.74 to 0.54, only slightly better than chance, and fewer than 1 % of drone windows were detected with or without them. In the second, on simulated approaches, 56.5 % of the drones were detected at least 3 s before impact at 180 false alarms per hour. A higher threshold reduced this to 35.8 % at 21 false alarms per hour. In the third, a physical test with a 39-speaker array gave similar results to its virtual counterpart, with 79.6 % against 76.7 % detected at least 3 s before impact. The results show a trade-off between early warning and false alarms, and that virtual testing can be a useful tool during development. More representative and varied drone data is needed to improve the system.

---

<h3 class="fw-700">Project Video</h3>

<video controls preload="metadata" playsinline style="width: 100%; height: auto; aspect-ratio: 16 / 9; background: #000;">
  <source src="{{ '/assets/video/acoustic-drone-detection.mp4' | relative_url }}" type="video/mp4">
  Your browser cannot play this video. <a href="{{ '/assets/video/acoustic-drone-detection.mp4' | relative_url }}">Download it instead</a>.
</video>

---

<h3 class="fw-700">Full Paper</h3>

The project paper is seen in pdf-form below.

<embed src="P7_report.pdf" type="application/pdf" width="100%" height="1000px"/>
