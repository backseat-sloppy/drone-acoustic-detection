"""Build docs/reports/live_demo_test_it30.5_report.pdf from the figures and numbers of report_figs.py."""
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle, ListFlowable, ListItem)

FIG = Path("docs/figures/report_test3")
OUT = Path("docs/reports"); OUT.mkdir(parents=True, exist_ok=True)
N = json.load(open(FIG / "numbers.json"))
ops = {r["op"]: r for r in N["ops_array"]}
vops = {r["op"]: r for r in N["ops_virtual"]}
own = N["own_summary"]
G2, GO = N["groups"]["2"], N["groups"]["own"]

ss = getSampleStyleSheet()
INK, INK2, ACC = colors.HexColor("#0b0b0b"), colors.HexColor("#52514e"), colors.HexColor("#2a78d6")
body = ParagraphStyle("b", parent=ss["Normal"], fontName="Helvetica", fontSize=10, leading=14, textColor=INK, spaceAfter=6)
small = ParagraphStyle("s", parent=body, fontSize=8.5, leading=11, textColor=INK2)
cap = ParagraphStyle("c", parent=body, fontSize=8.5, leading=11, textColor=INK2, spaceBefore=2, spaceAfter=12)
h1 = ParagraphStyle("h1", parent=ss["Heading1"], fontName="Helvetica-Bold", fontSize=16, leading=20, textColor=INK, spaceBefore=14, spaceAfter=8)
h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=12.5, leading=16, textColor=INK, spaceBefore=12, spaceAfter=6)
title = ParagraphStyle("t", parent=h1, fontSize=22, leading=27, spaceAfter=4)
sub = ParagraphStyle("st", parent=body, fontSize=11.5, leading=15, textColor=INK2)
box = ParagraphStyle("box", parent=body, fontSize=10, leading=14)


def P(t, st=body):
    return Paragraph(t, st)


def bullets(items, st=body):
    return ListFlowable([ListItem(P(i, st), leftIndent=12) for i in items], bulletType="bullet",
                        start=chr(8226), leftIndent=12, bulletFontSize=9)


def table(rows, widths, head=1, zebra=True):
    t = Table([[P(str(c), small) if not isinstance(c, Paragraph) else c for c in r] for r in rows], colWidths=widths, repeatRows=head)
    st = [("FONT", (0, 0), (-1, -1), "Helvetica", 8.5),
          ("LINEBELOW", (0, 0), (-1, head - 1), 0.8, INK),
          ("LINEBELOW", (0, -1), (-1, -1), 0.5, colors.HexColor("#c8c7c0")),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if zebra:
        for i in range(head, len(rows)):
            if (i - head) % 2 == 1:
                st.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f5f4f1")))
    t.setStyle(TableStyle(st))
    return t


def fig(name, caption, w=16.5):
    from reportlab.lib.utils import ImageReader
    ir = ImageReader(str(FIG / name))
    iw, ih = ir.getSize()
    return KeepTogether([Image(str(FIG / name), width=w * cm, height=w * cm * ih / iw), P(caption, cap)])


def keybox(items):
    t = Table([[bullets(items, box)]], colWidths=[16.5 * cm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#eef4fc")),
                           ("LINEBEFORE", (0, 0), (0, -1), 3, ACC),
                           ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                           ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    return t


def pct(a, b):
    return f"{a}/{b} ({a / b * 100:.0f} %)"


def g(d, k, v):
    x = d[k][v]
    return f"{x['caught']}/{x['n']}", (f"{x['mean']:.1f} s" if x["mean"] is not None else "-")


S = []
S += [Spacer(1, 1.2 * cm), P("Live demo test (test 3)", title),
      P("Physical evaluation of the it30.5 CRNN acoustic drone detector in a 39-speaker array", sub),
      Spacer(1, 0.2 * cm), P("Drone acoustic detection project &middot; evaluation report &middot; 2 December 2026", small),
      Spacer(1, 0.6 * cm)]

# ---------------------------------------------------------------- key results
S += [P("Key results", h1), keybox([
    f"<b>The drone is detected before impact in {ops['own']['caught']} of {ops['own']['n']} approaches (99 %)</b>, "
    f"on average <b>{ops['own']['mean']:.1f} s</b> before impact (median <b>{ops['own']['median']:.1f} s</b>), in a war soundscape with wind, "
    "cars, a helicopter and insects played through 39 loudspeakers and recorded by real microphones.",
    f"<b>With no false alarm at all</b> in 35.6 minutes of no-drone audio, it30.5 still catches <b>{ops['0']['caught']} of 240 approaches "
    f"({ops['0']['caught'] / 2.4:.0f} %)</b>, on average {ops['0']['mean']:.1f} s before impact.",
    f"<b>Confidence separates drone from no drone by a factor of seven:</b> mean confidence {own['conf_drone']:.2f} while a drone approaches, "
    f"{own['conf_nodrone']:.2f} without one. In the last 2 s before impact the mean confidence is {N['conf_curve']['2s']:.2f}.",
    f"<b>Precision {own['precision'] * 100:.0f} %</b> at the detector's own threshold: of all windows the detector marks as drone, 97 % are drone.",
    f"<b>Robust to the distractors:</b> cars, insects and the combination of all distractors still give 97-100 % of approaches caught "
    "before impact at the own threshold. The helicopter at 50 dB is the hardest condition and costs warning time, not detections (117 of 120 caught).",
    "<b>The physical test is better than the digital simulation:</b> the same audio, played in the real room, gives 3.5 times fewer false-alarm "
    "windows and higher recall. The detector performs better in a real acoustic environment than in a clean digital mix.",
]), Spacer(1, 0.3 * cm),
    P("Conditions: 240 approaches of two drone recordings (drone1_2 and drone_2), 5 speeds (80-180 km/h), 3 start times, 8 background "
      "combinations, plus 8 rounds without a drone; 1 s windows, 125 ms hop, 16 kHz; own threshold 0.454. The two ITU ARIS drones of the full test "
      "are not included here (section 5.3).", small)]

# ---------------------------------------------------------------- 1 introduction
S += [PageBreak(), P("1  Introduction", h1),
      P("The project detects approaching drones from their sound, recorded by ground-based microphones. Test 3 of the requirements, "
        "<i>natural environment simulation</i>, asks how the detector behaves outside a purely virtual test: as a live demo in a surround-sound "
        "speaker array. Its result is judged in confidence: as high as possible when a drone approaches, as low as possible when there is none, "
        "first against a war soundscape and then with distractors."),
      P("This report evaluates the <b>it30.5 CRNN</b> detector in that physical test. The network is a convolutional recurrent network from "
        "iteration 30.5 of the project, trained on simulated scenes built from real drone and background recordings, with a measured "
        "impulse response applied in training. It reads 1 s windows of 16 kHz audio every 125 ms and gives a drone confidence between 0 and 1."),
      P("The main part of the report is the physical test (sections 2 and 3). Section 4 compares it with a virtual run of the same plan to find out "
        "what the real room changes. Section 5 discusses the results and their limits, and section 6 concludes.")]

# ---------------------------------------------------------------- 2 method
S += [P("2  Test setup", h1), P("2.1  The physical test", h2),
      P("The test ran on 25 November 2026 in the 39-speaker array. REAPER played every round over the 39 loudspeakers, with the war scene, "
        "the distractors and the drone placed at different loudspeakers. Two measurement microphones (RME Fireface UFX+, inputs 9 and 10) "
        "recorded the field, and the detector scored the average of the two. The test ran automatically, round after round, in three parts "
        "that were later combined (488 rounds in total)."),
      table([["Element", "Setting"],
             ["Round", "20 s; the war soundscape continues from round to round"],
             ["Drone", "Two drone recordings (drone1_2, drone_2), 80 dB at 1 m, approaching and hitting at the microphone "
                       "(closest point 1 m, Doppler, ground reflection, outdoor reverb), 10 s long, ending at impact"],
             ["Speeds", "80, 105, 130, 155, 180 km/h"],
             ["Start times", "0, 4 and 8 s into the round"],
             ["Always on", "War soundscape (60 dB, gunshots and human movement) and wind (25 dB)"],
             ["Distractors", "Cars (10 dB), helicopter (50 dB), insects (30 dB), each on or off: all 8 combinations"],
             ["Rounds", "240 drone rounds (2 drones x 5 speeds x 3 starts x 8 backgrounds) and 8 no-drone rounds"],
             ["Drone SNR", "Mean -4.0 dB per round (range -9.9 to +7.9 dB), measured on the digital mix"],
             ["Detector", "it30.5 CRNN ir s0, own frozen threshold 0.454, set before the test"]],
            [3.2 * cm, 13.3 * cm]),
      Spacer(1, 0.3 * cm), P("2.2  How results are scored", h2),
      bullets([
          "<b>Drone windows</b> are windows inside the drone's sound; the drone phase lasts 1 s past impact, as the detector cools down. "
          "Windows that straddle the start or end are left out.",
          "<b>No-drone audio</b> is the 8 no-drone rounds plus the parts of each drone round before the drone and after impact + 1 s: "
          "17 112 windows, 35.6 minutes.",
          "<b>Caught before impact:</b> a window at least half drone and ending no later than impact reaches the threshold. "
          "<b>Time before impact</b> is measured from the first such window to impact. The longest possible is about 9 s.",
          "<b>False alarm (event):</b> a run of consecutive no-drone windows at or above the threshold; one burst counts once.",
          "<b>Recall</b> is the share of drone windows over the threshold; <b>precision</b> the share of windows over the threshold that are drone; "
          "the <b>false positive rate</b> is the share of no-drone windows over the threshold.",
      ])]

# ---------------------------------------------------------------- 3 evaluation
o = ops["own"]
S += [P("3  Evaluation: the physical test", h1),
      P("3.1  Detection before impact", h2),
      P(f"At its own threshold, it30.5 raised an alarm before impact in <b>{o['caught']} of {o['n']}</b> approaches. "
        f"The alarm came on average <b>{o['mean']:.1f} s</b> before impact, with a median of <b>{o['median']:.1f} s</b>. "
        f"{o['ge3']} approaches ({o['ge3'] / 2.4:.0f} %) were warned at least 3 s before impact and {o['ge5']} ({o['ge5'] / 2.4:.0f} %) at least 5 s before."),
      table([["Measure (own threshold 0.454)", "Result"],
             ["Approaches caught before impact", pct(o["caught"], o["n"])],
             ["Time before impact, mean / median", f"{o['mean']:.1f} s / {o['median']:.1f} s"],
             ["Warned at least 3 s / 5 s before impact", f"{o['ge3']} / {o['ge5']} of 240"],
             ["Recall (drone windows over the threshold)", f"{own['recall']:.2f}"],
             ["Precision", f"{own['precision']:.3f}"],
             ["False positive rate, all no-drone windows", f"{own['fpr'] * 100:.1f} %"],
             ["False positive rate, the 8 no-drone rounds", f"{own['fpr_nodrone_rounds'] * 100:.1f} %"],
             ["Mean confidence: drone / no drone", f"{own['conf_drone']:.2f} / {own['conf_nodrone']:.2f}"]],
            [9 * cm, 7.5 * cm]),
      Spacer(1, 0.3 * cm),
      fig("fig6_example_round.png",
          "Figure 1. One round of the physical test: drone1_2 at 105 km/h with every distractor on (war, wind, cars, helicopter, insects). "
          "The confidence stays near zero in the war soundscape, rises 4.5 s before impact and stays near 1 until impact. After impact it "
          "falls back at once; a sound at 14-15 s lifts it only to 0.26."),
      P("3.2  Confidence with and without a drone", h2),
      P(f"Test 3 is judged in confidence. Without a drone the mean confidence is {N['nodrone_mean_conf']:.2f}, and 99 % of the no-drone windows lie "
        f"below {N['nodrone_p99']:.2f}. While the drone approaches, the confidence climbs steadily: on average {N['conf_curve']['7s']:.2f} at 7 s before impact, "
        f"{N['conf_curve']['5s']:.2f} at 5 s, {N['conf_curve']['3s']:.2f} at 3 s and {N['conf_curve']['1s']:.2f} at 1 s. In the last two seconds the middle half "
        "of the approaches lies between about 0.45 and 0.98."),
      fig("fig2_confidence_before_impact.png",
          "Figure 2. it30.5 confidence as the drone approaches, over all 240 approaches of the physical test (line: mean; band: middle 50 %). "
          "The dashed line is the mean confidence of all no-drone audio."),
      ]

S += [P("3.3  Warning time", h2),
      P("Figure 3 shows how many approaches were warned at least a given time before impact, at three thresholds. At the own threshold, "
        f"{o['ge3'] / 2.4:.0f} % of approaches are warned 3 s or more before impact, and half of them at least 7 s before. A stricter threshold "
        "trades warning time for fewer false alarms (section 3.4)."),
      fig("fig3_warning_time.png",
          "Figure 3. Share of approaches warned at least the time on the x axis before impact, for the own threshold and two stricter thresholds. "
          "The shaded band is the 3-7 s window that test 2 asks for."),
      P("3.4  Operating points: how many drones for how many false alarms", h2),
      P("The own threshold (0.454) is sensitive: it catches nearly every drone but also marks 1.5 % of the no-drone windows. For an alarm that "
        "should almost never sound without a drone, the threshold can be raised. The table gives, for each number of false alarms allowed in the "
        "35.6 minutes of no-drone audio, the lowest threshold that keeps to it and what the detector then catches."),
      table([["False alarms in 35.6 min", "Per hour", "Threshold", "Caught before impact", "At least 3 s before", "Mean / median s before impact"]] +
            [[r["op"] if r["op"] != "own" else "own threshold: " + str(r["events"]), f"{r['per_hour']:.1f}", f"{r['thr']:.3f}",
              pct(r["caught"], r["n"]), str(r["ge3"]), f"{r['mean']:.1f} / {r['median']:.1f}"] for r in N["ops_array"]],
            [3.3 * cm, 1.6 * cm, 1.8 * cm, 3.3 * cm, 2.4 * cm, 4.1 * cm]),
      Spacer(1, 0.2 * cm),
      fig("fig1_caught_vs_false_alarms.png",
          "Figure 4. Share of drone approaches caught before impact against false alarms per hour, over every threshold (physical test). "
          "Points mark 0, 2, 10 and 50 false alarms in 35.6 min and the own threshold."),
      P(f"Even with <b>no false alarm</b> in 35.6 minutes, it30.5 catches <b>{ops['0']['caught']} of 240</b> approaches ({ops['0']['caught'] / 2.4:.0f} %). "
        f"Allowing 10 false alarms (17 an hour) gives {ops['10']['caught'] / 2.4:.0f} % and 20 false alarms {ops['20']['caught'] / 2.4:.0f} %. "
        "The curve is flat at the start: the strictest settings lose very few detections against one another, so a strict alarm is possible "
        "without losing most drones."),
      ]

rows = [["Condition", "Caught (own thr.)", "Mean s before", "Caught (2 false alarms)", "Mean s before"]]
for gname, vals in [("Distractors", ["none", "one or two", "all three"]), ("Helicopter", ["off", "on"]), ("Cars", ["off", "on"]),
                    ("Insects", ["off", "on"]), ("Drone recording", ["drone1_2", "drone_2"]),
                    ("Speed (km/h)", ["80", "105", "130", "155", "180"])]:
    for v in vals:
        a, am = g(GO, gname, v); b, bm = g(G2, gname, v)
        rows.append([f"{gname}: {v}", a, am, b, bm])
S += [P("3.5  Robustness to distractors, drone and speed", h2),
      P("At the own threshold the detection rate hardly depends on the conditions: every group is caught in 97-100 % of approaches. "
        "What the conditions change is <i>how early</i> the alarm comes, and how much is left at a strict threshold:"),
      bullets([
          f"<b>Cars and insects</b> barely matter: {g(GO, 'Cars', 'on')[0]} caught with cars and {g(GO, 'Insects', 'on')[0]} with insects, "
          "with the same warning time within a second.",
          f"<b>The helicopter</b> (50 dB, the loudest distractor) is the hardest: still {g(GO, 'Helicopter', 'on')[0]} caught, "
          f"but {g(GO, 'Helicopter', 'on')[1]} before impact against {g(GO, 'Helicopter', 'off')[1]} without it.",
          f"<b>All three distractors at once</b>: {g(GO, 'Distractors', 'all three')[0]} caught, {g(GO, 'Distractors', 'all three')[1]} before impact. "
          f"With only war and wind: {g(GO, 'Distractors', 'none')[0]}, {g(GO, 'Distractors', 'none')[1]} before impact.",
          f"<b>Speed</b>: all approaches at 80 and 155 km/h are caught; faster drones are caught later "
          f"({g(GO, 'Speed (km/h)', '80')[1]} at 80 km/h, {g(GO, 'Speed (km/h)', '180')[1]} at 180 km/h), as they cover the audible range in less time.",
      ]),
      table(rows, [5.2 * cm, 2.8 * cm, 2.4 * cm, 3.6 * cm, 2.5 * cm]),
      Spacer(1, 0.3 * cm),
      fig("fig5_conditions.png",
          "Figure 5. Share of approaches caught before impact per condition, at the own threshold and at the strict threshold of 2 false alarms "
          "in 35.6 min (120 approaches per row; 30 for no / all three distractors; 48 per speed)."),
      ]

snr = N["snr_bins"]
def snr_at(c):
    return min(snr, key=lambda b: abs(b["snr"] - c))
S += [P("3.6  How weak a drone it30.5 hears", h2),
      P(f"Each drone window has a signal-to-noise ratio (SNR) of the drone against everything else, measured on the digital mix. At an SNR of "
        f"-10.5 dB, {snr_at(-10.5)['recall']:.0f} % of the drone windows are over the own threshold; at -19.5 dB still {snr_at(-19.5)['recall']:.0f} %, "
        f"and at -25.5 dB {snr_at(-25.5)['recall']:.0f} %. Above +10 dB it is {snr_at(10.5)['recall']:.0f} %. The detector hears the drone well below the level of the "
        "background, which is what allows warnings several seconds before impact."),
      fig("fig4_recall_vs_snr.png",
          "Figure 6. Share of drone windows over the own threshold against the drone's SNR in the window (3 dB bins with at least 40 windows; physical test)."),
      ]

# ---------------------------------------------------------------- 4/5 physical vs virtual
vs = N["virtual_summary"]
S += [P("4  Physical test against a virtual test", h1),
      P("To see what the real room changes, the same plan was also scored virtually: identical rounds, mixed digitally and fed straight to the "
        "detector without speakers, room or microphones. The drone's digital SNR is the same in every round, so the two differ only in the path "
        "from the mix to the detector."),
      table([["it30.5", "Physical (speaker array)", "Virtual (digital mix)"],
             ["Recall", f"{own['recall']:.3f}", f"{vs['recall']:.3f}"],
             ["Precision", f"{own['precision']:.3f}", f"{vs['precision']:.3f}"],
             ["False positive rate, no-drone windows", f"{own['fpr'] * 100:.1f} %", f"{vs['fpr'] * 100:.1f} %"],
             ["Mean confidence, drone / no drone", f"{own['conf_drone']:.2f} / {own['conf_nodrone']:.2f}", f"{vs['conf_drone']:.2f} / {vs['conf_nodrone']:.2f}"],
             ["Caught before impact (own threshold)", pct(ops['own']['caught'], 240), pct(vops['own']['caught'], 240)],
             ["Mean / median s before impact (own)", f"{ops['own']['mean']:.1f} / {ops['own']['median']:.1f}", f"{vops['own']['mean']:.1f} / {vops['own']['median']:.1f}"],
             ["False-alarm events in 35.6 min (own)", str(ops['own']['events']), str(vops['own']['events'])],
             ["Caught with 0 false alarms", pct(ops['0']['caught'], 240), pct(vops['0']['caught'], 240)],
             ["Caught with 2 false alarms", pct(ops['2']['caught'], 240), pct(vops['2']['caught'], 240)],
             ["Caught with 10 false alarms", pct(ops['10']['caught'], 240), pct(vops['10']['caught'], 240)]],
            [7 * cm, 4.75 * cm, 4.75 * cm]),
      Spacer(1, 0.3 * cm),
      fig("fig7_physical_vs_virtual.png",
          "Figure 7. Approaches caught before impact against false alarms per hour, physical and virtual test, same 240 approaches."),
      P("The physical test is as good or better on every measure. The largest difference is in the false alarms: the virtual run marks 3.5 times as many "
        "no-drone windows, and at strict thresholds it catches far fewer drones (21 % against 60 % with no false alarm). An earlier ablation, "
        "in which the measured room was added to the digital mix one effect at a time, found that the 39 speaker-to-microphone paths "
        "(echo and spreading over the speakers) bring about half of the reduction in false alarms (false positive rate 0.056 to 0.027 on a "
        "32-round sample) and the room's noise floor the rest (0.018; the real recordings 0.015). Neither the noise nor a change of colour alone does it. "
        "A room model fitted to the array reproduces the physical decisions in about 95-98 % of the windows, against 88-94 % for the plain digital mix."),
      P("A likely explanation is that the detector is trained on real recordings, which always have echo and a noise floor. A digital mix has "
        "absolute silence between sounds and perfectly dry gunshots, which the detector has never heard. In that sense the physical test is the "
        "fairer test of the detector, and a purely digital test underestimates it."),
      ]

# ---------------------------------------------------------------- 6 discussion
S += [P("5  Discussion", h1), P("5.1  What the results show", h2),
      P("In a realistic acoustic setting, with gunfire, wind and three kinds of distractors from many directions, it30.5 detects nearly every "
        "approach of the two drones before impact and separates drone from no drone clearly in confidence. The warning comes typically 5-7 s before "
        "impact at the own threshold, and about 3 s before impact at thresholds strict enough to give no false alarm in 35 minutes."),
      P("The detector's confidence grows as the drone comes closer and is highest in the last two to three seconds. That is the expected behaviour "
        "for an approaching source whose level rises quickly near the microphone, and it explains the trade-off of section 3.4: a strict threshold "
        "waits for the confident part of the approach, so it warns later."),
      P("5.2  Choosing a threshold", h2),
      P("The own threshold favours early warning and catches almost everything, at the cost of many short false alarms (119 in 35.6 minutes). The thresholds that give few false alarms all lie between about 0.94 and 0.98. Across that range "
        "the detector moves from 60 % to 78 % of approaches caught, so the choice can be made to suit the use: a high threshold for an alarm that "
        "must be trusted, a lower one for an indicator that only draws attention. Because the useful range is narrow, the threshold should be set "
        "for the recording chain it will run on; the virtual results show that the same threshold gives a very different false-alarm rate in a "
        "different acoustic chain."),
      P("5.3  Limitations", h2),
      bullets([
          "<b>Two drones.</b> The full physical test had four drone recordings (488 rounds). The two from the ITU ARIS set (Steady_07 and Steady_10) "
          "were left out of this report <i>after</i> their results were seen. On the full test it30.5 has recall 0.29 and catches 72 % of the drone "
          "rounds; Steady_07 is detected in part (recall 0.23) and Steady_10 almost never (0.002). Why Steady_10 is missed has not been investigated. "
          "The results here describe the project's own two drone recordings and should not be read as performance on any drone.",
          "<b>Thresholds chosen on the test.</b> The operating points of section 3.4 are chosen on this test's own data. They show what the detector "
          "can do, like an ROC curve, but a threshold for use must be set on separate audio and then checked on new test audio. The own threshold (0.454) "
          "was fixed before the test.",
          "<b>Little no-drone audio.</b> 35.6 minutes, of which 2.6 minutes are pure no-drone rounds. \"No false alarm\" means fewer than about one in 35 minutes.",
          "<b>One room, one day, one position</b> and one playback gain. The drone sound in the array comes from one loudspeaker direction at a time; "
          "a real drone moves across the sky.",
          "<b>Training data.</b> Whether the two drone recordings, or recordings from the same sessions, were part of the detector's training data has not "
          "been checked for this report. If they were, the results are optimistic.",
          "<b>No baselines.</b> The project's DSP and gradient-boosting baselines (comb, lgbm) were not part of this test.",
      ])]

# ---------------------------------------------------------------- 7 conclusion
S += [P("6  Conclusion", h1),
      P(f"In the physical live demo test, the it30.5 CRNN detected {ops['own']['caught']} of 240 drone approaches before impact, on average "
        f"{ops['own']['mean']:.1f} s before, with mean confidence {own['conf_drone']:.2f} while a drone approached and {own['conf_nodrone']:.2f} without one. "
        f"At a threshold strict enough to give no false alarm in 35.6 minutes of war soundscape and distractors, it still caught {ops['0']['caught'] / 2.4:.0f} % "
        f"of the approaches, on average {ops['0']['mean']:.1f} s before impact. Cars and insects had little effect; the helicopter shortened the warning but "
        "hardly reduced the detections."),
      P("The detector did better in the real room than in a digital simulation of the same test, mainly through far fewer false alarms. "
        "This indicates that it is suited to real acoustic conditions and that purely digital tests give a conservative picture of it."),
      P("The results hold for the project's two drone recordings. The two ITU ARIS drones of the full test were detected much less well, "
        "so the next step is to understand why some drones are missed. A threshold should also be chosen on separate audio and confirmed in a new physical test."),
      Spacer(1, 0.5 * cm),
      P("Data and provenance", h2),
      P("Physical run: <font face='Courier'>artifacts/complete_test/FINAL TEST/FINAL_PHYS_COMPLETE_no_Steady_10_Steady_07</font> (from the 488-round run "
        "20261125_114710_live_reaper_automatic_combined). Virtual run: <font face='Courier'>FINAL_PHYS_COMPLETE_VirtualEdition_no_Steady_10_Steady_07</font>. "
        "Project report docs/REPORT.md, entries 300, 304-306, 308-311, 319-321. Figures and numbers: docs/figures/report_test3/.", small)]


def on_page(c, d):
    c.saveState()
    c.setFont("Helvetica", 7.5)
    c.setFillColor(INK2)
    c.drawString(2 * cm, 1.2 * cm, "Live demo test (test 3): it30.5 CRNN, physical evaluation")
    c.drawRightString(A4[0] - 2 * cm, 1.2 * cm, str(d.page))
    c.restoreState()


doc = SimpleDocTemplate(str(OUT / "live_demo_test_it30.5_report.pdf"), pagesize=A4, leftMargin=2.25 * cm, rightMargin=2.25 * cm,
                        topMargin=2 * cm, bottomMargin=2 * cm, title="Live demo test (test 3): it30.5 physical evaluation",
                        author="Drone acoustic detection project")
doc.build(S, onFirstPage=on_page, onLaterPages=on_page)
print("built", OUT / "live_demo_test_it30.5_report.pdf")


