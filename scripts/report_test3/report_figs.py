"""Numbers and figures for the it30.5 physical-test report (live demo test, test 3).
Data: FINAL TEST folders without the two ITU ARIS drones (report entries 310, 319, 320)."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, "scripts")
import Complete_Test_Gui as G  # noqa: E402

DET = "it30.5 CRNN ir s0"
HOP = 0.125
BASE = Path("artifacts/complete_test/FINAL TEST")
ARR = BASE / "FINAL_PHYS_COMPLETE_no_Steady_10_Steady_07"
VIR = BASE / "FINAL_PHYS_COMPLETE_VirtualEdition_no_Steady_10_Steady_07"
OUT = Path("docs/figures/report_test3")
OUT.mkdir(parents=True, exist_ok=True)

INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e0", "#ffffff"
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"


def style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#c8c7c0")
    ax.tick_params(colors=INK2, labelsize=8)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=170, facecolor=SURF)
    plt.close(fig)


def load(path):
    t = G.load_test(path)
    t.by_round = {r["round"]: r for r in t.rounds}
    z = np.load(path / "scores.npz")
    return t, {k: z[k] for k in z.files}


def segs_of(test, scores):
    out = []
    for rnd in test.results:
        s = scores[f"{rnd}|{DET}"]
        idx = np.flatnonzero(G.nodrone_mask(test, rnd, DET, len(s)) & np.isfinite(s))
        if idx.size:
            out += [s[p] for p in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)]
    return out


def events(segs, t):
    return sum(int(a[0]) + int(np.sum(a[1:] & ~a[:-1])) for a in (s >= t for s in segs))


def sweep(test, scores):
    segs = segs_of(test, scores)
    allv = np.concatenate(segs)
    hours = allv.size * HOP / 3600
    curves = G.round_curves(test, DET, scores)
    top = np.unique(allv[allv >= np.quantile(allv, 0.97)])
    ts = np.unique(np.concatenate([(top[:-1] + top[1:]) / 2, [allv.max() + 1e-6], np.linspace(0.2, top[0], 300)]))
    fa = np.array([events(segs, t) for t in ts])
    return dict(segs=segs, allv=allv, hours=hours, curves=curves, ts=ts, fa=fa)


def thr_for(sw, n):
    """Lowest threshold with at most n false-alarm events."""
    ok = sw["ts"][sw["fa"] <= n]
    return float(ok.min())


def leads(sw, t):
    out = {}
    for rnd, (hops, y, idx) in sw["curves"].items():
        hit = y >= t
        out[rnd] = float(hops[hit].max() * HOP) if hit.any() else None
    return out


def caught_share(sw, t):
    L = leads(sw, t)
    return np.mean([v is not None for v in L.values()]) * 100


A, As = load(ARR)
V, Vs = load(VIR)
sa, sv = sweep(A, As), sweep(V, Vs)
own = float(A.thr[DET])
num = dict(own_threshold=own, minutes=sa["hours"] * 60)

# ---- operating points on the array
ops = {}
for name, n in [("0", 0), ("1", 1), ("2", 2), ("3", 3), ("5", 5), ("10", 10), ("20", 20), ("50", 50)]:
    ops[name] = thr_for(sa, n)
ops["own"] = own
rows = []
for name, t in ops.items():
    L = np.array([np.nan if v is None else v for v in leads(sa, t).values()])
    ev = events(sa["segs"], t)
    rows.append(dict(op=name, thr=t, events=ev, per_hour=ev / sa["hours"], caught=int(np.sum(~np.isnan(L))), n=L.size,
                     ge3=int(np.sum(L >= 3)), ge5=int(np.sum(L >= 5)), mean=float(np.nanmean(L)), median=float(np.nanmedian(L)),
                     p90=float(np.nanpercentile(L, 90))))
num["ops_array"] = rows

# ---- per-condition at 2 false alarms and at own threshold
def group_key(r):
    bg = r["background"]
    lab = G.E.drone_label(r["drone"])
    return {"Drone recording": "drone1_2" if lab.startswith("drone1_2") else "drone_2",
            "Speed (km/h)": lab.split("@ ")[1].replace(" km/h", ""),
            "Helicopter": "on" if "helicopter" in bg else "off",
            "Cars": "on" if "cars" in bg else "off",
            "Insects": "on" if "insects" in bg else "off",
            "Distractors": "none" if not any(k in bg for k in ("cars", "helicopter", "insects"))
            else ("all three" if all(k in bg for k in ("cars", "helicopter", "insects")) else "one or two")}


groups = {}
for opname in ("2", "own"):
    L = leads(sa, ops[opname])
    for rnd, v in L.items():
        for g, val in group_key(A.by_round[rnd]).items():
            groups.setdefault(opname, {}).setdefault(g, {}).setdefault(val, []).append(v)
num["groups"] = {op: {g: {k: dict(n=len(v), caught=sum(x is not None for x in v),
                                    mean=float(np.mean([x for x in v if x is not None])) if any(x is not None for x in v) else None)
                          for k, v in d.items()} for g, d in gd.items()} for op, gd in groups.items()}

# ---- summary.csv numbers at own threshold
import csv
summ = {(r["detector"], r["setting"], r["value"]): r for r in csv.DictReader(open(ARR / "summary.csv"))}
s_all = summ[(DET, "all drone rounds", "")]
s_nd = summ[(DET, "no-drone rounds", "")]
num["own_summary"] = dict(recall=float(s_all["recall"]), precision=float(s_all["precision"]), fpr=float(s_all["false_positive_rate"]),
                          conf_drone=float(s_all["mean_conf_drone"]), conf_nodrone=float(s_all["mean_conf_no_drone"]),
                          fpr_nodrone_rounds=float(s_nd["false_positive_rate"]), conf_nodrone_rounds=float(s_nd["mean_conf_no_drone"]))

# ---- Figure 1: caught vs false alarms per hour (array)
fig, ax = plt.subplots(figsize=(7.2, 3.9))
fa_h = sa["fa"] / sa["hours"]
cs = np.array([caught_share(sa, t) for t in sa["ts"]])
o = np.argsort(fa_h, kind="stable")
x, y = np.maximum(fa_h[o], 1.0), np.maximum.accumulate(cs[o])
ax.plot(x, y, color=C1, lw=2.2, drawstyle="steps-post")
for r in rows:
    if r["op"] in ("0", "2", "10", "50", "own"):
        xx = max(r["per_hour"], 1.0)
        yy = r["caught"] / r["n"] * 100
        ax.plot([xx], [yy], "o", ms=8, color=C1, mec=SURF, mew=2, zorder=3)
        lab = (f"{r['caught'] / r['n'] * 100:.0f} % caught, {r['mean']:.1f} s before impact" +
               ("\n(no false alarm in 35.6 min)" if r["op"] == "0" else "\n(own threshold)" if r["op"] == "own" else ""))
        off = {"0": (6, -26), "2": (4, 10), "10": (8, -16), "50": (-12, 8), "own": (-6, -24)}[r["op"]]
        ax.annotate(lab, (xx, yy), xytext=off, textcoords="offset points",
                    fontsize=7.5, color=INK, ha="left" if r["op"] not in ("own", "50") else "right")
ax.set_xscale("log")
tk = [1, 2, 5, 10, 20, 50, 100, 200]
ax.set_xticks(tk, ["0"] + [str(t) for t in tk[1:]])
ax.minorticks_off()
ax.set_xlim(0.9, 260)
ax.set_ylim(0, 103)
ax.set_xlabel("False alarms per hour of no-drone audio (log scale)", fontsize=9, color=INK2)
ax.set_ylabel("Drone approaches caught before impact (%)", fontsize=9, color=INK2)
style(ax)
save(fig, "fig1_caught_vs_false_alarms.png")

# ---- Figure 2: mean confidence against time before impact, with the operating thresholds
hops_all, conf_all = [], []
cmap = {}
for rnd, (hops, yv, idx) in sa["curves"].items():
    for h, c in zip(hops, yv):
        cmap.setdefault(int(h), []).append(c)
ks = np.array(sorted(cmap))
ks = ks[ks * HOP <= 8.0]
mean = np.array([np.mean(cmap[k]) for k in ks])
p25 = np.array([np.percentile(cmap[k], 25) for k in ks])
p75 = np.array([np.percentile(cmap[k], 75) for k in ks])
xs = -ks * HOP
fig, ax = plt.subplots(figsize=(7.2, 3.6))
ax.fill_between(xs, p25, p75, color=C1, alpha=0.18, lw=0)
ax.plot(xs, mean, color=C1, lw=2.2, label="Drone approaching: mean confidence (band: middle 50 % of approaches)")
nd = np.mean(sa["allv"])
ax.axhline(nd, color=INK2, lw=1.5, ls="--", label=f"No drone: mean confidence {nd:.2f}")
ax.set_xlabel("Seconds before impact", fontsize=9, color=INK2)
ax.set_ylabel("it30.5 confidence", fontsize=9, color=INK2)
ax.set_ylim(0, 1.0)
ax.set_xlim(-8, 0)
ax.legend(frameon=False, fontsize=7.5, loc="upper left")
style(ax)
save(fig, "fig2_confidence_before_impact.png")
num["conf_curve"] = {f"{s:.0f}s": float(np.interp(-s, xs[::-1], mean[::-1])) for s in (1, 2, 3, 5, 7)}
num["nodrone_mean_conf"] = float(nd)
num["nodrone_p99"] = float(np.percentile(sa["allv"], 99))
num["nodrone_p999"] = float(np.percentile(sa["allv"], 99.9))

# ---- Figure 3: share of approaches warned at least X s before impact, three operating points
fig, ax = plt.subplots(figsize=(7.2, 3.6))
xs3 = np.linspace(0, 9, 181)
for (op, col, lab) in [("own", C1, "Own threshold (0.45)"), ("10", C3, "10 false alarms in 35.6 min (0.94)"),
                       ("0", C2, "No false alarm (0.98)")]:
    L = np.array([np.nan if v is None else v for v in leads(sa, ops[op]).values()])
    share = [(np.nan_to_num(L, nan=-1) >= s).mean() * 100 for s in xs3]
    ax.plot(xs3, share, color=col, lw=2.2, label=lab)
ax.axvspan(3, 7, color="#f0efec", zorder=0)
ax.text(5, 4, "3-7 s band (test 2)", ha="center", fontsize=7.5, color=INK2)
ax.set_xlabel("Warning at least this many seconds before impact", fontsize=9, color=INK2)
ax.set_ylabel("Approaches (%)", fontsize=9, color=INK2)
ax.set_ylim(0, 102)
ax.set_xlim(0, 9)
ax.legend(frameon=False, fontsize=7.5, loc="upper right")
style(ax)
save(fig, "fig3_warning_time.png")

# ---- Figure 4: recall against the drone's SNR per window (array, own threshold)
zs = np.load(ARR / "window_snr.npz")
snr_l, hit_l = [], []
for rnd, (hops, yv, idx) in sa["curves"].items():
    w = zs.get(f"{rnd}|1") if f"{rnd}|1" in zs.files else None
    if w is None:
        continue
    snr_l.append(w[idx]); hit_l.append(yv)
snr = np.concatenate(snr_l); conf = np.concatenate(hit_l)
ok = np.isfinite(snr)
snr, conf = snr[ok], conf[ok]
bins = np.arange(-30, 16, 3)
centers, rec, mc, cnt = [], [], [], []
for lo in bins[:-1]:
    m = (snr >= lo) & (snr < lo + 3)
    if m.sum() >= 40:
        centers.append(lo + 1.5); rec.append((conf[m] >= own).mean() * 100); mc.append(conf[m].mean()); cnt.append(int(m.sum()))
fig, ax = plt.subplots(figsize=(7.2, 3.4))
ax.bar(centers, rec, width=2.6, color=C1, edgecolor=SURF, linewidth=1)
ax.set_xlabel("Drone SNR in the window (dB, digital mix)", fontsize=9, color=INK2)
ax.set_ylabel("Drone windows over the own threshold (%)", fontsize=9, color=INK2)
ax.set_ylim(0, 100)
style(ax)
save(fig, "fig4_recall_vs_snr.png")
num["snr_bins"] = [dict(snr=c, recall=r, conf=m, n=n) for c, r, m, n in zip(centers, rec, mc, cnt)]

# ---- Figure 5: by condition, caught at 2 false alarms vs own threshold
gorder = ["Distractors", "Helicopter", "Cars", "Insects", "Drone recording", "Speed (km/h)"]
vorder = {"Distractors": ["none", "one or two", "all three"], "Helicopter": ["off", "on"], "Cars": ["off", "on"],
          "Insects": ["off", "on"], "Drone recording": ["drone1_2", "drone_2"], "Speed (km/h)": ["80", "105", "130", "155", "180"]}
labels, v2, vown, m2 = [], [], [], []
for g in gorder:
    for v in vorder[g]:
        d2 = num["groups"]["2"][g][v]; do = num["groups"]["own"][g][v]
        labels.append(f"{g}: {v}"); v2.append(d2["caught"] / d2["n"] * 100); vown.append(do["caught"] / do["n"] * 100); m2.append(d2["mean"])
fig, ax = plt.subplots(figsize=(7.2, 5.2))
yy = np.arange(len(labels))[::-1]
ax.barh(yy + 0.2, vown, height=0.38, color=C1, edgecolor=SURF, label="Own threshold")
ax.barh(yy - 0.2, v2, height=0.38, color=C2, edgecolor=SURF, label="2 false alarms in 35.6 min")
ax.set_yticks(yy, labels, fontsize=7.5)
ax.set_xlim(0, 100)
ax.set_xlabel("Approaches caught before impact (%)", fontsize=9, color=INK2)
ax.legend(frameon=False, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2)
style(ax)
ax.grid(axis="y", visible=False)
save(fig, "fig5_conditions.png")

# ---- Figure 6: one example round: confidence over the round
cand = [rnd for rnd in sa["curves"] if group_key(A.by_round[rnd]) ["Speed (km/h)"] == "105"
        and group_key(A.by_round[rnd])["Drone recording"] == "drone1_2" and group_key(A.by_round[rnd])["Distractors"] == "all three"]
rnd = cand[0]
r = A.by_round[rnd]
s = As[f"{rnd}|{DET}"]
t_end = np.arange(len(s)) * HOP + 1.0
s0, s1, imp = A.drones.span[r["drone"]]
fig, ax = plt.subplots(figsize=(7.2, 3.2))
ax.axvspan(r["start_s"] + s0, r["start_s"] + imp, color="#e5effb", zorder=0)
ax.plot(t_end, s, color=C1, lw=2)
ax.axhline(own, color=INK2, lw=1, ls="--")
ax.axhline(ops["2"], color=C2, lw=1, ls="--")
ax.axvline(r["start_s"] + imp, color=INK, lw=1)
ax.text(r["start_s"] + imp + 0.15, 0.62, "impact", fontsize=7.5, color=INK)
ax.text(r["start_s"] + s0 + 0.15, 0.62, "drone sound starts", fontsize=7.5, color=INK2)
ax.text(10.6, own + 0.02, "own threshold", fontsize=7, color=INK2)
ax.text(10.6, ops["2"] - 0.07, "strict threshold (2 false alarms)", fontsize=7, color=C2)
ax.set_xlim(0, 20); ax.set_ylim(0, 1.02)
ax.set_xlabel("Time in round (s)", fontsize=9, color=INK2)
ax.set_ylabel("it30.5 confidence", fontsize=9, color=INK2)
style(ax)
save(fig, "fig6_example_round.png")
num["example_round"] = dict(round=rnd, drone=G.E.drone_label(r["drone"]), background=r["background"])

# ---- Figure 7: array vs virtual
fig, ax = plt.subplots(figsize=(7.2, 3.6))
for sw, col, lab in [(sa, C1, "Physical test (speaker array)"), (sv, C2, "Virtual test (digital mix)")]:
    fa_h = sw["fa"] / sw["hours"]
    cs = np.array([caught_share(sw, t) for t in sw["ts"]])
    o = np.argsort(fa_h, kind="stable")
    ax.plot(np.maximum(fa_h[o], 1.0), np.maximum.accumulate(cs[o]), color=col, lw=2.2, drawstyle="steps-post", label=lab)
ax.set_xscale("log")
ax.set_xticks(tk + [500], ["0"] + [str(t) for t in tk[1:]] + ["500"])
ax.minorticks_off()
ax.set_xlim(0.9, 600); ax.set_ylim(0, 103)
ax.set_xlabel("False alarms per hour of no-drone audio (log scale)", fontsize=9, color=INK2)
ax.set_ylabel("Approaches caught before impact (%)", fontsize=9, color=INK2)
ax.legend(frameon=False, fontsize=7.5, loc="lower right")
style(ax)
save(fig, "fig7_physical_vs_virtual.png")
vrows = []
for name, n in [("0", 0), ("2", 2), ("10", 10)]:
    t = thr_for(sv, n)
    L = np.array([np.nan if v is None else v for v in leads(sv, t).values()])
    vrows.append(dict(op=name, thr=t, caught=int(np.sum(~np.isnan(L))), mean=float(np.nanmean(L)), median=float(np.nanmedian(L))))
L = np.array([np.nan if v is None else v for v in leads(sv, own).values()])
vrows.append(dict(op="own", thr=own, events=events(sv["segs"], own), caught=int(np.sum(~np.isnan(L))), mean=float(np.nanmean(L)), median=float(np.nanmedian(L))))
num["ops_virtual"] = vrows
vs = {(r["detector"], r["setting"], r["value"]): r for r in csv.DictReader(open(VIR / "summary.csv"))}[(DET, "all drone rounds", "")]
num["virtual_summary"] = dict(recall=float(vs["recall"]), precision=float(vs["precision"]), fpr=float(vs["false_positive_rate"]),
                              conf_drone=float(vs["mean_conf_drone"]), conf_nodrone=float(vs["mean_conf_no_drone"]))
json.dump(num, open(OUT / "numbers.json", "w"), indent=1, default=float)
print(json.dumps(num, indent=1, default=float)[:6000])



