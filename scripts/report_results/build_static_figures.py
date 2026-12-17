"""Draw the results figures the site's explorer cannot filter, from a complete test's per-window scores:

    uv run python scripts/report_results/build_static_figures.py RUN_DIR OUT_DIR [--cache FILE] [--reuse]
        [--rounds GLOB ...] [--scores GLOB ...]

RUN_DIR is a run folder of scripts/Complete_Test_Gui.py (rounds.csv, scores.npz, config.json). The
explorer works from rounds.csv, which holds one row per round at each model's frozen threshold. The figures
here need every window's score instead (scores.npz, one array of 153 hops per round and detector), so they
are drawn once, over all rounds. A run that was never merged is read from its shards with --rounds and
--scores (glob patterns, config.json from RUN_DIR); a round found in two shards is counted once.

    roc.svg                    window ROC of every detector over all rounds, linear and log false-positive axis
    roc_auc.csv                AUC and hit rates per detector and per distractor group: the GUI's "ROC over"
                               groups, and "only <X>" (that distractor on, every other off)
    confidence_over_time.svg   mean confidence before impact, all speeds pooled, and its 3-7 s mean per speed
    confidence_by_speed.svg    the same per detector, for five speeds
    threshold_tradeoff.svg     as the threshold moves: drone rounds detected at least 3 s before impact, and
                               the mean time before impact, against the share of no-drone windows that alarm
                               (the CSV also gives separate false alarms per hour, as fa_events counts them)
    *.csv                      the numbers behind each figure

A real drone test (Test 1: recordings played as they are) has no impact, so it gets no over-time figures, and
its trade-off shows the drone rounds detected and the mean delay from the drone's start to its first alarm
(the engine's delay_s) instead.

The definitions are the GUI's Conclusions page (scripts/Complete_Test_Gui.py):
    window labels       window_classes: the drone's sound plus a 1 s buffer is drone, windows straddling a
                        start or an end are left out, the rest is no-drone (in no-drone rounds, every window)
    ROC                 roc_scores / roc_curve, every labelled window; here on a grid of 20,000 thresholds
    over time           confidence_over_time: time in the drone file with the impact at 10 s
    time before impact  round_leads: the earliest window at least half drone and no later than impact at or
                        above the threshold; the mean over the rounds that detect. Measured exactly from
                        the window's end to impact, as the engine's lead_s in rounds.csv (round_leads rounds
                        it to the hop), so the figures agree with the explorer
    false alarms        fa_events: a run of consecutive no-drone windows at or above the threshold is one
                        alarm; hours of no-drone audio = no-drone windows x hop

One pass streams rounds.csv (for each round's settings) and scores.npz (member by member, so the run never
sits in memory) and keeps only histograms and sums. --cache keeps them, --reuse redraws from the cache.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

csv.field_size_limit(10**9)

HOP, WIN, BUFFER, REACTION, DRONE_S = 0.125, 1.0, 1.0, 3.0, 10.0
NB = 20000                                                   # threshold grid: t / NB, t = 0..NB
NQ = 200                                                     # score bins for the over-time quartiles
K0, NK = -16, 105                                            # over-time hops: x = -2 s .. 11 s in the drone file
BATCH = 40000
COLORS = {"it30.5": "#338ced", "it30": "#e76624", "it19": "#00a888", "it9": "#d28e05"}   # as the explorer
SPEED_RAMP = ["#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac"]                      # ordinal, blue
INK, INK2, GRID, AXIS, SURFACE = "#e6e1e8", "#a8a5ae", "#37363c", "#5c5962", "#27262b"
LAYER_NAMES = {"wind (Pd)": "Wind", "cars": "Cars", "helicopter": "Helicopter", "insects": "Insects"}


def short(det: str) -> str:
    return det.split(" ")[0]


def speed_of(label: str) -> float:
    return float(label.rsplit(" @ ", 1)[1].split(" km/h")[0])


# ------------------------------------------------------------------ pass 1: the rounds' settings

def read_rounds(paths: list[Path], cfg: dict, layers: list[str], speeds: list[float], log, subset=False) -> dict:
    """Per round number: drone or not, start, the drone span (s0, s1, impact; no impact for a real drone) in the
    file, speed index (0 without speeds) and which distractor layers are on. One detector's rows are enough
    (every detector has the same rounds); a round in two shards is read once."""
    R, det0 = cfg["count"]["total"], cfg["plan"]["detectors"][0]
    tag = f",{det0},"
    spans = cfg["drone_spans"]
    sp_index = {s: i for i, s in enumerate(speeds)}
    m = dict(drone=np.zeros(R + 1, bool), start=np.zeros(R + 1), s0=np.zeros(R + 1), s1=np.zeros(R + 1),
             imp=np.full(R + 1, np.nan), speed=np.full(R + 1, -1, np.int16), on=np.zeros((R + 1, len(layers)), bool),
             seen=np.zeros(R + 1, bool))
    n = 0
    for path in paths:
        with open(path, newline="", encoding="utf-8") as fh:
            head = next(csv.reader([fh.readline()]))
            c = {h: i for i, h in enumerate(head)}
            for line in fh:
                if tag not in line:
                    continue
                row = next(csv.reader([line]))
                r = int(row[0])
                if row[c["detector"]] != det0 or m["seen"][r]:
                    continue
                m["seen"][r] = True
                m["start"][r] = float(row[c["start_s"]] or 0.0)   # a no-drone round has no start
                for j, name in enumerate(layers):
                    m["on"][r, j] = row[c[f"{name}_db"]] not in ("", "off", "None")
                if row[c["drone"]] != "none":
                    s0, s1, imp = spans[row[c["drone"]]]
                    m["drone"][r], m["s0"][r], m["s1"][r] = True, s0, s1
                    m["imp"][r] = np.nan if imp is None else imp
                    m["speed"][r] = sp_index[speed_of(row[c["drone"]])] if speeds else 0
                n += 1
                if n % 500000 == 0:
                    log(f"rounds.csv: {n:,} rounds")
    if not subset and not m["seen"][1:].all():
        raise SystemExit("rounds.csv lacks some rounds of the plan")
    return m


def group_masks(on: np.ndarray, groups: list[str], layers: list[str]) -> np.ndarray:
    """Which rounds each ROC group holds: all rounds, no distractor, every distractor on, "<X> on" (the GUI's:
    X on, the others as set) and "only <X>" (X on, every other distractor off)."""
    cols = []
    for g in groups:
        if g == "all rounds":
            cols.append(np.ones(len(on), bool))
        elif g == "no distractors":
            cols.append(~on.any(1))
        elif g == "all distractors on":
            cols.append(on.all(1))
        else:
            j = next(j for j, n in enumerate(layers) if g in (f"{LAYER_NAMES.get(n, n)} on", f"only {LAYER_NAMES.get(n, n)}"))
            cols.append(on[:, j] if g.endswith(" on") else on[:, j] & (on.sum(1) == 1))
    return np.stack(cols, 1)


# ------------------------------------------------------------------ pass 2: the scores

class Acc:
    """Every histogram and sum the figures need, per detector."""

    def __init__(self, dets, groups, n_speeds, thr, impact=True):
        D, G, S = len(dets), len(groups), n_speeds
        self.dets, self.groups, self.thr, self.impact = dets, groups, thr, impact
        self.pos = np.zeros((D, G, NB), np.int64)            # drone windows per score bin, per ROC group
        self.neg = np.zeros((D, G, NB), np.int64)            # no-drone windows
        self.at_thr = np.zeros((D, G, 2), np.int64)          # drone / no-drone windows at or above the frozen threshold
        self.fa_hi = np.zeros((D, NB), np.int64)             # fa_events, as hi / min(hi, previous) histograms
        self.fa_mn = np.zeros((D, NB), np.int64)
        self.fa_exact = np.zeros(D, np.int64)                # alarms at the frozen threshold
        self.t_sum = np.zeros((D, S, NK))                    # confidence over time
        self.t_n = np.zeros((D, S, NK), np.int64)
        self.t_hist = np.zeros((D, S, NK, NQ), np.int64)
        self.d_det = np.zeros((D, S, NB + 2))                # threshold sweep, as difference arrays over t
        self.d_lead = np.zeros((D, S, NB + 2))
        self.d_l3 = np.zeros((D, S, NB + 2))
        self.rounds = np.zeros((D, S), np.int64)             # drone rounds per speed
        self.exact = np.zeros((D, S, 3))                     # detected, lead sum, lead >= 3 s at the frozen threshold

    def add(self, di: int, rnd: np.ndarray, S: np.ndarray, m: dict, gmask: np.ndarray):
        B, H = S.shape
        t_end = WIN + np.arange(H) * HOP
        a = t_end - WIN
        drone = m["drone"][rnd]
        st = m["start"][rnd] + m["s0"][rnd]
        en = (m["start"][rnd] + m["s1"][rnd]) + BUFFER
        imp = m["start"][rnd] + m["imp"][rnd]
        inside = drone[:, None] & (a[None] >= st[:, None]) & (t_end[None] <= en[:, None])
        touch = drone[:, None] & (t_end[None] > st[:, None]) & (a[None] < en[:, None])
        lab = np.zeros((B, H), np.int8)
        lab[touch & ~inside] = -1
        lab[inside] = 1
        fin = np.isfinite(S)
        b = np.minimum((np.nan_to_num(S, nan=0.0) * NB).astype(np.int64), NB - 1)
        thr = self.thr[di]
        pos, neg = (lab == 1) & fin, (lab == 0) & fin
        for g in range(len(self.groups)):                    # ROC
            rows = gmask[:, g]
            if not rows.any():
                continue
            p, n = pos & rows[:, None], neg & rows[:, None]
            self.pos[di, g] += np.bincount(b[p], minlength=NB)
            self.neg[di, g] += np.bincount(b[n], minlength=NB)
            self.at_thr[di, g, 0] += int((S[p] >= thr).sum())
            self.at_thr[di, g, 1] += int((S[n] >= thr).sum())
        # false alarms (fa_events / fa_threshold_events): alarms(t) = #(hi >= t) - #(min(hi, lo) >= t)
        prev_ok = np.c_[np.zeros((B, 1), bool), neg[:, :-1]]
        lo = np.where(prev_ok, np.c_[np.full((B, 1), -np.inf), S[:, :-1]], -np.inf)
        mn = np.minimum(S, lo)[neg]
        self.fa_hi[di] += np.bincount(b[neg], minlength=NB)
        mn = mn[np.isfinite(mn)]
        self.fa_mn[di] += np.bincount(np.minimum((mn * NB).astype(np.int64), NB - 1), minlength=NB)
        al = neg & (S >= thr)
        self.fa_exact[di] += int((al & ~np.c_[np.zeros((B, 1), bool), al[:, :-1]]).sum())
        # the drone rounds: over time and the threshold sweep
        dr = np.flatnonzero(drone)
        if not dr.size:
            return
        Sd, sp, impd, std = S[dr], m["speed"][rnd[dr]].astype(np.int64), imp[dr], st[dr]
        end_d = (m["start"][rnd] + m["s1"][rnd])[dr]         # the drone's end (its impact, for a modified drone)
        if self.impact:                                      # over time, in the drone file with the impact at 10 s
            x = DRONE_S - (impd[:, None] - t_end[None])
            k = np.rint(x / HOP).astype(np.int64) - K0
            ok = (k >= 0) & (k < NK) & np.isfinite(Sd)
            cell = (sp[:, None] * NK + k)[ok]
            self.t_sum[di] += np.bincount(cell, Sd[ok], minlength=self.t_sum.shape[1] * NK).reshape(-1, NK)
            self.t_n[di] += np.bincount(cell, minlength=self.t_n.shape[1] * NK).reshape(-1, NK)
            q = np.minimum((Sd[ok] * NQ).astype(np.int64), NQ - 1)
            self.t_hist[di] += np.bincount(cell * NQ + q, minlength=self.t_hist.shape[1] * NK * NQ).reshape(-1, NK, NQ)
        np.add.at(self.rounds[di], sp, 1)
        # threshold sweep: the first window at least half drone and no later than the drone's end at or above t
        # (the engine's first alarm; round_leads for a modified drone), for every t at once
        elig = (t_end[None] - WIN / 2 >= std[:, None]) & (t_end[None] <= end_d[:, None] + 1e-9) & np.isfinite(Sd)
        if self.impact:                                      # time before impact, exact as the engine's lead_s
            lead_h = impd[:, None] - t_end[None]             # (the GUI's round_leads rounds it to the hop)
        else:                                                # delay from the drone's start, as the engine's delay_s
            lead_h = np.broadcast_to(t_end[None] - std[:, None], Sd.shape)
        Y = np.where(elig, Sd, -np.inf)
        pm = np.maximum.accumulate(Y, axis=1)
        prev = np.c_[np.full((len(dr), 1), -np.inf), pm[:, :-1]]
        inc = pm > prev                                      # a new running maximum: the first alarm for t in (prev, pm]
        lo_t = np.where(np.isfinite(prev), np.floor(prev * NB) + 1, 0)[inc].astype(np.int64)
        hi_t = np.minimum(np.floor(pm[inc] * NB), NB).astype(np.int64)
        keep = lo_t <= hi_t
        lo_t, hi_t = lo_t[keep], hi_t[keep]
        spk = np.broadcast_to(sp[:, None], pm.shape)[inc][keep]
        ld = lead_h[inc][keep]
        size = self.d_det.shape[1] * (NB + 2)
        for arr, w in ((self.d_det, np.ones_like(ld)), (self.d_lead, ld), (self.d_l3, (ld >= REACTION - 1e-9) * 1.0)):
            arr[di] += (np.bincount(spk * (NB + 2) + lo_t, w, minlength=size)
                        - np.bincount(spk * (NB + 2) + hi_t + 1, w, minlength=size)).reshape(-1, NB + 2)
        hit = elig & (Sd >= thr)                             # exact, at the frozen threshold
        anyh = hit.any(axis=1)
        first = np.argmax(hit, axis=1)
        lf = lead_h[np.arange(len(dr)), first]
        np.add.at(self.exact[di, :, 0], sp[anyh], 1)
        np.add.at(self.exact[di, :, 1], sp[anyh], lf[anyh])
        np.add.at(self.exact[di, :, 2], sp[anyh], (lf[anyh] >= REACTION - 1e-9) * 1.0)

    def save(self, path: Path):
        np.savez_compressed(path, **{k: v for k, v in vars(self).items() if isinstance(v, np.ndarray)},
                            meta=json.dumps(dict(dets=self.dets, groups=self.groups, thr=list(self.thr),
                                                 impact=self.impact)))

    @classmethod
    def load(cls, path: Path) -> "Acc":
        d = np.load(path)
        meta = json.loads(str(d["meta"]))
        a = cls.__new__(cls)
        a.dets, a.groups, a.thr = meta["dets"], meta["groups"], np.array(meta["thr"])
        a.impact = meta.get("impact", True)
        for k in d.files:
            if k != "meta":
                setattr(a, k, d[k])
        return a


def members(path: Path, log):
    """Every member of a zip file as (name, bytes), read from the local headers in file order, without the central
    directory: the ITU ARIS scores.npz holds 11.3 million members, whose directory (about 1 GB) the Drive mount will
    not hand over in one read, and the last part file of a stopped shard has no directory at all. numpy writes
    each member's sizes into its local header (in a zip64 extra field), and merge_shards copies them there too.
    A member cut short at the end of a file is reported and left out; the caller checks that no round is missing."""
    import struct
    import zlib
    with open(path, "rb", buffering=1 << 20) as fh:
        while True:
            head = fh.read(30)
            if len(head) < 30 or head[:4] != b"PK\x03\x04":
                if head[:4] not in (b"PK\x01\x02", b"PK\x05\x06", b"PK\x06\x06"):   # not the directory: cut short
                    log(f"{path}: ends without a central directory (a file cut short); its whole members are read")
                return
            flags, method = struct.unpack("<HH", head[6:10])
            csize, usize = struct.unpack("<II", head[18:26])
            nlen, xlen = struct.unpack("<HH", head[26:30])
            name = fh.read(nlen).decode("utf-8")
            extra = fh.read(xlen)
            if csize == 0xFFFFFFFF or usize == 0xFFFFFFFF:     # zip64: the sizes are in the extra field
                i = 0
                while i + 4 <= len(extra):
                    tag, size = struct.unpack("<HH", extra[i:i + 4])
                    if tag == 1:
                        usize, csize = struct.unpack("<QQ", extra[i + 4:i + 20])
                        break
                    i += 4 + size
            if flags & 0x08 and csize == 0:
                raise SystemExit(f"{path}: {name} keeps its sizes after its data; this reader needs them in the header")
            data = fh.read(csize)
            if len(data) < csize:
                log(f"{path}: {name} is cut short and left out")
                return
            yield name, (zlib.decompress(data, -15) if method == 8 else data)


def stream_scores(files: list[Path], m: dict, acc: Acc, layers: list[str], log, limit: int | None = None):
    """Every member of every score file into acc, in batches. A round and detector found in two files (the
    shards of a run that was not merged) is read once. A read the Drive mount fails (after the laptop slept,
    say) is tried again after a minute, up to five times; the members already counted are skipped."""
    dets = acc.dets
    di_of = {d: i for i, d in enumerate(dets)}
    gm = group_masks(m["on"], acc.groups, layers)
    bufs = {d: ([], []) for d in dets}
    done = np.zeros((len(m["on"]), len(dets)), bool)
    st = dict(n=0, dups=0, head=None)

    def flush(d):
        rs, arrs = bufs[d]
        if rs:
            rnd = np.array(rs)
            acc.add(di_of[d], rnd, np.stack(arrs), m, gm[rnd])
            rs.clear()
            arrs.clear()

    def read_file(path):
        for name, raw in members(path, log):
            if limit and st["n"] >= limit:
                return
            rnd, det = name.removesuffix(".npy").split("|", 1)
            rnd, di = int(rnd), di_of[det]
            if done[rnd, di]:
                st["dups"] += 1
                continue
            if st["head"] is None:                           # every member has the same header (checked below)
                st["head"] = raw[:int.from_bytes(raw[8:10], "little") + 10]
            head = st["head"]
            if raw[:len(head)] == head:
                arr = np.frombuffer(raw, "<f8", offset=len(head))
            else:
                import io
                arr = np.load(io.BytesIO(raw)).astype(float)
            done[rnd, di] = True
            rs, arrs = bufs[det]
            rs.append(rnd)
            arrs.append(arr)
            if len(rs) >= BATCH:
                flush(det)
            st["n"] += 1
            if st["n"] % 1000000 == 0:
                log(f"scores: {st['n']:,} arrays")

    log(f"{len(files):,} score file(s)")
    for path in files:
        if limit and st["n"] >= limit:
            break
        for attempt in range(6):
            try:
                read_file(path)
                break
            except OSError as e:
                if attempt == 5:
                    raise
                log(f"{path}: {e}; reading it again in 60 s")
                time.sleep(60)
    for d in dets:
        flush(d)
    log(f"scores: {st['n']:,} arrays read, {st['dups']:,} duplicates skipped "
        "(a file read again counts its members already done)")
    if not limit and not done[m["seen"]].all():
        raise SystemExit("the score files lack some rounds of rounds.csv")


# ------------------------------------------------------------------ figures

def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "text.color": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.75, "axes.axisbelow": True, "font.size": 10, "axes.titlesize": 11,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
        "legend.fontsize": 9, "lines.linewidth": 1.6, "svg.fonttype": "path", "svg.hashsalt": "dad",
    })
    return plt


def thin(x: np.ndarray, y: np.ndarray, logx: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Fewer points for the SVG: keep a point when it moves visibly from the last one kept."""
    keep, lx, ly = [0], x[0], y[0]
    for i in range(1, len(x)):
        dx = (abs(np.log10(max(x[i], 1e-9)) - np.log10(max(lx, 1e-9))) / 6) if logx else abs(x[i] - lx)
        if dx > 0.002 or abs(y[i] - ly) > 0.002 or i == len(x) - 1:
            keep.append(i)
            lx, ly = x[i], y[i]
    return x[keep], y[keep]


def roc(acc: Acc, di: int, g: int) -> dict:
    P, N = acc.pos[di, g], acc.neg[di, g]
    tp, fp = np.cumsum(P[::-1]), np.cumsum(N[::-1])          # at thresholds t/NB from the top down
    tpr, fpr = np.r_[0.0, tp / P.sum()], np.r_[0.0, fp / N.sum()]
    auc = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))
    return dict(tpr=tpr, fpr=fpr, auc=auc, npos=int(P.sum()), nneg=int(N.sum()))


def tpr_at(c: dict, f: float):
    return None if c["nneg"] * f < 1 else float(c["tpr"][c["fpr"] <= f + 1e-12].max())


def sweep(acc: Acc, di: int, speeds=None) -> dict:
    """Per threshold t/NB: drone rounds detected, detected >= 3 s before impact, mean lead; false alarms/hour."""
    sel = slice(None) if speeds is None else speeds
    det = np.cumsum(acc.d_det[di, sel], axis=-1)[..., :NB + 1]
    lead = np.cumsum(acc.d_lead[di, sel], axis=-1)[..., :NB + 1]
    l3 = np.cumsum(acc.d_l3[di, sel], axis=-1)[..., :NB + 1]
    n = acc.rounds[di, sel]
    if speeds is None:
        det, lead, l3, n = det.sum(0), lead.sum(0), l3.sum(0), n.sum()
    hi = np.r_[np.cumsum(acc.fa_hi[di][::-1])[::-1], 0]       # windows >= t/NB, t = 0..NB
    mn = np.r_[np.cumsum(acc.fa_mn[di][::-1])[::-1], 0]
    hours = acc.fa_hi[di].sum() * HOP / 3600
    with np.errstate(invalid="ignore", divide="ignore"):
        return dict(t=np.arange(NB + 1) / NB, detected=det / n, l3=l3 / n, lead=np.where(det > 0, lead / det, np.nan),
                    fa_h=(hi - mn) / hours, fpr=hi / acc.fa_hi[di].sum(), hours=hours, rounds=n)


def draw(acc: Acc, out: Path, speeds: list[float], log):
    plt = style()
    dets = acc.dets
    order = sorted(range(len(dets)), key=lambda i: -i)        # newest model first, as the explorer
    col = lambda d: COLORS.get(short(d), INK2)                # noqa: E731
    g_all = acc.groups.index("all rounds")

    # ---- ROC
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.8))
    rows = []
    for di in order:
        d = dets[di]
        c = roc(acc, di, g_all)
        x, y = thin(c["fpr"], c["tpr"])
        axs[0].plot(x, y, color=col(d), label=f"{short(d)}  AUC {round(c['auc'], 4):.3f}")   # as the table rounds it
        xl, yl = thin(np.maximum(c["fpr"], 1e-7), c["tpr"], logx=True)
        axs[1].plot(xl, yl, color=col(d), label=short(d))
        tp, fp = acc.at_thr[di, g_all] / [c["npos"], c["nneg"]]
        for ax in axs:
            ax.plot([fp], [tp], "o", ms=6, color=col(d), mec=SURFACE, mew=1.5, zorder=5)
        for g, name in enumerate(acc.groups):
            cg = roc(acc, di, g)
            if not cg["npos"] or not cg["nneg"]:
                continue
            tpg, fpg = acc.at_thr[di, g] / [cg["npos"], cg["nneg"]]
            rows.append(dict(detector=d, group=name, auc=round(cg["auc"], 4), drone_windows=cg["npos"],
                             no_drone_windows=cg["nneg"], threshold=round(float(acc.thr[di]), 4),
                             tpr_at_threshold=round(float(tpg), 4), fpr_at_threshold=round(float(fpg), 5),
                             **{f"tpr_at_fpr_{f}": (None if tpr_at(cg, f) is None else round(tpr_at(cg, f), 4))
                                for f in (0.001, 0.01, 0.05, 0.1)}))
    axs[0].plot([0, 1], [0, 1], color=AXIS, lw=0.8, ls=(0, (4, 3)))
    axs[0].set(xlim=(0, 1), ylim=(0, 1), xlabel="False-positive rate (no-drone windows)",
               ylabel="True-positive rate (drone windows)", title="ROC, all rounds")
    axs[1].set(xscale="log", xlim=(1e-5, 1), ylim=(0, 1), xlabel="False-positive rate, log axis",
               title="The same, low false-positive rates")
    axs[0].legend(loc="lower right")
    fig.text(0.01, 0.01, "Dots: each detector at its frozen threshold. 1 s windows, 0.125 s hop; windows straddling "
             "the drone's start or end are left out.", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "roc.svg")
    plt.close(fig)
    with open(out / "roc_auc.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    if acc.impact:                                           # no impact, no time before it
        # ---- confidence over time, pooled, and its 3-7 s mean per speed
        x = (np.arange(NK) + K0) * HOP
        fig, axs = plt.subplots(1, 2, figsize=(9, 3.8), gridspec_kw=dict(width_ratios=(1.25, 1)))
        over = []
        band = (x >= DRONE_S - 7 - 1e-9) & (x <= DRONE_S - 3 + 1e-9)
        top37 = 0.0
        for di in order:
            d = dets[di]
            s, n = acc.t_sum[di].sum(0), acc.t_n[di].sum(0)
            mean = np.where(n > 0, s / np.maximum(n, 1), np.nan)
            axs[0].plot(x, 100 * mean, color=col(d), label=short(d))
            per = np.where(acc.t_n[di] > 0, acc.t_sum[di] / np.maximum(acc.t_n[di], 1), np.nan)
            m37 = np.nanmean(per[:, band], axis=1)              # every 0.125 s bin counted equally, as the GUI
            axs[1].plot(speeds, 100 * m37, color=col(d), label=short(d))
            top37 = max(top37, float(np.nanmax(100 * m37)))
            for si, sp in enumerate(speeds):
                for k in range(NK):
                    if acc.t_n[di, si, k]:
                        h = np.cumsum(acc.t_hist[di, si, k])
                        q25, q75 = (np.searchsorted(h, h[-1] * p) / NQ for p in (0.25, 0.75))
                        over.append((d, sp, round(float(x[k]), 3), round(float(per[si, k]), 5), q25, q75, int(acc.t_n[di, si, k])))
        ax = axs[0]
        ax.axvspan(DRONE_S - 7, DRONE_S - 3, color=INK2, alpha=0.08, lw=0)
        ax.axvline(DRONE_S, color=INK2, lw=1, ls=(0, (4, 3)))
        ax.text(DRONE_S - 0.1, 96, "impact", color=INK2, fontsize=8, va="top", ha="right")
        ax.text(DRONE_S - 5, 96, "3-7 s before impact", color=INK2, fontsize=8, va="top", ha="center")
        ax.set(xlim=(-2, DRONE_S + 1), ylim=(0, 100), xticks=range(-2, int(DRONE_S) + 2),
               xlabel="Time in the drone file (s), impact at 10 s", ylabel="Mean confidence (%)",
               title="Confidence before impact, all speeds")
        ax.legend(loc="upper left")
        axs[1].set(ylim=(0, 10 * np.ceil(top37 * 1.15 / 10)), xlabel="Speed (km/h)",
                   ylabel="Mean confidence 3-7 s before impact (%)",
                   title="The 3-7 s mean, by speed")
        fig.text(0.01, 0.01, "Every drone round pooled: both drones, all levels, pitches, start times and backgrounds.",
                 fontsize=8, color=INK2)
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        fig.savefig(out / "confidence_over_time.svg")
        plt.close(fig)
        with open(out / "confidence_over_time.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["detector", "speed_kmh", "time_in_drone_file_s", "mean", "p25", "p75", "windows"])
            w.writerows(over)

        # ---- confidence over time per detector, five speeds
        pick = [speeds.index(s) for s in (80.0, 105.0, 130.0, 155.0, 180.0) if s in speeds]
        fig, axs = plt.subplots(2, 2, figsize=(9, 6), sharex=True, sharey=True)
        for ax, di in zip(axs.flat, order):
            d = dets[di]
            for c, si in zip(SPEED_RAMP, pick):
                per = np.where(acc.t_n[di, si] > 0, acc.t_sum[di, si] / np.maximum(acc.t_n[di, si], 1), np.nan)
                ax.plot(x, 100 * per, color=c, label=f"{speeds[si]:g} km/h")
            ax.axvline(DRONE_S, color=INK2, lw=1, ls=(0, (4, 3)))
            ax.set(title=short(d), xlim=(-2, DRONE_S + 1), ylim=(0, 100))
        axs[0, 0].legend(loc="upper left", fontsize=8)
        for ax in axs[1]:
            ax.set_xlabel("Time in the drone file (s), impact at 10 s")
        for ax in axs[:, 0]:
            ax.set_ylabel("Mean confidence (%)")
        fig.tight_layout()
        fig.savefig(out / "confidence_by_speed.svg")
        plt.close(fig)

    # ---- the threshold trade-off, against the share of no-drone windows that alarm: it only grows as the
    # threshold falls (separate false alarms do not: at very low thresholds they merge into long runs), and it
    # is the unit the frozen thresholds were set with
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.8))
    trade = []
    for di in order:
        d = dets[di]
        sw = sweep(acc, di)
        ok = sw["fpr"] > 0
        y0 = sw["l3"] if acc.impact else sw["detected"]       # without an impact: any detection, and its delay
        axs[0].plot(sw["fpr"][ok], 100 * y0[ok], color=col(d), label=short(d))
        good = ok & (sw["detected"] * sw["rounds"] >= 100)   # a mean over fewer than 100 rounds is not drawn
        axs[1].plot(sw["fpr"][good], sw["lead"][good], color=col(d), label=short(d))
        ex = acc.exact[di].sum(0)
        n = acc.rounds[di].sum()
        fa_h = acc.fa_exact[di] / sw["hours"]
        fpr = acc.at_thr[di, g_all, 1] / acc.neg[di, g_all].sum()   # exact, at the frozen threshold
        axs[0].plot([fpr], [100 * (ex[2] if acc.impact else ex[0]) / n], "o", ms=6, color=col(d), mec=SURFACE,
                    mew=1.5, zorder=5)
        axs[1].plot([fpr], [ex[1] / ex[0]], "o", ms=6, color=col(d), mec=SURFACE, mew=1.5, zorder=5)
        for t in range(0, NB + 1, 20):                       # the CSV: every 0.001
            trade.append((d, round(sw["t"][t], 4), round(float(sw["fa_h"][t]), 4), round(float(sw["fpr"][t]), 6),
                          round(float(sw["detected"][t]), 5), *([round(float(sw["l3"][t]), 5)] if acc.impact else []),
                          None if np.isnan(sw["lead"][t]) else round(float(sw["lead"][t]), 4)))
        log(f"{short(d)} at its threshold {acc.thr[di]:.4f}: detected {ex[0] / n:.4f}, "
            + (f">= 3 s {ex[2] / n:.4f}, mean lead {ex[1] / ex[0]:.4f} s, " if acc.impact else
               f"mean delay {ex[1] / ex[0]:.4f} s, ")
            + f"window FPR {fpr:.5f}, {acc.fa_exact[di]:,} false alarms in {sw['hours']:.1f} h = {fa_h:.2f}/h")
    xl = "False-positive rate (no-drone windows), log axis"
    if acc.impact:
        axs[0].set(ylabel="Detected ≥ 3 s before impact (%)", title="Early detection against false positives")
        axs[1].set(ylabel="Mean time before impact (s)", title="Time before impact against false positives")
    else:
        axs[0].set(ylabel="Drone rounds detected (%)", title="Detection against false positives")
        axs[1].set(ylabel="Mean delay to the first alarm (s)", title="Delay against false positives")
    axs[0].set(xscale="log", xlim=(1e-5, 1), ylim=(0, 100), xlabel=xl)
    axs[1].set(xscale="log", xlim=(1e-5, 1), xlabel=xl)
    axs[0].legend(loc="upper left")
    fig.text(0.01, 0.055, "Each curve moves one detector's threshold from high (left) to low (right). Dots: the frozen "
             "threshold.", fontsize=8, color=INK2)
    fig.text(0.01, 0.015, "A false positive is a no-drone window at or above the threshold. With a 0.125 s hop, 1 % is "
             "288 alarming windows per hour of no-drone audio.", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out / "threshold_tradeoff.svg")
    plt.close(fig)
    with open(out / "threshold_tradeoff.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["detector", "threshold", "false_alarms_per_hour", "no_drone_window_fpr", "detected",
                    *(["detected_3s_before_impact", "mean_time_before_impact_s"] if acc.impact else ["mean_delay_s"])])
        w.writerows(trade)
    return rows


def build_acc(cfg: dict, rounds_files, score_files, cache, reuse, limit, subset, log) -> "Acc":
    """The histograms of one run: from the cache, or one pass over its rounds and scores. The ROC groups use only
    the distractors that are off in some round: a layer on in every round (Test 3's wind) is background, as the
    war soundscape, so "no distractors" still has rounds (as the GUI's distractors())."""
    plan = cfg["plan"]
    impact = plan["kind"] == "modified"
    if reuse and cache and cache.exists():
        log(f"histograms from {cache}")
        return Acc.load(cache)
    layers = [n for n in plan["layers"] if n != "war soundscape"]
    speeds = sorted(float(v) for v in plan["speeds"]) if impact else []
    rc = cache.with_suffix(".rounds.npz") if cache else None
    if rc and rc.exists():
        m = dict(np.load(rc))
        log(f"the rounds' settings from {rc}")
    else:
        m = read_rounds(rounds_files, cfg, layers, speeds, log, subset)
        if rc:
            np.savez_compressed(rc, **m)
    vary = [j for j in range(len(layers)) if not m["on"][m["seen"], j].all()]
    layers = [layers[j] for j in vary]
    m["on"] = m["on"][:, vary]
    names = [LAYER_NAMES.get(n, n) for n in layers]
    groups = ["all rounds", "no distractors", *(["all distractors on"] if len(layers) > 1 else []),
              *(f"{n} on" for n in names), *(f"only {n}" for n in names)]
    log(f"{int(m['drone'].sum()):,} drone rounds, {int((m['seen'] & ~m['drone']).sum()):,} no-drone rounds; "
        f"distractors that vary: {names}")
    acc = Acc(plan["detectors"], groups, max(1, len(speeds)), np.array([cfg["thresholds"][d] for d in plan["detectors"]]),
              impact)
    stream_scores(score_files, m, acc, layers, log, limit)
    if cache:
        acc.save(cache)
        log(f"histograms kept in {cache}")
    return acc


def draw_compare(accs: dict, out: Path, speeds: list[float], det: str, log) -> list[dict]:
    """The figures with the versions of one test as the series (Test 3: physical against virtual), for one
    detector; the CSV files hold every detector."""
    plt = style()
    labs = list(accs)
    col = dict(zip(labs, ("#338ced", "#e76624", "#00a888", "#d28e05")))   # as the explorer's version series
    a0 = accs[labs[0]]
    di, g_all = a0.dets.index(det), a0.groups.index("all rounds")
    dot = dict(ms=6, mec=SURFACE, mew=1.5, zorder=5)

    # ---- ROC
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.8))
    rows = []
    for lab, acc in accs.items():
        c = roc(acc, di, g_all)
        x, y = thin(c["fpr"], c["tpr"])
        axs[0].plot(x, y, color=col[lab], label=f"{lab}  AUC {round(c['auc'], 4):.3f}")
        xl, yl = thin(np.maximum(c["fpr"], 1e-7), c["tpr"], logx=True)
        axs[1].plot(xl, yl, color=col[lab], label=lab)
        tp, fp = acc.at_thr[di, g_all] / [c["npos"], c["nneg"]]
        for ax in axs:
            ax.plot([fp], [tp], "o", color=col[lab], **dot)
        for dj, d in enumerate(acc.dets):
            for g, name in enumerate(acc.groups):
                cg = roc(acc, dj, g)
                if not cg["npos"] or not cg["nneg"]:
                    continue
                tpg, fpg = acc.at_thr[dj, g] / [cg["npos"], cg["nneg"]]
                rows.append(dict(version=lab, detector=d, group=name, auc=round(cg["auc"], 4), drone_windows=cg["npos"],
                                 no_drone_windows=cg["nneg"], threshold=round(float(acc.thr[dj]), 4),
                                 tpr_at_threshold=round(float(tpg), 4), fpr_at_threshold=round(float(fpg), 5),
                                 **{f"tpr_at_fpr_{f}": (None if tpr_at(cg, f) is None else round(tpr_at(cg, f), 4))
                                    for f in (0.001, 0.01, 0.05, 0.1)}))
    axs[0].plot([0, 1], [0, 1], color=AXIS, lw=0.8, ls=(0, (4, 3)))
    axs[0].set(xlim=(0, 1), ylim=(0, 1), xlabel="False-positive rate (no-drone windows)",
               ylabel="True-positive rate (drone windows)", title=f"ROC, {short(det)}, all rounds")
    axs[1].set(xscale="log", xlim=(1e-5, 1), ylim=(0, 1), xlabel="False-positive rate, log axis",
               title="The same, low false-positive rates")
    axs[0].legend(loc="lower right")
    fig.text(0.01, 0.01, "Dots: the frozen threshold. 1 s windows, 0.125 s hop; windows straddling the drone's start "
             "or end are left out.", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "roc.svg")
    plt.close(fig)
    with open(out / "roc_auc.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # ---- confidence before impact, one panel per speed
    x = (np.arange(NK) + K0) * HOP
    fig, axs = plt.subplots(1, len(speeds), figsize=(10, 3.2), sharey=True)
    over = []
    for si, (ax, sp) in enumerate(zip(np.atleast_1d(axs), speeds)):
        for lab, acc in accs.items():
            per = np.where(acc.t_n[di, si] > 0, acc.t_sum[di, si] / np.maximum(acc.t_n[di, si], 1), np.nan)
            ax.plot(x, 100 * per, color=col[lab], label=lab)
        ax.axvline(DRONE_S, color=INK2, lw=1, ls=(0, (4, 3)))
        ax.set(title=f"{sp:g} km/h", xlim=(-2, DRONE_S + 1), ylim=(0, 100), xticks=(0, 5, 10))
    np.atleast_1d(axs)[0].set_ylabel("Mean confidence (%)")
    np.atleast_1d(axs)[0].legend(loc="upper left", fontsize=8)
    fig.supxlabel("Time in the drone file (s), impact at 10 s (dashed)", fontsize=9, color=INK2)
    fig.tight_layout()
    fig.savefig(out / "confidence_over_time.svg")
    plt.close(fig)
    for lab, acc in accs.items():
        for dj, d in enumerate(acc.dets):
            for si, sp in enumerate(speeds):
                for k in range(NK):
                    if acc.t_n[dj, si, k]:
                        h = np.cumsum(acc.t_hist[dj, si, k])
                        q25, q75 = (np.searchsorted(h, h[-1] * p) / NQ for p in (0.25, 0.75))
                        over.append((lab, d, sp, round(float(x[k]), 3), round(float(acc.t_sum[dj, si, k] / acc.t_n[dj, si, k]), 5),
                                     q25, q75, int(acc.t_n[dj, si, k])))
    with open(out / "confidence_over_time.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["version", "detector", "speed_kmh", "time_in_drone_file_s", "mean", "p25", "p75", "windows"])
        w.writerows(over)

    # ---- the threshold trade-off
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.8))
    trade = []
    for lab, acc in accs.items():
        for dj, d in enumerate(acc.dets):
            sw = sweep(acc, dj)
            ex, n = acc.exact[dj].sum(0), acc.rounds[dj].sum()
            fpr = acc.at_thr[dj, g_all, 1] / acc.neg[dj, g_all].sum()
            if dj == di:
                ok = sw["fpr"] > 0
                axs[0].plot(sw["fpr"][ok], 100 * sw["l3"][ok], color=col[lab], label=lab)
                good = ok & (sw["detected"] * sw["rounds"] >= 100)
                axs[1].plot(sw["fpr"][good], sw["lead"][good], color=col[lab], label=lab)
                axs[0].plot([fpr], [100 * ex[2] / n], "o", color=col[lab], **dot)
                axs[1].plot([fpr], [ex[1] / ex[0]], "o", color=col[lab], **dot)
            for t in range(0, NB + 1, 20):
                trade.append((lab, d, round(sw["t"][t], 4), round(float(sw["fa_h"][t]), 4), round(float(sw["fpr"][t]), 6),
                              round(float(sw["detected"][t]), 5), round(float(sw["l3"][t]), 5),
                              None if np.isnan(sw["lead"][t]) else round(float(sw["lead"][t]), 4)))
            log(f"{lab} {short(d)} at {acc.thr[dj]:.4f}: detected {ex[0] / n:.4f}, >= 3 s {ex[2] / n:.4f}, "
                f"mean lead {ex[1] / ex[0]:.4f} s, window FPR {fpr:.5f}, {acc.fa_exact[dj]:,} false alarms in "
                f"{sw['hours'] * 60:.1f} min of no-drone audio")
    xl = "False-positive rate (no-drone windows), log axis"
    axs[0].set(xscale="log", xlim=(1e-5, 1), ylim=(0, 100), xlabel=xl, ylabel="Detected ≥ 3 s before impact (%)",
               title=f"Early detection against false positives, {short(det)}")
    axs[1].set(xscale="log", xlim=(1e-5, 1), xlabel=xl, ylabel="Mean time before impact (s)",
               title="Time before impact against false positives")
    axs[0].legend(loc="upper left")
    fig.text(0.01, 0.055, "Each curve moves the threshold from high (left) to low (right). Dots: the frozen threshold.",
             fontsize=8, color=INK2)
    fig.text(0.01, 0.015, "A false positive is a no-drone window at or above the threshold. With a 0.125 s hop, 1 % is "
             "288 alarming windows per hour of no-drone audio.", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out / "threshold_tradeoff.svg")
    plt.close(fig)
    with open(out / "threshold_tradeoff.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["version", "detector", "threshold", "false_alarms_per_hour", "no_drone_window_fpr", "detected",
                    "detected_3s_before_impact", "mean_time_before_impact_s"])
        w.writerows(trade)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--cache", type=Path, help="where to keep the histograms (an .npz)")
    ap.add_argument("--reuse", action="store_true", help="draw from --cache without reading the run again")
    ap.add_argument("--limit", type=int, help="a smoke test: only the first LIMIT members of scores.npz")
    ap.add_argument("--rounds", nargs="+", help="glob patterns of the rounds.csv files (default RUN_DIR/rounds.csv)")
    ap.add_argument("--scores", nargs="+", help="glob patterns of the score files (default RUN_DIR/scores.npz): "
                                                "the shards of a run that was not merged; duplicates are read once")
    ap.add_argument("--versions", nargs="+", metavar="LABEL=DIR",
                    help="several runs of the same plan drawn as the series of one set of figures (Test 3: physical "
                         "against virtual); each from DIR/rounds.csv and DIR/scores.npz, the config from RUN_DIR")
    ap.add_argument("--subset", action="store_true", help="the run holds only part of its plan's rounds")
    ap.add_argument("--detector", help="with --versions: the detector the figures draw (default the newest)")
    a = ap.parse_args()
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:6.0f} s] {s}", flush=True)  # noqa: E731
    cfg = json.loads((a.run / "config.json").read_text(encoding="utf-8"))
    plan = cfg["plan"]
    impact = plan["kind"] == "modified"                      # a real drone has no impact: delay instead of lead
    expand = lambda pats: [Path(p) for pat in pats for p in sorted(glob.glob(pat))]  # noqa: E731
    rounds_files = expand(a.rounds) if a.rounds else [a.run / "rounds.csv"]
    score_files = expand(a.scores) if a.scores else [a.run / "scores.npz"]
    speeds = sorted(float(s) for s in plan["speeds"]) if impact else []
    a.out.mkdir(parents=True, exist_ok=True)
    if a.versions:
        accs = {}
        for lab, d in (v.split("=", 1) for v in a.versions):
            cache = a.cache.with_name(f"{a.cache.stem}_{lab}.npz") if a.cache else None
            log(f"version {lab}: {d}")
            accs[lab] = build_acc(cfg, [Path(d) / "rounds.csv"], [Path(d) / "scores.npz"], cache, a.reuse, a.limit,
                                  a.subset, log)
        det = a.detector or plan["detectors"][-1]
        rows = draw_compare(accs, a.out, speeds, det, log)
        by = {(r["version"], r["group"]): r for r in rows if r["detector"] == det}
        f = lambda v, p=1: "–" if v is None else f"{100 * v:.{p}f} %"  # noqa: E731
        print(f"\n| Rounds ({short(det)}) | " + " | ".join(accs) + " |\n|---|" + "---:|" * len(accs))
        for g in accs[next(iter(accs))].groups:
            print(f"| {g} | " + " | ".join(f"{by[(v, g)]['auc']:.3f}" if (v, g) in by else "–" for v in accs) + " |")
        print("\n| Version | AUC | Hit rate at 0.1 % FPR | Hit rate at 1 % FPR | At its threshold: hit rate | FPR |")
        print("|---|---:|---:|---:|---:|---:|")
        for v in accs:
            r = by[(v, "all rounds")]
            print(f"| {v} | {r['auc']:.3f} | {f(r['tpr_at_fpr_0.001'])} | {f(r['tpr_at_fpr_0.01'])} | "
                  f"{f(r['tpr_at_threshold'])} | {f(r['fpr_at_threshold'], 2)} |")
        log("done")
        return
    acc = build_acc(cfg, rounds_files, score_files, a.cache, a.reuse, a.limit, a.subset, log)
    rows = draw(acc, a.out, speeds, log)
    # the page's tables, in markdown: AUC per group, and the all-rounds hit rates
    names = [short(d) for d in reversed(acc.dets)]
    by = {(short(r["detector"]), r["group"]): r for r in rows}
    f = lambda v, p=1: "–" if v is None else f"{100 * v:.{p}f} %"  # noqa: E731
    print("\n| Rounds | " + " | ".join(names) + " |\n|---|" + "---:|" * len(names))
    for g in acc.groups:
        print(f"| {g} | " + " | ".join(f"{by[(n, g)]['auc']:.3f}" if (n, g) in by else "–" for n in names) + " |")
    print("\n| Detector | AUC | Hit rate at 0.1 % FPR | Hit rate at 1 % FPR | At its threshold: hit rate | FPR |")
    print("|---|---:|---:|---:|---:|---:|")
    for n in names:
        r = by[(n, "all rounds")]
        print(f"| {n} | {r['auc']:.3f} | {f(r['tpr_at_fpr_0.001'])} | {f(r['tpr_at_fpr_0.01'])} | "
              f"{f(r['tpr_at_threshold'])} | {f(r['fpr_at_threshold'], 2)} |")
    log("done")


if __name__ == "__main__":
    sys.exit(main())
