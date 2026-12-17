"""Build the data files of a results explorer on the documentation site from one complete-test run:

    uv run python scripts/report_results/build_explorer_data.py RUN_DIR OUT_DIR [--pool start_s ...]
        [--label FILE=NAME ...]

Test 2 on the site was built with
    --label drone1_2_Audio_2_raw_00m14-00m24.wav=AnechoicDrone_1 --label drone_2_Audio_2_raw_0127-0137.wav=AnechoicDrone_2

RUN_DIR is a merged run folder of scripts/Complete_Test_Gui.py (rounds.csv and config.json, as
scripts/merge_shards.py leaves them). OUT_DIR is where the site serves the files from, for example
docs/assets/results/test2. The raw run is gigabytes; the explorer gets a summed cube instead:

    meta.json          the settings, their values, the field layout and scales, the no-drone rounds,
                       the thresholds and where the numbers came from
    <detector>.bin     one file per detector: for every combination of the settings that vary (the cell),
                       the drone rounds' counts and sums, pooled over the --pool settings (default: the
                       drone's start time)

A cell holds sums, not means, so any filter in the browser adds cells together and gets the same mean a
pass over the rounds would. The means are the ones complete_test_engine.write_summary writes to
summary.csv: each round's recall, false-positive rate, delay, lead and mean confidences, averaged over the
rounds where they exist. Two counts are added: rounds with a first alarm (summary.csv's share_detected)
and rounds whose first alarm came at least REACTION_S (3 s) before impact.

Sums are stored as unsigned 16-bit integers with a scale per field (meta.json), counts as 8- or 16-bit
integers; a count that is the same in every cell is stored once in meta.json. The script checks the
quantised cube against the unquantised sums and prints the largest error of a mean over all rounds.

ITU ARIS (CLAUDE.md section 5): a cube from an ITU ARIS run holds test scores only. It reports a finished
model's results and is never used for training, tuning or design choices.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

csv.field_size_limit(10**9)

REACTION_S = 3.0                                             # src/dad/wavio.py: R5
LAYER_LABELS = {"wind (Pd)": "Wind", "cars": "Cars", "helicopter": "Helicopter", "insects": "Insects",
                "war soundscape": "War soundscape"}
# fields: name -> (kind, round value). kind "count" adds 1 when the round value is true, "sum" adds the value
# and has a partner "<name>_n" count of the rounds where it exists.
SUM_FIELDS = ("recall", "fpr", "delay", "lead", "conf_drone", "conf_no_drone")
COUNT_FIELDS = ("rounds", "detected", "false_alarm", "lead_3s")


def num(v: str):
    return None if v in ("", "None") else float(v)


def drone_parts(label: str) -> tuple[str, float | None, float]:
    """file, speed (km/h) and pitch of a modified drone label "name @ 100 km/h[, pitch x0.8]"; a real drone
    is its file name, no speed, pitch 1."""
    if " @ " not in label:
        return label, None, 1.0
    name, rest = label.rsplit(" @ ", 1)
    speed, _, pitch = rest.partition(" km/h")
    pitch = pitch.removeprefix(", pitch x")
    return name, float(speed), float(pitch) if pitch else 1.0


def key(v) -> str:
    """One value as the cube writes it: numbers without trailing zeros, 'off' for a layer that is off."""
    if v in (None, "", "off"):
        return "off"
    return f"{round(float(v), 4):g}"


def settings(plan: dict) -> list[dict]:
    """Every setting a drone round can take, in the order the cube uses, with its values."""
    out = []
    if plan["kind"] == "modified":
        files = sorted({Path(d).name for d in plan["drones"]})
        out += [dict(id="file", label="Drone", values=files),
                dict(id="speed_kmh", label="Speed (km/h)", values=[key(s) for s in plan["speeds"]]),
                dict(id="pitch", label="Pitch factor", values=[key(p) for p in plan["pitches"]])]
    else:
        out.append(dict(id="drone", label="Drone clip", values=sorted(Path(d).name for d in plan["drones"])))
    out.append(dict(id="drone_level_db", label="Drone level at 1 m (dB SPL)" if plan["kind"] == "modified"
                    else "Drone level (dB SPL)", values=[key(v) for v in plan["drone_levels"]]))
    out.append(dict(id="start_s", label="Drone start (s)", values=None))     # filled from the rounds
    for name, levels in plan["layers"].items():
        vals = [key(v) for v in levels]
        if name in plan.get("also_without", []):
            vals = ["off", *vals]
        out.append(dict(id=name, label=LAYER_LABELS.get(name, name), values=vals, layer=True))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--pool", nargs="*", default=["start_s"],
                    help="settings to pool over (sum) instead of keeping as a filter (default: start_s)")
    ap.add_argument("--label", action="append", default=[], metavar="FILE=NAME",
                    help="the name the site shows for a drone file (the file name stays its id in the cube)")
    ap.add_argument("--rounds", nargs="+", type=Path,
                    help="the rounds.csv files to read (default RUN_DIR/rounds.csv): the shards of a run that was not "
                         "merged; a round and detector found twice is counted once, and the two rows must agree")
    ap.add_argument("--name", help="the run's name in meta.json (default: RUN_DIR's folder name)")
    ap.add_argument("--versions", nargs="+", metavar="LABEL=DIR",
                    help="several runs of the same plan as one cube, with a Version filter (for example the physical "
                         "and the virtual Test 3); each run's rows are read from DIR/rounds.csv, the config from RUN_DIR")
    ap.add_argument("--subset", action="store_true",
                    help="the run holds only part of its plan's rounds (a folder with some drones taken out): the "
                         "settings' values come from the rows, and the row count is not checked against the plan")
    a = ap.parse_args()
    names = dict(x.split("=", 1) for x in a.label)
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:6.0f} s] {s}", flush=True)  # noqa: E731

    cfg = json.loads((a.run / "config.json").read_text(encoding="utf-8"))
    plan, dets = cfg["plan"], cfg["plan"]["detectors"]
    versions = [v.split("=", 1) for v in a.versions or []]
    sources = ([(lab, Path(d) / "rounds.csv") for lab, d in versions] if versions
               else [(None, p) for p in a.rounds or [a.run / "rounds.csv"]])

    def read(path):
        """The rows of one rounds.csv as (column index, row)."""
        with open(path, newline="", encoding="utf-8") as fh:
            rd = csv.reader(fh)
            head = next(rd)
            c = {h: i for i, h in enumerate(head)}
            for row in rd:
                yield c, row

    def settings_of(c, row) -> dict:
        file, speed, pitch = drone_parts(row[c["drone"]])
        out = dict(file=file, drone=file, speed_kmh=key(speed), pitch=key(pitch),
                   drone_level_db=key(row[c["drone_level_db"]]), start_s=key(row[c["start_s"]]))
        out.update({n: key(row[c[f"{n}_db"]]) for n in plan["layers"]})
        return out

    sets = settings(plan)
    seen_vals = None
    if a.subset or "start_s" not in a.pool:                  # the values the rows hold, in the plan's order
        seen_vals = {}
        for _, path in sources:
            for c, row in read(path):
                if row[c["drone"]] != "none":
                    for k, v in settings_of(c, row).items():
                        seen_vals.setdefault(k, set()).add(v)
        log(f"values in the rows: { {k: len(v) for k, v in seen_vals.items()} }")
    for s in sets:
        if s["id"] == "start_s":
            s["values"] = (sorted(seen_vals["start_s"], key=float) if seen_vals and "start_s" not in a.pool else [])
        elif seen_vals and s["values"]:
            s["values"] = [v for v in s["values"] if v in seen_vals.get(s["id"], ())]
    # a setting with one value is constant, not a filter
    const = {s["id"]: s["values"][0] for s in sets if s["values"] is not None and len(s["values"]) == 1}
    dims = [s for s in sets if s["id"] not in a.pool and s["values"] and len(s["values"]) > 1]
    if versions:
        dims.insert(0, dict(id="version", label="Version", values=[lab for lab, _ in versions]))
    sizes = [len(s["values"]) for s in dims]
    n_cells = int(np.prod(sizes))
    index = [{v: i for i, v in enumerate(s["values"])} for s in dims]
    strides = np.cumprod([1, *sizes[::-1]])[::-1][1:].tolist()
    layer_dims = [s for s in dims if s.get("layer")]
    nd_dims = ([dims[0]] if versions else []) + layer_dims   # what a no-drone round can be filtered by
    log(f"{len(dims)} filters {[s['id'] for s in dims]}, {n_cells:,} cells per detector, {len(dets)} detectors")

    fields = [*COUNT_FIELDS, *SUM_FIELDS, *(f"{f}_n" for f in SUM_FIELDS)]
    cube = {f: np.zeros((len(dets), n_cells)) for f in fields}
    nod_cells = int(np.prod([len(s["values"]) for s in nd_dims])) if nd_dims else 1
    nod = {f: np.zeros((len(dets), nod_cells)) for f in ("rounds", "false_alarm", "fpr", "fpr_n",
                                                         "conf_no_drone", "conf_no_drone_n")}
    det_i = {d: i for i, d in enumerate(dets)}
    R = cfg["count"]["total"]
    seen = np.zeros((max(1, len(versions)), R + 1, len(dets)), bool)   # a round and detector already counted
    sig = np.zeros((max(1, len(versions)), R + 1, len(dets)), np.int64)  # its numbers, to check a second copy
    rows = dups = differ = 0
    for vi, (vlab, path) in enumerate(sources):
        vi = vi if versions else 0
        key_cols = None
        for c, row in read(path):
            if key_cols is None:
                key_cols = [c[k] for k in ("tp", "fn", "fp", "tn", "first_alarm_s", "lead_s", "mean_conf_drone")]
            d = det_i[row[c["detector"]]]
            rnd = int(row[0])
            h = hash(tuple(row[i] for i in key_cols))
            if seen[vi, rnd, d]:                             # the same round in two shards
                dups += 1
                differ += int(sig[vi, rnd, d] != h)
                continue
            seen[vi, rnd, d], sig[vi, rnd, d] = True, h
            rows += 1
            vals = dict(recall=num(row[c["recall"]]), fpr=num(row[c["false_positive_rate"]]),
                        delay=num(row[c["delay_s"]]), lead=num(row[c["lead_s"]]),
                        conf_drone=num(row[c["mean_conf_drone"]]), conf_no_drone=num(row[c["mean_conf_no_drone"]]))
            fa = row[c["any_false_alarm"]] == "True"
            got = settings_of(c, row)
            got["version"] = vlab
            if row[c["drone"]] == "none":                    # a no-drone round: only the layers (and version) apply
                j = 0
                for s in nd_dims:
                    j = j * len(s["values"]) + s["values"].index(got[s["id"]])
                nod["rounds"][d, j] += 1
                nod["false_alarm"][d, j] += fa
                for f in ("fpr", "conf_no_drone"):
                    if vals[f] is not None:
                        nod[f][d, j] += vals[f]
                        nod[f"{f}_n"][d, j] += 1
                continue
            j = 0
            for s, ix, st in zip(dims, index, strides):
                j += ix[got[s["id"]]] * st
            cube["rounds"][d, j] += 1
            cube["detected"][d, j] += row[c["first_alarm_s"]] not in ("", "None")
            cube["false_alarm"][d, j] += fa
            cube["lead_3s"][d, j] += vals["lead"] is not None and vals["lead"] >= REACTION_S
            for f in SUM_FIELDS:
                if vals[f] is not None:
                    cube[f][d, j] += vals[f]
                    cube[f"{f}_n"][d, j] += 1
            if rows % 1_000_000 == 0:
                log(f"{rows:,} rows")
    want = cfg["count"]["total"] * len(dets) * max(1, len(versions))
    log(f"{rows:,} rows read ({dups:,} duplicates skipped, {differ:,} of them differing), plan says {want:,}")
    if a.subset:
        log("a subset of the plan (--subset): the row count is not checked against it")
    elif rows != want or not seen[:, 1:].all():
        raise SystemExit("the rows differ from the plan; nothing written")
    if differ:
        raise SystemExit("a round found twice has different numbers in its two copies; nothing written")

    # ---------------------------------------------------------------- quantise and write
    a.out.mkdir(parents=True, exist_ok=True)
    sums = (*SUM_FIELDS, "fpr", "conf_no_drone")
    layout, consts, off = pack(cube, fields, sums, n_cells, 0)
    off += -off % 4                                          # the no-drone block starts aligned
    nd_fields = list(nod)
    nd_layout, nd_consts, end = pack(nod, nd_fields, sums, nod_cells, off)
    max_err = 0.0
    slug = lambda d: d.replace(" ", "_").replace("/", "_")  # noqa: E731
    for di, d in enumerate(dets):
        buf = bytearray()
        for arrs, lay in ((cube, layout), (nod, nd_layout)):
            for L in lay:
                buf += b"\0" * (L["offset"] - len(buf))      # padding before an aligned block
                q = np.rint(arrs[L["field"]][di] * L["scale"])
                if arrs is cube and L["field"] in SUM_FIELDS:   # the error a mean over every round would carry
                    n = cube[f"{L['field']}_n"][di].sum()
                    if n:
                        max_err = max(max_err, abs((q / L["scale"]).sum() - cube[L["field"]][di].sum()) / n)
                buf += q.astype("<u2" if L["type"] == "u16" else "u1").tobytes()
        (a.out / f"{slug(d)}.bin").write_bytes(bytes(buf))
    meta = dict(
        source=dict(run=a.name or a.run.name, rounds_csv_rows=rows, plan_rounds=cfg["count"]["total"],
                    rounds_per_detector=rows // (len(dets) * max(1, len(versions))), subset=a.subset,
                    built=time.strftime("%Y-%m-%d"), script="scripts/report_results/build_explorer_data.py",
                    kind=plan["kind"]),
        conditions=dict(window_s=1.0, hop_s=0.125, round_s=plan["length_s"], step_s=plan["step_s"],
                        pooled=a.pool, constant=const, approach=plan.get("approach"),
                        thresholds=cfg["thresholds"], reaction_s=REACTION_S),
        detectors=[dict(name=d, file=f"{slug(d)}.bin", threshold=cfg["thresholds"][d]) for d in dets],
        dims=[dict(id=s["id"], label=s["label"], values=s["values"], layer=bool(s.get("layer")),
                   **({"labels": [names.get(v, v) for v in s["values"]]} if s["id"] in ("file", "drone") and names else {}))
              for s in dims],
        cells=n_cells, layout=layout, constants=consts,
        no_drone=dict(dims=[s["id"] for s in nd_dims], cells=nod_cells, layout=nd_layout, constants=nd_consts),
    )
    (a.out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    log(f"wrote {len(dets)} detector files of {end:,} bytes and meta.json to {a.out}; constants {consts}; "
        f"largest quantisation error of an all-rounds mean: {max_err:.2e}")


def pack(arrs: dict, fields: list, sums: tuple, n: int, off: int) -> tuple[list, dict, int]:
    """The layout of per-detector arrays (detectors x n cells) from byte `off` on: a field that is the same in
    every cell (a count, or a sum that is 0 everywhere) is a constant; sums are unsigned 16-bit with a scale,
    counts 8-bit (16-bit above 255). 16-bit fields come first, so every 16-bit array starts on an even byte.
    -> (layout, constants, the byte after the last field)."""
    consts = {f: float(arrs[f].min()) for f in fields if arrs[f].min() == arrs[f].max()}
    u16 = [f for f in fields if f not in consts and (f in sums or arrs[f].max() > 255)]
    u8 = [f for f in fields if f not in consts and f not in u16]
    layout = []
    for f in [*u16, *u8]:
        typ = "u16" if f in u16 else "u8"
        scale = 65535 / arrs[f].max() if f in sums else 1.0
        layout.append(dict(field=f, type=typ, offset=off, scale=scale))
        off += n * (2 if typ == "u16" else 1)
    return layout, consts, off


if __name__ == "__main__":
    sys.exit(main())
