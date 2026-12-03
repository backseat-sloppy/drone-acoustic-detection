"""How fast complete_test_run.py runs on this machine, and how many workers to give it:

    uv run python scripts/gauge_workers.py [plans/gauge_plan.json] [--workers 1,2,4,8] [--gpus N] [--full PLAN ...]

Runs the gauge plan once per worker count (default 1, 2, 4, ... up to the CPU's cores), timing the whole run
(start-up and merge included, as a real run has them), and prints rounds per second for each. Then the time the
--full plans (default *FINALTest.json in artifacts/complete_test and plans/) would take at the best count. The runs go to a temporary folder on
this machine's disk and are deleted. On Windows use scripts\\gauge_gpu.cmd, which sets up CUDA torch first.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import complete_test_run as R  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("plan", type=Path, nargs="?", default=ROOT / "plans/gauge_plan.json")
    ap.add_argument("--workers", help="comma-separated worker counts (default: 1, 2, 4, ... up to the CPU cores)")
    ap.add_argument("--gpus", type=int, help="passed to complete_test_run.py (default: every GPU)")
    finals = {f.name: f for d in ("artifacts/complete_test", "plans") for f in (ROOT / d).glob("*FINALTest.json")}
    ap.add_argument("--full", type=Path, nargs="*", default=sorted(finals.values()))
    a = ap.parse_args()

    cores = os.cpu_count() or 1
    counts = [int(x) for x in a.workers.split(",")] if a.workers else [n for n in (1, 2, 4, 8, 12, 16, 24, 32, 48, 64) if n <= cores]
    plan, _ = R.load_plan(a.plan)
    c = plan.count()
    print(f"gauge plan: {c['total']} rounds, {len(plan.detectors)} detectors ({c['detector_runs']} detector runs); "
          f"{cores} CPU threads; worker counts {counts}", flush=True)

    tmp = Path(tempfile.mkdtemp(prefix="dad_gauge_"))
    rate = {}                                                 # workers -> detector runs per second
    try:
        for n in counts:
            cmd = [sys.executable, str(Path(__file__).parent / "complete_test_run.py"), str(a.plan),
                   "--workers", str(n), "--out", str(tmp / f"w{n}"), *(["--gpus", str(a.gpus)] if a.gpus is not None else [])]
            t0 = time.perf_counter()
            done = subprocess.run(cmd, stdout=subprocess.DEVNULL)
            s = time.perf_counter() - t0
            if done.returncode:
                print(f"{n:3d} workers: failed (exit {done.returncode}); stopping here", flush=True)
                break
            rate[n] = c["detector_runs"] / s
            print(f"{n:3d} workers: {s:7.1f} s   {c['total'] / s:6.2f} rounds/s   {s / c['total']:6.3f} s/round", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if not rate:
        raise SystemExit("no run finished")

    best = max(rate, key=rate.get)
    print(f"\nfastest: {best} workers. Use: scripts\\run_on_gpu.cmd PLAN.json --workers {best}")
    # shortcut: scales by detector runs (the networks dominate, entry 328); a plan with other detectors or layers runs at another rate.
    for f in a.full:
        fc = R.load_plan(f)[0].count()
        h = fc["detector_runs"] / rate[best] / 3600
        print(f"  {f.name}: {fc['total']:,} rounds, {fc['detector_runs']:,} detector runs -> about {h:,.1f} h ({h / 24:,.1f} days)")


if __name__ == "__main__":
    main()
