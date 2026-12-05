#!/usr/bin/env python3
"""After the smoke runs: pick dt, cfl and dumpInterval for exactly 0.1 s frames, estimate
the production cost, and write run/run.in.  Usage: plan_run.py WORK T_END"""
import csv, math, re, subprocess, sys, json
from pathlib import Path

work, t_end = Path(sys.argv[1]), float(sys.argv[2])
log = (work / "smoke/sw4_smoke_a.log").read_text()
dt_cfl = float(re.search(r"CFL=([0-9.e+-]+) prel\. time step=([0-9.e+-]+)", log).group(2))
cfl0 = float(re.search(r"CFL=([0-9.e+-]+) prel\. time step", log).group(1))
n = math.ceil(0.1 / dt_cfl - 1e-9)      # steps per 0.1 s frame
dt = 0.1 / n
cfl = cfl0 * dt / dt_cfl                # SW4: prel dt = cfl * (dt_cfl / cfl0); N = round(T / prel dt)
steps = round(t_end / dt)

def stepping(kind):
    rows = {r["region"]: r for r in csv.DictReader(open(work / f"logs/timers_{kind}.csv"))}
    ts = rows["solve/time_stepping"]
    nsteps = int(rows["solve/time_stepping/predictor"]["calls_max"])
    return float(ts["max_s"]) / nsteps, nsteps, rows

per_a, na, _ = stepping("smoke_a")
per_b, nb, rows_b = stepping("smoke_b")
plan = dict(dt_cfl_at_cfl0=dt_cfl, cfl0=cfl0, steps_per_frame=n, dt=dt, cfl=cfl, steps=steps,
            per_step_a=per_a, per_step_b=per_b, steps_a=na, steps_b=nb,
            ssi_overhead_frac=(per_b - per_a) / per_a,
            est_stepping_s=per_b * steps * 1.12)  # +12 % for prefilter pre-roll steps
print(json.dumps(plan, indent=1))
(work / "run/plan.json").write_text(json.dumps(plan, indent=1))
subprocess.run([sys.executable, str(work / "make_inputs.py"), str(work / "run"), "run",
                str(t_end), f"{cfl:.12f}", str(n)], check=True)
