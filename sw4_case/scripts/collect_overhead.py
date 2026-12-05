#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Collect the overhead A/B runs (overhead/*.in, logs/overhead_*.log) into results/overhead.json.

All runs: 5 s (200 steps, no prefilter), 8 ranks x 1 thread, one ssioutput of the same
161 x 161 x 71 window every 4 steps (50 frames), float32. The 'essi' timer (avg over
ranks) is the direct cost of the volume output; the time-stepping total is noisy
because the workstation was shared (load average 10-15).

Usage (from sw4_case/): scripts/collect_overhead.py results/overhead.json
"""

import json
import re
import sys
from pathlib import Path

RUNS = {  # tag -> (description, output dir)
    "none": "no volume output",
    "ref": "uncompressed, bufferInterval=10",
    "zfp": "zfp-accuracy=1e-4 m/s, bufferInterval=10",
    "zfp_acc5e-3": "zfp-accuracy=5e-3 m/s (~1e-2 PGV), bufferInterval=10",
    "zfp_acc1.5e-2": "zfp-accuracy=1.5e-2 m/s (~3e-2 PGV), bufferInterval=10",
    "zfp_rate4": "zfp-rate=4, bufferInterval=10",
    "zfp_prec12": "zfp-precision=12, bufferInterval=10",
    "zfpchunk32": "zfp-accuracy=1e-4, bufferInterval=2, SSI_CHUNK_X/Y/Z=32",
    "zfpchunk16": "zfp-accuracy=1e-4, bufferInterval=2, SSI_CHUNK_X/Y/Z=16",
}


def main(out: Path) -> None:
    res = {}
    for tag, desc in RUNS.items():
        log = Path(f"logs/overhead_{tag}.log")
        if not log.exists():
            continue
        txt = log.read_text(errors="replace")
        r = {"description": desc}
        m = re.search(r"Execution time, time stepping phase (?:(\d+) minutes )?([0-9.e+-]+) seconds", txt)
        if m:
            r["stepping_s"] = 60 * int(m.group(1) or 0) + float(m.group(2))
        m = re.search(r"^\s+essi\s+200\s+8\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)", txt, re.M)
        r["essi_avg_s"] = float(m.group(2)) if m else None
        r["essi_max_s"] = float(m.group(3)) if m else None
        m = re.search(r"Maximum resident set size \(kbytes\): (\d+)", txt)
        r["max_rss_rank_mb"] = int(m.group(1)) / 1024 if m else None
        r["exit_ok"] = "Exit status: 0" in txt or ("rc=0" in txt and "Exit status" not in txt)
        ssi = list(Path(f"output_overhead_{tag}").glob("*.ssi"))
        r["ssi_bytes"] = ssi[0].stat().st_size if ssi else None
        res[tag] = r
    ref = res.get("ref", {}).get("ssi_bytes")
    for r in res.values():
        if ref and r.get("ssi_bytes"):
            r["ratio_vs_ref"] = ref / r["ssi_bytes"]
    out.write_text(json.dumps(res, indent=1))
    print(f"{'tag':14s} {'step s':>7s} {'essi s':>7s} {'RSS MB':>7s} {'ssi MB':>8s} {'ratio':>6s}  description")
    for t, r in res.items():
        print(f"{t:14s} {r.get('stepping_s', 0):7.1f} {r['essi_avg_s'] or 0:7.2f} {r['max_rss_rank_mb'] or 0:7.0f} "
              f"{(r['ssi_bytes'] or 0) / 1e6:8.1f} {r.get('ratio_vs_ref', 0):6.2f}  {r['description']}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
