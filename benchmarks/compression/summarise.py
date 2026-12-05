#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Turn the raw CSVs in results/ into the markdown tables used by RESULTS.md.

summarise.py            -> results/tables.md
"""

import csv
import re
from pathlib import Path

R = Path(__file__).resolve().parent / "results"


def rows(name: str) -> list[dict]:
    """Rows of results/<name> (empty if missing)."""
    p = R / name
    return list(csv.DictReader(open(p))) if p.exists() else []


def f(x: str | None, nd: int = 1) -> str:
    """Format a CSV number compactly."""
    if x in (None, ""):
        return "-"
    try:
        v = float(x)
    except ValueError:
        return x
    if v != 0 and (abs(v) >= 1e4 or abs(v) < 10**-nd):
        return f"{v:.2g}"
    return f"{v:.{nd}f}"


def layout(r: dict) -> str:
    """Short description of a display pipeline row."""
    dec = r["dec"].replace(" ", "")
    slab = r["slab"]
    sp = (
        "full"
        if dec == "(1,1,1)" and slab == "None"
        else (
            dec
            if slab == "None"
            else f"k<{slab.split(',')[0][1:]}:{dec} else {','.join(slab.split(',')[1:]).strip()[:-1]}"
        )
    )
    codec = (
        r["codec"].replace("(", "").replace(")", "").replace("'", "").replace(", ", "-")
    )
    pred = "" if r.get("pred", "none") == "none" else f"+{r['pred']}"
    tmp = "" if r["temporal"] == "none" else f" {r['temporal']}"
    return f"{r['fields']} u{r['bits']} D{f(r['D'], 0)} | {sp} | t/{r['tstride']} | {codec}{pred}{tmp}"


def display_tables(tag: str, csvname: str, out: list[str]) -> None:
    """Cost and quality tables for one display run."""
    rs = [r for r in rows(csvname) if r.get("ok") == "True"]
    if not rs:
        return
    rs.sort(key=lambda r: float(r["store_MB"]))
    out.append(f"\n#### Cost ({tag})\n")
    out.append(
        "| pipeline | fields bits D \\| spatial \\| time \\| codec | store MB (test) | ratio | prod GB "
        "| conv MB/s/core (excl/incl read) | conv RSS MB | replay vol ms 1t/8t | surf ms | frame MB decoded |"
    )
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in rs:
        out.append(
            f"| {r['pipeline']} | {layout(r)} | {f(r['store_MB'])} | {f(r['ratio'], 0)} | {f(r['prod_GB'])} "
            f"| {f(r['MBps_per_core_excl_read'], 0)}/{f(r['MBps_per_core_incl_read'], 0)} "
            f"| {f(r['conv_peak_rss_MB'], 0)} | {f(r.get('replay_vol_1t_ms_min'))}/{f(r.get('replay_vol_8t_ms_min'))} "
            f"| {f(r.get('replay_surf_1t_ms_min'), 2)} | {f(r.get('frame_decoded_vol_MB'), 2)} |"
        )
    out.append(
        f"\n#### Quality ({tag}); colour-level errors, p99 / p99.9 (all visible nodes) and p99.9 away from "
        "zero crossings (env)\n"
    )
    out.append(
        "| pipeline | vol hmag r1 p99/p999 | env p999 | vol hmag r100 p99/p999 | env p999 | vol up r1 p99/p999 "
        "| env p999 | vol up r100 env p999 | surf hmag r1 p999 | surf hmag r100 p999 | surf up r1 env p999 "
        "| flicker p999 (hmag/up) | spurious r100 (hmag/up) | series err med/max |"
    )
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rs:
        out.append(
            f"| {r['pipeline']} | {f(r['vol_hmag_r1_p99'])}/{f(r['vol_hmag_r1_p999'])} | {f(r.get('vol_hmag_r1_env_p999'))} "
            f"| {f(r['vol_hmag_r100_p99'])}/{f(r['vol_hmag_r100_p999'])} | {f(r.get('vol_hmag_r100_env_p999'))} "
            f"| {f(r['vol_up_r1_p99'])}/{f(r['vol_up_r1_p999'])} | {f(r.get('vol_up_r1_env_p999'))} "
            f"| {f(r.get('vol_up_r100_env_p999'))} | {f(r.get('surf_hmag_r1_p999'))} | {f(r.get('surf_hmag_r100_p999'))} "
            f"| {f(r.get('surf_up_r1_env_p999'))} | {f(r.get('vol_hmag_r1_flick_p999'))}/{f(r.get('vol_up_r1_flick_p999'))} "
            f"| {f(r.get('vol_hmag_r100_spur'), 3)}/{f(r.get('vol_up_r100_spur'), 3)} "
            f"| {f(r['ser_err_rel_med'], 3)}/{f(r['ser_err_rel_max'], 2)} |"
        )


def main() -> None:
    """Write results/tables.md."""
    out = ["# Generated tables (summarise.py)"]
    for tag, name in (
        ("real data", "display_real_frontier.csv"),
        ("real data, second round", "display_r2_custom.csv"),
        ("RCH Fiordland/Wanaka case, shortlisted presets", "display_rch_custom.csv"),
        ("synthetic hf", "display_hf_stress.csv"),
        ("synthetic hf + noise", "display_hfn_stress.csv"),
    ):
        display_tables(tag, name, out)
    for p in sorted(R.glob("display_tr_*_custom.csv")):
        display_tables(f"real, built from transient {p.stem[11:-7]}", p.name, out)
    v = rows("video.csv")
    if v:
        out.append("\n#### Video codecs (real data, u8 D4 codes)\n")
        out.append(
            "| stack | encoder | bytes | ratio vs f32 | enc CPU s | dec ms/frame 1t | code err p99/max "
            "| level err r1 p99/p999 | r100 p99/p999 |"
        )
        out.append("|---|---|---|---|---|---|---|---|---|")
        for r in v:
            out.append(
                f"| {r['stack']} | {r['encoder']} | {f(r['bytes'], 0)} | {f(r['ratio_vs_f32'], 0)} "
                f"| {f(r.get('enc_cpu_s'))} | {f(r.get('dec_cpu_ms_per_frame_1t'), 2)} "
                f"| {f(r.get('code_err_p99'), 0)}/{f(r.get('code_err_max'), 0)} "
                f"| {f(r.get('lv_r1_p99'))}/{f(r.get('lv_r1_p999'))} | {f(r.get('lv_r100_p99'))}/{f(r.get('lv_r100_p999'))} |"
            )
    t = rows("transient.csv")
    if t:
        out.append("\n#### SW4-side transient (.ssi) files\n")
        out.append(
            "| op | file | tol m/s | tol / hmag_p99.9 | size MB | ratio | MB/s per core |"
        )
        out.append("|---|---|---|---|---|---|---|")
        for r in t:
            out.append(
                f"| {r['op']} | {r['file']} | {f(r.get('tol_ms'))} | {f(r.get('tol_rel_vref'), 5)} "
                f"| {f(r['size_MB'])} | {f(r.get('ratio'))} | {f(r['MBps_per_core'], 0)} |"
            )
    c = rows("real_codec.csv")
    logged = [
        m.groups()
        for name in ("log_real_codec.txt", "log_real_deadband.txt")
        if (R / name).exists()
        for m in re.finditer(
            r"^\[(\S+)\] ok=True ratio=(\S+) hmag_lv_p999=(\S+)",
            (R / name).read_text(),
            re.MULTILINE,
        )
    ]
    if not c and logged:
        out.append(
            "\n#### Float codecs on the physical field (real data, f32 x,y,z, (1,32,32,32) chunks; "
            "from the run logs, the CSV of this run was lost)\n"
        )
        out.append(
            "| config | ratio vs f32 | hmag level err p99.9 (2-decade display) |"
        )
        out.append("|---|---|---|")
        for cfg, ratio, lv in sorted(logged, key=lambda g: -float(g[1])):
            out.append(f"| {cfg} | {f(ratio)} | {f(lv, 2)} |")
    if c:
        out.append(
            "\n#### Float codecs on the physical field (real data, f32 x,y,z, (1,32,32,32) chunks)\n"
        )
        out.append(
            "| config | ratio | bits/value | encode MB/s | max err m/s | hmag lv p999 (2-dec display) "
            "| peak err p999 | series FAS err |"
        )
        out.append("|---|---|---|---|---|---|---|---|")
        for r in sorted(c, key=lambda r: -float(r.get("ratio_vs_f32xyz") or 0)):
            out.append(
                f"| {r['config']} | {f(r.get('ratio_vs_f32xyz'))} | {f(r.get('bits_per_value'), 2)} "
                f"| {f(r.get('encode_MBps'), 0)} | {f(r.get('maxabs_ms'), 6)} | {f(r.get('hmag_lv_p999'), 2)} "
                f"| {f(r.get('peak_err_rel_p999'), 4)} | {f(r.get('ser_fas_rel_max'), 4)} |"
            )
    ix = rows("index.csv")
    if ix:
        out.append(
            "\n#### Chunk index at production chunk counts (one component dataset)\n"
        )
        out.append(
            "| libver | shape | chunks | n chunks | chunks/frame | fill s | open ms | libhdf5 frame read s "
            "| by_coord us/lookup | chunk_iter s | offset-table row ms | index B/chunk |"
        )
        out.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        seen = {}
        for r in ix:
            seen.setdefault((r["libver"], r["shape"], r["chunks"]), []).append(r)
        for (lv, sh, ch), rr in seen.items():

            def mn(k: str, rr: list = rr) -> float:
                vals = [float(x[k]) for x in rr if x[k] not in ("", "nan")]
                return min(vals) if vals else float("nan")

            out.append(
                f"| {lv} | {sh} | {ch} | {rr[0]['n_chunks']} | {rr[0]['chunks_per_frame']} | {f(rr[0]['fill_s'])} "
                f"| {f(mn('open_s') * 1e3, 2)} | {f(mn('first_frame_s'), 2)} | {f(mn('lookup_us'), 0)} "
                f"| {f(mn('iter_s'))} | {f(mn('table_frame_s') * 1e3, 1)} | {f(rr[0]['bytes_per_chunk_overhead'])} |"
            )
    (R / "tables.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
