"""Named configuration groups for the ablation (one factor at a time around a baseline).

BASE is DESIGN.md §4: f32 x,y,z in [t,i,j,k], (1,32,32,32) chunks (the production rule;
§4.3 found C=16 and C=32 equal), ZFP fixed accuracy 1e-3 * hmag_p99.9.
Tolerances are given relative to hmag_p99.9 (absolute = rel * hmag_p99.9).
"""

from __future__ import annotations

from svb_common import Config

# blosc1 shuffle codes
NOSH, SH, BSH = 0, 1, 2


def C(name: str, **kw: object) -> Config:  # noqa: N802 - terse constructor used ~100 times below
    """Build a Config named name."""
    return Config(name=name, **kw)


BASE = {"codec": ("zfp_acc", 1e-3), "chunks": "c32"}

G1_CODEC = [
    *[C(f"zfp_acc{t:g}", codec=("zfp_acc", t)) for t in (1e-2, 3e-3, 1e-3, 3e-4, 1e-4)],
    *[C(f"zfp_prec{p}", codec=("zfp_prec", p)) for p in (12, 16, 20)],
    *[C(f"zfp_rate{r}", codec=("zfp_rate", r)) for r in (4, 8, 12, 16)],
    C("zfp_rev", codec=("zfp_rev",)),
    *[C(f"sz3_abs{t:g}", codec=("sz3_abs", t)) for t in (1e-2, 3e-3, 1e-3, 3e-4)],
    # lossless on f32
    C("f32_gzip4", codec=("gzip", 4)),
    C("f32_zstd3", codec=("zstd", 3)),
    C("f32_lz4", codec=("lz4",)),
    C("f32_blosc_zstd5_bsh", codec=("blosc", "zstd", 5, BSH)),
    C("f32_blosc_zstd1_sh", codec=("blosc", "zstd", 1, SH)),
    C("f32_blosc_zstd9_bsh", codec=("blosc", "zstd", 9, BSH)),
    C("f32_blosc_lz4_5_sh", codec=("blosc", "lz4", 5, SH)),
    C("f32_blosc_lz4_5_bsh", codec=("blosc", "lz4", 5, BSH)),
    C("f32_blosc2_zstd5_bsh", codec=("blosc2", "zstd", 5, 2)),
    C("f32_bshuf_zstd", codec=("bshuf", "zstd")),
    # half floats, lossless coded
    C("f16_zstd3", transform="f16", codec=("zstd", 3)),
    C("f16_lz4", transform="f16", codec=("lz4",)),
    C("f16_blosc_zstd5_sh", transform="f16", codec=("blosc", "zstd", 5, SH)),
    C("f16_blosc_zstd5_bsh", transform="f16", codec=("blosc", "zstd", 5, BSH)),
    C("f16_blosc_lz4_5_bsh", transform="f16", codec=("blosc", "lz4", 5, BSH)),
    # quantised integers + lossless
    C("ai16_zstd3", transform="asinh_i16", codec=("zstd", 3)),
    C("ai16_lz4", transform="asinh_i16", codec=("lz4",)),
    C("ai16_blosc_zstd5_bsh", transform="asinh_i16", codec=("blosc", "zstd", 5, BSH)),
    C("ai16_blosc_zstd5_sh", transform="asinh_i16", codec=("blosc", "zstd", 5, SH)),
    C("ai16_blosc_lz4_5_bsh", transform="asinh_i16", codec=("blosc", "lz4", 5, BSH)),
    C("ai16_dk_zstd3", transform="asinh_i16", delta_k=True, codec=("zstd", 3)),
    C(
        "ai16_dk_blosc_zstd5_bsh",
        transform="asinh_i16",
        delta_k=True,
        codec=("blosc", "zstd", 5, BSH),
    ),
    C("li16_blosc_zstd5_bsh", transform="lin_i16", codec=("blosc", "zstd", 5, BSH)),
    C("li16_dk_zstd3", transform="lin_i16", delta_k=True, codec=("zstd", 3)),
    C("ai8_blosc_zstd5_bsh", transform="asinh_i8", codec=("blosc", "zstd", 5, BSH)),
    C("ai8_zstd3", transform="asinh_i8", codec=("zstd", 3)),
]
for c in G1_CODEC:
    c.chunks = "c32"

# A smaller codec set for the derived stress inputs
G1_STRESS_NAMES = [
    "zfp_acc3e-03",
    "zfp_acc0.001",
    "zfp_acc0.0003",
    "zfp_prec16",
    "zfp_rate8",
    "zfp_rev",
    "sz3_abs0.003",
    "sz3_abs0.001",
    "f32_blosc_zstd5_bsh",
    "f16_zstd3",
    "f16_blosc_zstd5_bsh",
    "ai16_blosc_zstd5_bsh",
    "ai16_dk_zstd3",
    "ai8_blosc_zstd5_bsh",
]

G2_QUANTITY = [
    C("q_hmag_zfp", quantity="hmag", **BASE),
    C("q_mag_zfp", quantity="mag", **BASE),
    C("q_hz_zfp", quantity="hz", **BASE),
    C(
        "q_hmag_f16_zstd3",
        quantity="hmag",
        transform="f16",
        codec=("zstd", 3),
        chunks="c32",
    ),
    C(
        "q_hmag_lu8_blosc_zstd5_bsh",
        quantity="hmag",
        transform="log_u8",
        codec=("blosc", "zstd", 5, BSH),
        chunks="c32",
    ),
    C(
        "q_hmag_lu8_zstd3",
        quantity="hmag",
        transform="log_u8",
        codec=("zstd", 3),
        chunks="c32",
    ),
    C(
        "q_hmag_lu16_blosc_zstd5_bsh",
        quantity="hmag",
        transform="log_u16",
        codec=("blosc", "zstd", 5, BSH),
        chunks="c32",
    ),
]

_CHUNKS = [
    "c16",
    "c64",
    "frame",
    "split:2,2,1",
    "split:4,4,1",
    "brick:64,64,8",
    "brick:32,32,8",
    "brick:256,256,8",
    "t4c32",
    "t8c32",
    "t16c32",
    "tall:8,8,8",
]
G3_CHUNKS = [
    C(
        f"ch_{s.replace(':', '').replace(',', 'x')}_zfp",
        codec=("zfp_acc", 1e-3),
        chunks=s,
    )
    for s in _CHUNKS
]
G3_CHUNKS += [
    C(
        f"ch_{s.replace(':', '').replace(',', 'x')}_sz3",
        codec=("sz3_abs", 1e-3),
        chunks=s,
    )
    for s in ["c16", "c64", "frame", "split:2,2,1", "brick:64,64,8", "t8c32"]
]
G3_CHUNKS += [
    C(
        f"ch_{s.replace(':', '').replace(',', 'x')}_f16zstd",
        transform="f16",
        codec=("zstd", 3),
        chunks=s,
    )
    for s in ["c16", "c64", "frame", "split:2,2,1", "brick:64,64,8"]
]
G3_CHUNKS += [
    C(
        f"ch_{s.replace(':', '').replace(',', 'x')}_ai16",
        transform="asinh_i16",
        codec=("blosc", "zstd", 5, BSH),
        chunks=s,
    )
    for s in ["c16", "c64", "frame", "split:2,2,1", "brick:64,64,8"]
]

G4_ORDER = [
    C("ord_tkij_zfp", order="tkij", **BASE),
    C(
        "ord_tkij_f16zstd",
        order="tkij",
        transform="f16",
        codec=("zstd", 3),
        chunks="c32",
    ),
    C("il_zfp", interleave=True, **BASE),
    C(
        "il_f16_zstd3",
        interleave=True,
        transform="f16",
        codec=("zstd", 3),
        chunks="c32",
    ),
    C(
        "il_f16_blosc_zstd5_sh",
        interleave=True,
        transform="f16",
        codec=("blosc", "zstd", 5, SH),
        chunks="c32",
    ),
    C(
        "il_ai16_blosc_zstd5_bsh",
        interleave=True,
        transform="asinh_i16",
        codec=("blosc", "zstd", 5, BSH),
        chunks="c32",
    ),
]

G6_TEMPORAL = [
    C("key10_zfp", temporal="key10", **BASE),
    C("key10_sz3", temporal="key10", codec=("sz3_abs", 1e-3), chunks="c32"),
    C(
        "key10_f16_zstd3",
        temporal="key10",
        transform="f16",
        codec=("zstd", 3),
        chunks="c32",
    ),
    C(
        "key10_ai16_blosc_zstd5_bsh",
        temporal="key10",
        transform="asinh_i16",
        codec=("blosc", "zstd", 5, BSH),
        chunks="c32",
    ),
    C(
        "key10_ai16_zstd3",
        temporal="key10",
        transform="asinh_i16",
        codec=("zstd", 3),
        chunks="c32",
    ),
]

G7_DEADBAND = [
    C(f"db{d:g}_{n}", deadband=d, **kw)
    for d in (0.5, 1.0)
    for n, kw in (
        ("zfp", BASE),
        ("sz3", {"codec": ("sz3_abs", 1e-3), "chunks": "c32"}),
        ("f16_zstd3", {"transform": "f16", "codec": ("zstd", 3), "chunks": "c32"}),
        (
            "ai16_blosc_zstd5_bsh",
            {
                "transform": "asinh_i16",
                "codec": ("blosc", "zstd", 5, BSH),
                "chunks": "c32",
            },
        ),
    )
]

GROUPS = {
    "codec": G1_CODEC,
    "quantity": G2_QUANTITY,
    "chunks": G3_CHUNKS,
    "order": G4_ORDER,
    "temporal": G6_TEMPORAL,
    "deadband": G7_DEADBAND,
}


def all_configs() -> dict[str, tuple[str, Config]]:
    """Map config name -> (group name, Config) over every group."""
    out = {}
    for g, lst in GROUPS.items():
        for c in lst:
            out[c.name] = (g, c)
    return out


# Pyramid (factor 5): L0 + 3 levels; L1 in 4 bricks, L2/L3 one chunk per frame
_PYR = {"levels": 4, "level_chunks": {"1": "split:2,2,1", "2": "frame", "3": "frame"}}
G5_PYRAMID = [
    C("pyr_mean_zfp", pyramid="mean", **BASE, **_PYR),
    C("pyr_dec_zfp", pyramid="decimate", **BASE, **_PYR),
    C(
        "pyr_mean_f16_zstd3",
        pyramid="mean",
        transform="f16",
        codec=("zstd", 3),
        chunks="c32",
        **_PYR,
    ),
    C("pyr_mean_sz3", pyramid="mean", codec=("sz3_abs", 1e-3), chunks="c32", **_PYR),
]

# Scaling on the large mirror-tiled grids (no error pass)
G_SCALE = [
    C("sc_zfp_c32", **BASE),
    C("sc_zfp_c64", codec=("zfp_acc", 1e-3), chunks="c64"),
    C("sc_zfp_b64x64x8", codec=("zfp_acc", 1e-3), chunks="brick:64,64,8"),
    C("sc_zfp_b128x128x16", codec=("zfp_acc", 1e-3), chunks="brick:128,128,16"),
    C("sc_zfp_b128x128x100", codec=("zfp_acc", 1e-3), chunks="brick:128,128,100"),
    C("sc_zfp_frame", codec=("zfp_acc", 1e-3), chunks="frame"),
    C("sc_sz3_c64", codec=("sz3_abs", 1e-3), chunks="c64"),
    C("sc_sz3_b128x128x16", codec=("sz3_abs", 1e-3), chunks="brick:128,128,16"),
    C("sc_f16zstd_c64", transform="f16", codec=("zstd", 3), chunks="c64"),
    C(
        "sc_f16zstd_b128x128x16",
        transform="f16",
        codec=("zstd", 3),
        chunks="brick:128,128,16",
    ),
    C(
        "sc_f16lz4_b128x128x16",
        transform="f16",
        codec=("lz4",),
        chunks="brick:128,128,16",
    ),
    C(
        "sc_ai16zstd_b128x128x16",
        transform="asinh_i16",
        codec=("zstd", 3),
        chunks="brick:128,128,16",
    ),
]
GROUPS["pyramid"] = G5_PYRAMID
GROUPS["scale"] = G_SCALE
