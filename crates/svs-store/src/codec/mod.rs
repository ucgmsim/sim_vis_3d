//! Chunk codecs of the raw read path (§4.3.2 as revised by §23.3, §26, §29, §34): every
//! coded dataset names its byte pipeline in its `codec` attribute, a `+`-separated list of
//! predictor stages ending in `zstd`, parsed the same way as `format.parse_codec`:
//!
//! * `kdiff`, `idiff`, `jdiff`: inside each chunk, the byte at chunk-local index n > 0
//!   along k, i or j is `c[n] − c[n−1] mod 256`, at n = 0 the value itself;
//! * `lorenzo2`: the 2-D Lorenzo predictor in (i, j), the same bytes as `idiff` then
//!   `jdiff`.
//!
//! The writer applies the stages in the listed order; [`Codec::undo`] undoes them in
//! reverse with wrapping cumulative sums. Every stage is causal (a value depends only on
//! chunk-local positions at or before it on each axis), so HDF5's zero padding of edge
//! chunks never matters and a reader undoes only the prefix of the chunk it needs. The
//! legacy codecs are `kdiff+zstd` (datasets with k) and `zstd` (surfaces).
//!
//! With `code_step` S > 1 the predictor's input was bin indices; [`code_table`] maps them
//! back to codes.
//!
//! HDF5 stores edge chunks whole: a decoded chunk always has the full chunk shape, and the
//! positions beyond the dataset extent are clipped by the caller.
//!
//! Owner: WP-R2 (WP-R2b may add codecs; an unknown stage is an error, never a guess).

use crate::{Result, StoreError};

/// Value of the `codec` attribute for the legacy k-difference + zstd pipeline.
pub const KDIFF_ZSTD: &str = "kdiff+zstd";
/// Value of the `codec` attribute for plain zstd.
pub const ZSTD: &str = "zstd";
/// The entropy coder every codec ends in.
pub const ENTROPY: &str = "zstd";
/// Stage names, as `format.CODEC_STAGES`.
pub const STAGES: [&str; 4] = ["kdiff", "idiff", "jdiff", "lorenzo2"];
/// Most predictor stages a codec may have.
pub const MAX_STAGES: usize = 8;

/// `predictor` attribute of the legacy k-difference codec.
pub const PREDICTOR_K_DIFFERENCE: &str = "k_difference";
/// `predictor` attribute of plain zstd.
pub const PREDICTOR_NONE: &str = "none";
/// `predictor` attribute of every other codec.
pub const PREDICTOR_CODEC: &str = "codec";

/// One predictor stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    /// Wrapping difference along k.
    Kdiff,
    /// Wrapping difference along i.
    Idiff,
    /// Wrapping difference along j.
    Jdiff,
    /// 2-D Lorenzo in (i, j) (`idiff` then `jdiff`).
    Lorenzo2,
}

/// A coded dataset's byte pipeline: up to [`MAX_STAGES`] stages, then zstd.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Codec {
    stages: [Stage; MAX_STAGES],
    len: usize,
}

impl Codec {
    /// The legacy `kdiff+zstd`.
    pub const KDIFF_ZSTD: Codec = Codec { stages: [Stage::Kdiff; MAX_STAGES], len: 1 };
    /// Plain `zstd`.
    pub const ZSTD: Codec = Codec { stages: [Stage::Kdiff; MAX_STAGES], len: 0 };

    /// Parses a `codec` attribute value.
    pub fn parse(name: &str) -> Result<Codec> {
        let bad = |why: String| {
            StoreError::Invalid(format!(
                "unknown codec {name:?}: {why} (this reader knows the stages {STAGES:?} \
                 before {ENTROPY:?})"
            ))
        };
        let mut parts: Vec<&str> = name.split('+').collect();
        if parts.pop() != Some(ENTROPY) {
            return Err(bad(format!("does not end in {ENTROPY:?}")));
        }
        if parts.len() > MAX_STAGES {
            return Err(bad(format!("more than {MAX_STAGES} stages")));
        }
        let mut codec = Codec::ZSTD;
        for part in parts {
            codec.stages[codec.len] = match part {
                "kdiff" => Stage::Kdiff,
                "idiff" => Stage::Idiff,
                "jdiff" => Stage::Jdiff,
                "lorenzo2" => Stage::Lorenzo2,
                other => return Err(bad(format!("unknown stage {other:?}"))),
            };
            codec.len += 1;
        }
        Ok(codec)
    }

    /// The stages in writer order.
    pub fn stages(&self) -> &[Stage] {
        &self.stages[..self.len]
    }

    /// The `predictor` attribute this codec must come with.
    pub fn predictor(&self) -> &'static str {
        match self.stages() {
            [] => PREDICTOR_NONE,
            [Stage::Kdiff] => PREDICTOR_K_DIFFERENCE,
            _ => PREDICTOR_CODEC,
        }
    }

    /// Whether a stage needs a k axis.
    pub fn needs_k(&self) -> bool {
        self.stages().contains(&Stage::Kdiff)
    }

    /// Whether the stored bytes are k-differenced (legacy name, kept for callers).
    pub fn k_difference(&self) -> bool {
        self.needs_k()
    }

    /// Per axis (i, j, k), whether a stage differences along it: a reader must then undo
    /// from the chunk's first index on that axis.
    pub fn axes(&self) -> [bool; 3] {
        let mut a = [false; 3];
        for s in self.stages() {
            match s {
                Stage::Idiff => a[0] = true,
                Stage::Jdiff => a[1] = true,
                Stage::Kdiff => a[2] = true,
                Stage::Lorenzo2 => {
                    a[0] = true;
                    a[1] = true;
                }
            }
        }
        a
    }

    /// Undoes every stage, in reverse, in place, on the box `[lo, hi)` of one decoded
    /// chunk `buf` (`[i][j][k]` of extents `chunk`). `lo` must be 0 on every axis of
    /// [`Codec::axes`]; values outside the box are left as they are (meaningless).
    pub fn undo(&self, buf: &mut [u8], chunk: [usize; 3], lo: [usize; 3], hi: [usize; 3]) {
        debug_assert_eq!(buf.len(), chunk.iter().product::<usize>());
        debug_assert!((0..3).all(|a| lo[a] <= hi[a] && hi[a] <= chunk[a]));
        if (0..3).any(|a| lo[a] >= hi[a]) {
            return;
        }
        for s in self.stages().iter().rev() {
            match s {
                Stage::Kdiff => undo_k(buf, chunk, lo, hi),
                Stage::Jdiff => undo_j(buf, chunk, lo, hi),
                Stage::Idiff => undo_i(buf, chunk, lo, hi),
                Stage::Lorenzo2 => {
                    undo_j(buf, chunk, lo, hi);
                    undo_i(buf, chunk, lo, hi);
                }
            }
        }
    }
}

/// `dst[n] += src[n]` (wrapping) over two equal-length slices: a plain zipped loop the
/// compiler vectorises, with no per-element bounds checks.
#[inline]
fn add_into(dst: &mut [u8], src: &[u8]) {
    for (d, s) in dst.iter_mut().zip(src) {
        *d = d.wrapping_add(*s);
    }
}

/// Undoes a difference along k: a cumulative sum of each k row's prefix `[0, hi[2])`.
fn undo_k(buf: &mut [u8], c: [usize; 3], lo: [usize; 3], hi: [usize; 3]) {
    for i in lo[0]..hi[0] {
        for j in lo[1]..hi[1] {
            let start = (i * c[1] + j) * c[2];
            undo_kdiff(&mut buf[start..start + hi[2]]);
        }
    }
}

/// Undoes a difference along j: row j += row j − 1, over k in `[lo[2], hi[2])`.
fn undo_j(buf: &mut [u8], c: [usize; 3], lo: [usize; 3], hi: [usize; 3]) {
    let (k0, k1) = (lo[2], hi[2]);
    for i in lo[0]..hi[0] {
        let plane = &mut buf[i * c[1] * c[2]..(i + 1) * c[1] * c[2]];
        for j in 1..hi[1] {
            let (prev, cur) = plane.split_at_mut(j * c[2]);
            add_into(&mut cur[k0..k1], &prev[(j - 1) * c[2] + k0..(j - 1) * c[2] + k1]);
        }
    }
}

/// Undoes a difference along i: plane i += plane i − 1, over (j, k) in the box. With the
/// whole (j, k) plane in the box this is one contiguous add per plane.
fn undo_i(buf: &mut [u8], c: [usize; 3], lo: [usize; 3], hi: [usize; 3]) {
    let plane = c[1] * c[2];
    let whole_rows = lo[2] == 0 && hi[2] == c[2];
    for i in 1..hi[0] {
        let (prev, cur) = buf.split_at_mut(i * plane);
        let prev = &prev[(i - 1) * plane..];
        if whole_rows {
            let (a, b) = (lo[1] * c[2], hi[1] * c[2]);
            add_into(&mut cur[a..b], &prev[a..b]);
        } else {
            for j in lo[1]..hi[1] {
                let (a, b) = (j * c[2] + lo[2], j * c[2] + hi[2]);
                add_into(&mut cur[a..b], &prev[a..b]);
            }
        }
    }
}

/// The 256-entry bin-index-to-code table of a `code_step` (`format.code_table`): 0 for
/// index 0, else `min(S·idx − (S − 1)/2, 255)`. `None` for step 1 (identity).
pub fn code_table(step: i64) -> Result<Option<Box<[u8; 256]>>> {
    if step == 1 {
        return Ok(None);
    }
    if !matches!(step, 3 | 5) {
        return Err(StoreError::Invalid(format!("code_step {step} is not 1, 3 or 5")));
    }
    let s = step as usize;
    let mut t = Box::new([0u8; 256]);
    for (n, v) in t.iter_mut().enumerate().skip(1) {
        *v = (s * n - (s - 1) / 2).min(255) as u8;
    }
    Ok(Some(t))
}

/// A reusable zstd decompression context (one per worker thread).
pub struct Decoder {
    ctx: zstd::bulk::Decompressor<'static>,
    buf: Vec<u8>,
}

impl Decoder {
    /// A new context.
    pub fn new() -> Result<Decoder> {
        let ctx = zstd::bulk::Decompressor::new()
            .map_err(|e| StoreError::Decode(format!("zstd context: {e}")))?;
        Ok(Decoder { ctx, buf: Vec::new() })
    }

    /// Decompresses one stored chunk, which must decode to exactly `len` bytes; returns the
    /// decoded bytes (still predicted, see [`Codec::undo`]).
    pub fn decompress(&mut self, src: &[u8], len: usize) -> Result<&mut [u8]> {
        self.buf.clear();
        // One spare byte so an over-long frame is detected rather than truncated.
        self.buf.reserve(len + 1);
        let n = self
            .ctx
            .decompress_to_buffer(src, &mut self.buf)
            .map_err(|e| StoreError::Decode(format!("zstd: {e}")))?;
        if n != len {
            return Err(StoreError::Decode(format!("chunk decoded to {n} bytes, expected {len}")));
        }
        Ok(&mut self.buf[..len])
    }
}

/// Undoes the k difference of one chunk row in place (wrapping cumulative sum).
#[inline]
pub fn undo_kdiff(row: &mut [u8]) {
    let mut acc = 0u8;
    for b in row {
        acc = acc.wrapping_add(*b);
        *b = acc;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The writer side, for tests: stages in order, per chunk of `c` (one chunk here).
    fn predict(codes: &[u8], c: [usize; 3], codec: &Codec) -> Vec<u8> {
        let at = |i: usize, j: usize, k: usize| (i * c[1] + j) * c[2] + k;
        let mut v = codes.to_vec();
        let diff = |v: &mut Vec<u8>, axis: usize| {
            let src = v.clone();
            for i in 0..c[0] {
                for j in 0..c[1] {
                    for k in 0..c[2] {
                        let n = [i, j, k];
                        if n[axis] > 0 {
                            let mut p = n;
                            p[axis] -= 1;
                            v[at(i, j, k)] =
                                src[at(i, j, k)].wrapping_sub(src[at(p[0], p[1], p[2])]);
                        }
                    }
                }
            }
        };
        for s in codec.stages() {
            match s {
                Stage::Idiff => diff(&mut v, 0),
                Stage::Jdiff => diff(&mut v, 1),
                Stage::Kdiff => diff(&mut v, 2),
                Stage::Lorenzo2 => {
                    diff(&mut v, 0);
                    diff(&mut v, 1);
                }
            }
        }
        v
    }

    #[test]
    fn codec_names_match_schema() {
        // A new stage in the schema must fail here until this reader learns it.
        let mut ours = STAGES.to_vec();
        let mut schema = svs_schema::enums::CODEC_STAGES.to_vec();
        ours.sort_unstable();
        schema.sort_unstable();
        assert_eq!(ours, schema);
        for name in svs_schema::enums::CODECS {
            Codec::parse(name).unwrap();
        }
        assert_eq!(Codec::parse(KDIFF_ZSTD).unwrap(), Codec::KDIFF_ZSTD);
        assert_eq!(Codec::parse(ZSTD).unwrap(), Codec::ZSTD);
        assert_eq!(Codec::parse(KDIFF_ZSTD).unwrap().predictor(), PREDICTOR_K_DIFFERENCE);
        assert_eq!(Codec::parse(ZSTD).unwrap().predictor(), PREDICTOR_NONE);
        assert_eq!(Codec::parse("lorenzo2+zstd").unwrap().predictor(), PREDICTOR_CODEC);
        assert_eq!(Codec::parse("idiff+jdiff+zstd").unwrap().axes(), [true, true, false]);
        for bad in ["lz4", "idiff", "idiff+jdif+zstd", "zstd+idiff", "", "idiff++zstd"] {
            assert!(matches!(Codec::parse(bad), Err(StoreError::Invalid(_))), "{bad}");
        }
        let nine = ["idiff"; 9].join("+") + "+zstd";
        assert!(Codec::parse(&nine).is_err());
    }

    #[test]
    fn every_pipeline_undoes_on_whole_and_partial_boxes() {
        let c = [5, 6, 7];
        let codes: Vec<u8> = (0..210u32).map(|n| (n * 37 + n * n / 3) as u8).collect();
        for name in [
            "zstd",
            "kdiff+zstd",
            "idiff+zstd",
            "jdiff+zstd",
            "lorenzo2+zstd",
            "idiff+jdiff+zstd",
            "kdiff+idiff+zstd",
            "jdiff+kdiff+lorenzo2+zstd",
        ] {
            let codec = Codec::parse(name).unwrap();
            let stored = predict(&codes, c, &codec);
            let mut whole = stored.clone();
            codec.undo(&mut whole, c, [0; 3], c);
            assert_eq!(whole, codes, "{name}");
            // A partial box: prefix on the predicted axes, an interior range elsewhere.
            let ax = codec.axes();
            let lo: [usize; 3] = std::array::from_fn(|a| if ax[a] { 0 } else { 1 });
            let hi = [4, 5, 6];
            let mut part = stored.clone();
            codec.undo(&mut part, c, lo, hi);
            for i in lo[0]..hi[0] {
                for j in lo[1]..hi[1] {
                    for k in lo[2]..hi[2] {
                        let n = (i * c[1] + j) * c[2] + k;
                        assert_eq!(part[n], codes[n], "{name} at {i} {j} {k}");
                    }
                }
            }
        }
    }

    #[test]
    fn code_tables() {
        assert!(code_table(1).unwrap().is_none());
        let t3 = code_table(3).unwrap().unwrap();
        assert_eq!(&t3[..4], &[0, 2, 5, 8]);
        assert_eq!(t3[85], 254);
        assert_eq!(t3[255], 255);
        let t5 = code_table(5).unwrap().unwrap();
        assert_eq!(&t5[..3], &[0, 3, 8]);
        assert_eq!(t5[51], 253);
        for bad in [0, 2, 4, 7] {
            assert!(code_table(bad).is_err());
        }
    }

    #[test]
    fn kdiff_and_zstd_roundtrip() {
        let codes: Vec<u8> = (0..64u32).map(|n| (n * 37 % 256) as u8).collect();
        let mut diff = codes.clone();
        for k in (1..diff.len()).rev() {
            diff[k] = codes[k].wrapping_sub(codes[k - 1]);
        }
        let stored = zstd::bulk::compress(&diff, 3).unwrap();
        let mut d = Decoder::new().unwrap();
        let out = d.decompress(&stored, 64).unwrap();
        undo_kdiff(out);
        assert_eq!(out, &codes[..]);
        assert!(matches!(d.decompress(&stored, 63), Err(StoreError::Decode(_))));
        assert!(matches!(d.decompress(&stored, 65), Err(StoreError::Decode(_))));
        assert!(matches!(d.decompress(&stored[..10], 64), Err(StoreError::Decode(_))));
    }
}
