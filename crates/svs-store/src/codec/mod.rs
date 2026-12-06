//! Chunk codecs of the raw read path: every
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
//! chunks never matters and a reader undoes only the prefix of the chunk it needs.
//!
//! With `code_step` S > 1 the predictor's input was bin indices; [`code_table`] maps them
//! back to codes.
//!
//! HDF5 stores edge chunks whole: a decoded chunk always has the full chunk shape, and the
//! positions beyond the dataset extent are clipped by the caller.
//!
//! An unknown stage is an error, never a guess.

use crate::{Result, StoreError};

/// The entropy coder every codec ends in.
pub(crate) const ENTROPY: &str = "zstd";
/// Stage names, as `format.CODEC_STAGES`.
pub(crate) const STAGES: [&str; 4] = ["kdiff", "idiff", "jdiff", "lorenzo2"];
/// Most predictor stages a codec may have.
pub(crate) const MAX_STAGES: usize = 8;

/// One predictor stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Stage {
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
pub(crate) struct Codec {
    stages: [Stage; MAX_STAGES],
    len: usize,
}

impl Codec {
    /// Parses a `codec` attribute value.
    pub(crate) fn parse(name: &str) -> Result<Codec> {
        let bad = |why: String| {
            StoreError::other(format!(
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
        let mut codec = Codec { stages: [Stage::Kdiff; MAX_STAGES], len: 0 };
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
    pub(crate) fn stages(&self) -> &[Stage] {
        &self.stages[..self.len]
    }

    /// Per axis (i, j, k), whether a stage differences along it: a reader must then undo
    /// from the chunk's first index on that axis.
    pub(crate) fn axes(&self) -> [bool; 3] {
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
    pub(crate) fn undo(&self, buf: &mut [u8], chunk: [usize; 3], lo: [usize; 3], hi: [usize; 3]) {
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
pub(crate) fn code_table(step: i64) -> Result<Option<Box<[u8; 256]>>> {
    if step == 1 {
        return Ok(None);
    }
    if step != 3 {
        return Err(StoreError::other(format!("code_step {step} is not 1 or 3")));
    }
    let s = step as usize;
    let mut t = Box::new([0u8; 256]);
    for (n, v) in t.iter_mut().enumerate().skip(1) {
        *v = (s * n - (s - 1) / 2).min(255) as u8;
    }
    Ok(Some(t))
}

/// A reusable zstd decompression context (one per worker thread).
pub(crate) struct Decoder {
    ctx: zstd::bulk::Decompressor<'static>,
    buf: Vec<u8>,
}

impl Decoder {
    /// A new context.
    pub(crate) fn new() -> Result<Decoder> {
        let ctx = zstd::bulk::Decompressor::new()
            .map_err(|e| StoreError::other(format!("decode failed: zstd context: {e}")))?;
        Ok(Decoder { ctx, buf: Vec::new() })
    }

    /// Decompresses one stored chunk, which must decode to exactly `len` bytes; returns the
    /// decoded bytes (still predicted, see [`Codec::undo`]).
    pub(crate) fn decompress(&mut self, src: &[u8], len: usize) -> Result<&mut [u8]> {
        self.buf.clear();
        // One spare byte so an over-long frame is detected rather than truncated.
        self.buf.reserve(len + 1);
        let n = self
            .ctx
            .decompress_to_buffer(src, &mut self.buf)
            .map_err(|e| StoreError::other(format!("decode failed: zstd: {e}")))?;
        if n != len {
            return Err(StoreError::other(format!(
                "decode failed: chunk decoded to {n} bytes, expected {len}"
            )));
        }
        Ok(&mut self.buf[..len])
    }
}

/// Undoes the k difference of one chunk row in place (wrapping cumulative sum).
#[inline]
pub(crate) fn undo_kdiff(row: &mut [u8]) {
    let mut acc = 0u8;
    for b in row {
        acc = acc.wrapping_add(*b);
        *b = acc;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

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
    fn codec_names_parse() {
        // The fixture stores' codecs are checked by the schema test.
        for name in ["idiff+jdiff+zstd", "kdiff+idiff+zstd", "lorenzo2+zstd"] {
            Codec::parse(name).unwrap();
        }
        assert_eq!(Codec::parse("idiff+jdiff+zstd").unwrap().axes(), [true, true, false]);
        for bad in ["lz4", "idiff", "idiff+jdif+zstd", "zstd+idiff", "", "idiff++zstd"] {
            assert!(matches!(Codec::parse(bad), Err(StoreError::Other(_))), "{bad}");
        }
        // At most MAX_STAGES = 8 stages.
        let stages = |n: usize| ["idiff"; 9][..n].join("+") + "+zstd";
        assert_eq!(Codec::parse(&stages(8)).unwrap().stages().len(), 8);
        assert!(Codec::parse(&stages(9)).is_err());
        // `code_step`: 1 is the identity, 3 the only binned step.
        assert!(code_table(1).unwrap().is_none());
        for bad in [-3, 0, 2, 4, 5, 7] {
            assert!(matches!(code_table(bad), Err(StoreError::Other(_))), "{bad}");
        }
    }

    /// A chunk shape, a stage list, codes, and a box `[lo, hi)` with lo = 0 on every
    /// predicted axis (each axis whole half the time, so the whole-row paths run with
    /// partial ranges on the other axes).
    #[allow(clippy::type_complexity)]
    fn chunk_codec_box()
    -> impl Strategy<Value = ([usize; 3], Codec, Vec<u8>, [usize; 3], [usize; 3])> {
        let stages = prop::collection::vec(prop::sample::select(STAGES.to_vec()), 0..=4);
        ([1..=9usize, 1..=9usize, 1..=9usize], stages)
            .prop_flat_map(|(c, stages)| {
                let mut name = stages.join("+");
                name.push_str(if stages.is_empty() { "zstd" } else { "+zstd" });
                let codec = Codec::parse(&name).unwrap();
                let ax = codec.axes();
                let range = move |a: usize| {
                    let n = c[a];
                    let lo = if ax[a] { Just(0).boxed() } else { (0..n).boxed() };
                    prop_oneof![Just((0, n)), lo.prop_flat_map(move |lo| (Just(lo), lo + 1..=n))]
                };
                let codes = prop::collection::vec(any::<u8>(), c.iter().product::<usize>());
                (Just(c), Just(codec), codes, range(0), range(1), range(2))
            })
            .prop_map(|(c, codec, codes, r0, r1, r2)| {
                (c, codec, codes, [r0.0, r1.0, r2.0], [r0.1, r1.1, r2.1])
            })
    }

    proptest! {
        #![proptest_config(ProptestConfig {
            cases: 256,
            failure_persistence: None,
            ..ProptestConfig::default()
        })]

        /// `undo` inverts the writer's prediction on the box, for any chunk shape (edge
        /// chunks too: the box may stop short of the chunk on any axis) and stage list;
        /// the `code_step` 3 table maps each writer bin back to a code of that bin, is
        /// monotone and keeps 0 and 255.
        #[test]
        fn codec_undo_matches_reference((c, codec, codes, lo, hi) in chunk_codec_box(), q in any::<u8>()) {
            let mut buf = predict(&codes, c, &codec);
            codec.undo(&mut buf, c, lo, hi);
            for i in lo[0]..hi[0] {
                for j in lo[1]..hi[1] {
                    for k in lo[2]..hi[2] {
                        let n = (i * c[1] + j) * c[2] + k;
                        prop_assert_eq!(buf[n], codes[n], "{:?} at {} {} {}", codec.stages(), i, j, k);
                    }
                }
            }
            let t = code_table(3).unwrap().unwrap();
            // The writer's bin of a code (`format.code_bins`).
            let bin = |q: u8| if q == 0 { 0 } else { 1 + (usize::from(q) - 1) / 3 };
            prop_assert!(t[bin(q)].abs_diff(q) <= 1, "{} -> bin {} -> {}", q, bin(q), t[bin(q)]);
            prop_assert!(t[usize::from(q)] <= t[usize::from(q).saturating_add(1).min(255)]);
            prop_assert_eq!((t[0], t[255]), (0, 255));
        }
    }
}
