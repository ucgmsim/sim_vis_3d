//! Chunk codecs of the raw read path (§4.3.2 as revised by §23.3, §26, §29): every coded
//! dataset names its byte pipeline in its `codec` attribute. Format 2 has two:
//!
//! * `kdiff+zstd`: one zstd frame per chunk holding the codes after a wrapping u8
//!   difference along k inside the chunk (byte at chunk-local k > 0 is
//!   `c[k] − c[k−1] mod 256`, at k = 0 the code); undone by a wrapping cumulative sum.
//! * `zstd`: one zstd frame per chunk holding the codes as they are (surfaces).
//!
//! HDF5 stores edge chunks whole: a decoded chunk always has the full chunk shape, and the
//! positions beyond the dataset extent (zeros) are clipped by the caller.
//!
//! Owner: WP-R2 (WP-R2b may add codecs; an unknown `codec` string is an error, never a guess).

use crate::{Result, StoreError};

/// Value of the `codec` attribute for the k-difference + zstd pipeline.
pub const KDIFF_ZSTD: &str = "kdiff+zstd";
/// Value of the `codec` attribute for plain zstd.
pub const ZSTD: &str = "zstd";

/// A coded dataset's byte pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Codec {
    /// zstd, then a wrapping cumulative sum along the chunk's last (k) axis.
    KdiffZstd,
    /// zstd only.
    Zstd,
}

impl Codec {
    /// Parses a `codec` attribute value.
    pub fn parse(name: &str) -> Result<Codec> {
        match name {
            KDIFF_ZSTD => Ok(Codec::KdiffZstd),
            ZSTD => Ok(Codec::Zstd),
            other => Err(StoreError::Invalid(format!(
                "unknown codec {other:?} (this reader knows {:?})",
                svs_schema::enums::CODECS
            ))),
        }
    }

    /// Whether the stored bytes are k-differenced.
    pub fn k_difference(self) -> bool {
        matches!(self, Codec::KdiffZstd)
    }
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
    /// decoded bytes (still k-differenced for [`Codec::KdiffZstd`], see [`undo_kdiff`]).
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

    #[test]
    fn codec_names_match_schema() {
        // A new codec in the schema must fail here until this reader learns it.
        let mut ours = vec![KDIFF_ZSTD, ZSTD];
        let mut schema = svs_schema::enums::CODECS.to_vec();
        ours.sort_unstable();
        schema.sort_unstable();
        assert_eq!(ours, schema);
        assert_eq!(Codec::parse(KDIFF_ZSTD).unwrap(), Codec::KdiffZstd);
        assert!(matches!(Codec::parse("lz4"), Err(StoreError::Invalid(_))));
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
