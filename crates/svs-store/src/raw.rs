//! The hot path of [`crate::Hdf5Store`]: a coded dataset's chunk table, located once at
//! open, and region reads that touch only the chunks intersecting the region, read
//! straight from the memory-mapped file and decoded on rayon. No libhdf5 here.

use crate::codec::{Codec, Decoder};
use crate::{Companding, Result, StoreError};
use rayon::prelude::*;
use std::sync::atomic::{AtomicU64, Ordering};

/// Cumulative I/O of a store's raw reads (since open or the last reset).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct IoStats {
    /// Chunks read and decoded.
    pub chunks: u64,
    /// Stored (compressed) bytes read from the file.
    pub bytes: u64,
    /// Values decompressed (full chunk volumes, padding included).
    pub values: u64,
}

/// Atomic [`IoStats`].
#[derive(Debug, Default)]
pub(crate) struct Counters {
    chunks: AtomicU64,
    bytes: AtomicU64,
    values: AtomicU64,
}

impl Counters {
    pub(crate) fn snapshot(&self) -> IoStats {
        IoStats {
            chunks: self.chunks.load(Ordering::Relaxed),
            bytes: self.bytes.load(Ordering::Relaxed),
            values: self.values.load(Ordering::Relaxed),
        }
    }

    pub(crate) fn reset(&self) {
        self.chunks.store(0, Ordering::Relaxed);
        self.bytes.store(0, Ordering::Relaxed);
        self.values.store(0, Ordering::Relaxed);
    }

    fn record(&self, bytes: u64, values: u64) {
        self.chunks.fetch_add(1, Ordering::Relaxed);
        self.bytes.fetch_add(bytes, Ordering::Relaxed);
        self.values.fetch_add(values, Ordering::Relaxed);
    }
}

/// A coded (u1, chunk-tabled) dataset, seen as `[frame][i][j][k]` with k of extent 1 for
/// surfaces and one frame for the peaks.
#[derive(Debug, Clone)]
pub(crate) struct Coded {
    /// Dataset path.
    pub path: String,
    /// Spatial extents (ni, nj, nk); nk = 1 without a k axis.
    pub shape: [usize; 3],
    /// Spatial chunk extents (from the dataset's chunk property).
    pub chunk: [usize; 3],
    /// Chunks per axis, ceil(shape / chunk).
    pub grid: [usize; 3],
    /// Byte pipeline.
    pub codec: Codec,
    /// Bin-index-to-code table of a `code_step` > 1; `None` for step 1.
    pub code_table: Option<Box<[u8; 256]>>,
    /// Companding of the codes.
    pub companding: Companding,
    /// File offset of the chunk table, a contiguous little-endian u64 dataset of shape
    /// (frames, chunks per frame, 2): offset, size. Checked at open to lie inside the
    /// file; its rows are read from the map on use and checked then.
    pub table_offset: usize,
}

/// The output buffer of [`Coded::read_box`], shared by its decode tasks.
struct Out(*mut u8);
// SAFETY: only used by `read_box`, whose tasks write disjoint ranges (see there).
unsafe impl Send for Out {}
unsafe impl Sync for Out {}

impl Out {
    /// The pointer (a method, so closures capture the `Sync` wrapper, not the field).
    fn ptr(&self) -> *mut u8 {
        self.0
    }
}

impl Coded {
    /// Chunks per frame.
    pub(crate) fn chunks_per_frame(&self) -> usize {
        self.grid.iter().product()
    }

    /// Values per chunk (full, padded chunk).
    pub(crate) fn chunk_len(&self) -> usize {
        self.chunk.iter().product()
    }

    /// Row `n` (frame · chunks per frame + chunk) of the table, refused if the chunk lies
    /// outside the file (an unallocated chunk, size 0 or HADDR_UNDEF, is refused too: the
    /// writer writes every chunk, so it means a broken store). `map` is the file.
    pub(crate) fn row(&self, map: &[u8], n: usize) -> Result<[u64; 2]> {
        let at = self.table_offset + 16 * n;
        let word = |a: usize| u64::from_le_bytes(map[a..a + 8].try_into().expect("8 bytes"));
        let [offset, size] = [word(at), word(at + 8)];
        let file_len = map.len() as u64;
        if size == 0 || offset.checked_add(size).is_none_or(|e| e > file_len) {
            let cpf = self.chunks_per_frame();
            return Err(StoreError::other(format!(
                "{}: chunk table row (frame {}, chunk {}) = (offset {offset}, size {size}) \
                 is outside the file ({file_len} bytes)",
                self.path,
                n / cpf,
                n % cpf
            )));
        }
        Ok([offset, size])
    }

    /// Reads the codes of the box `[lo, hi)` (spatial, this dataset's indices) of `frame`,
    /// in `[i][j][k]` order of the box, touching only the chunks that intersect it. Each
    /// chunk is decoded on rayon and its intersection written straight into the output.
    ///
    /// The caller has range-checked `frame`, `lo < hi <= shape`.
    pub(crate) fn read_box(
        &self,
        map: &[u8],
        frame: usize,
        lo: [usize; 3],
        hi: [usize; 3],
        counters: &Counters,
    ) -> Result<Vec<u8>> {
        let c = self.chunk;
        let d: [usize; 3] = std::array::from_fn(|a| hi[a] - lo[a]);
        let cpf = self.chunks_per_frame();
        let chunk_len = self.chunk_len();
        let axes = self.codec.axes();
        let code_table = self.code_table.as_deref();

        // Chunks of the region.
        let mut ids = Vec::new();
        for ci in lo[0] / c[0]..=(hi[0] - 1) / c[0] {
            for cj in lo[1] / c[1]..=(hi[1] - 1) / c[1] {
                for ck in lo[2] / c[2]..=(hi[2] - 1) / c[2] {
                    ids.push([ci, cj, ck]);
                }
            }
        }

        let mut out = vec![0u8; d.iter().product()];
        let dst = Out(out.as_mut_ptr());
        let len = out.len();
        ids.par_iter().try_for_each_init(
            || None,
            |dec: &mut Option<Decoder>, cid| -> Result<()> {
                let lin = (cid[0] * self.grid[1] + cid[1]) * self.grid[2] + cid[2];
                let [offset, size] = self.row(map, frame * cpf + lin)?;
                let src = &map[offset as usize..(offset + size) as usize];
                if dec.is_none() {
                    *dec = Some(Decoder::new()?);
                }
                let Some(dec) = dec.as_mut() else { unreachable!("decoder set above") };
                let buf = dec.decompress(src, chunk_len)?;
                counters.record(size, chunk_len as u64);
                // Intersection of the chunk with the box, chunk-local.
                let base: [usize; 3] = std::array::from_fn(|a| cid[a] * c[a]);
                let a0: [usize; 3] = std::array::from_fn(|a| lo[a].max(base[a]) - base[a]);
                let a1: [usize; 3] = std::array::from_fn(|a| hi[a].min(base[a] + c[a]) - base[a]);
                // Undo the predictor on the part of the chunk the box needs: from the
                // chunk's first index on each predicted axis, the box's range elsewhere.
                let u0: [usize; 3] = std::array::from_fn(|a| if axes[a] { 0 } else { a0[a] });
                self.codec.undo(buf, c, u0, a1);
                let nk = a1[2] - a0[2];
                for i in a0[0]..a1[0] {
                    for j in a0[1]..a1[1] {
                        let from = (i * c[1] + j) * c[2] + a0[2];
                        let line = &buf[from..from + nk];
                        let to = ((base[0] + i - lo[0]) * d[1] + base[1] + j - lo[1]) * d[2]
                            + base[2]
                            + a0[2]
                            - lo[2];
                        assert!(to + nk <= len);
                        // SAFETY: `to..to + nk` is inside `out` (asserted), which outlives
                        // this parallel loop and is not otherwise touched during it. The
                        // chunks tile the dataset, so the box-local ranges of different
                        // chunks (their intersections with the box) are disjoint: no two
                        // tasks write the same byte, and nothing reads `out` until the loop
                        // has joined.
                        let line_out =
                            unsafe { std::slice::from_raw_parts_mut(dst.ptr().add(to), nk) };
                        match code_table {
                            Some(t) => {
                                for (o, &b) in line_out.iter_mut().zip(line) {
                                    *o = t[usize::from(b)];
                                }
                            }
                            None => line_out.copy_from_slice(line),
                        }
                    }
                }
                Ok(())
            },
        )?;
        Ok(out)
    }
}
