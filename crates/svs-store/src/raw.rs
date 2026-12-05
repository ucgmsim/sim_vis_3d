//! The hot path of [`crate::Hdf5Store`] (§24.4, §27.2–3): a coded dataset's chunk table,
//! loaded once at open, and region reads that touch only the chunks intersecting the
//! region, read straight from the memory-mapped file and decoded on rayon. No libhdf5 here.

use crate::codec::{Codec, Decoder};
use crate::{Companding, Result, StoreError};
use rayon::prelude::*;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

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

/// One chunk touched by a read: (dataset path, frame, chunk index in C order over the
/// frame's chunk grid).
pub type ChunkId = (String, usize, usize);

/// Atomic counters plus an optional log of every chunk touched (for tests).
#[derive(Debug, Default)]
pub(crate) struct Counters {
    chunks: AtomicU64,
    bytes: AtomicU64,
    values: AtomicU64,
    logging: AtomicBool,
    log: Mutex<Vec<ChunkId>>,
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

    pub(crate) fn set_logging(&self, on: bool) {
        self.logging.store(on, Ordering::Relaxed);
    }

    pub(crate) fn take_log(&self) -> Vec<ChunkId> {
        std::mem::take(&mut *self.log.lock().unwrap_or_else(|e| e.into_inner()))
    }

    fn record(&self, path: &str, frame: usize, chunk: usize, bytes: u64, values: u64) {
        self.chunks.fetch_add(1, Ordering::Relaxed);
        self.bytes.fetch_add(bytes, Ordering::Relaxed);
        self.values.fetch_add(values, Ordering::Relaxed);
        if self.logging.load(Ordering::Relaxed) {
            self.log.lock().unwrap_or_else(|e| e.into_inner()).push((
                path.to_owned(),
                frame,
                chunk,
            ));
        }
    }
}

/// A coded (u1, chunk-tabled) dataset, seen as `[frame][i][j][k]` with k of extent 1 for
/// surfaces and one frame for the peaks.
#[derive(Debug, Clone)]
pub(crate) struct Coded {
    /// Dataset path.
    pub path: String,
    /// Whether the dataset has a leading time axis.
    pub timed: bool,
    /// Frames (1 for an untimed dataset).
    pub nt: usize,
    /// Spatial extents (ni, nj, nk); nk = 1 without a k axis.
    pub shape: [usize; 3],
    /// Spatial chunk extents (from the dataset's chunk property).
    pub chunk: [usize; 3],
    /// Chunks per axis, ceil(shape / chunk).
    pub grid: [usize; 3],
    /// Byte pipeline.
    pub codec: Codec,
    /// Bin-index-to-code table of a `code_step` > 1 (§34); `None` for step 1.
    pub code_table: Option<Box<[u8; 256]>>,
    /// Companding of the codes.
    pub companding: Companding,
    /// Chunk table, (nt, chunks per frame, 2) flattened: offset, size.
    pub table: Table,
}

/// Where a chunk table's rows live.
#[derive(Debug, Clone)]
pub(crate) enum Table {
    /// Read at open and every row bounds-checked there (a table libhdf5 stores chunked or
    /// filtered, or a big-endian one).
    Owned(Vec<u64>),
    /// Rows read from the memory map on use (the table is a contiguous little-endian
    /// dataset at this file offset) and bounds-checked on first use: opening does not
    /// read and check every row of every table (≈ 80 MB for 1500 production frames).
    /// `svs check-store` still checks them all.
    Mapped { offset: usize },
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

    /// Row `n` (frame · chunks per frame + chunk) as stored, unchecked. `map` is the file.
    pub(crate) fn raw_row(&self, map: &[u8], n: usize) -> [u64; 2] {
        match &self.table {
            Table::Owned(v) => [v[2 * n], v[2 * n + 1]],
            Table::Mapped { offset } => {
                let at = offset + 16 * n;
                let word = |a: usize| {
                    let b: [u8; 8] = map[a..a + 8].try_into().expect("8 bytes");
                    u64::from_le_bytes(b)
                };
                [word(at), word(at + 8)]
            }
        }
    }

    /// Row `n`, refused with the typed error if it lies outside the file (an
    /// unallocated chunk, size 0 or HADDR_UNDEF, is refused too: the writer writes every
    /// chunk, so it means a broken store).
    pub(crate) fn row(&self, map: &[u8], n: usize) -> Result<[u64; 2]> {
        let [offset, size] = self.raw_row(map, n);
        let file_len = map.len() as u64;
        if size == 0 || offset.checked_add(size).is_none_or(|e| e > file_len) {
            let cpf = self.chunks_per_frame();
            return Err(StoreError::Invalid(format!(
                "{}: chunk table row (frame {}, chunk {}) = (offset {offset}, size {size}) \
                 is outside the file ({file_len} bytes)",
                self.path,
                n / cpf,
                n % cpf
            )));
        }
        Ok([offset, size])
    }

    /// Checks an owned table's length and every row against the file length (at open, so
    /// reads never index the map out of bounds); a mapped table's rows are checked on use.
    pub(crate) fn validate_table(&self, file_len: u64) -> Result<()> {
        let Table::Owned(v) = &self.table else { return Ok(()) };
        let cpf = self.chunks_per_frame();
        if v.len() != self.nt * cpf * 2 {
            return Err(StoreError::Invalid(format!(
                "{}: chunk table has {} entries, expected {} × {cpf} × 2",
                self.path,
                v.len(),
                self.nt
            )));
        }
        for (n, &[offset, size]) in v.as_chunks::<2>().0.iter().enumerate() {
            let end = offset.checked_add(size);
            if size == 0 || end.is_none_or(|e| e > file_len) {
                return Err(StoreError::Invalid(format!(
                    "{}: chunk table row (frame {}, chunk {}) = (offset {offset}, size {size}) \
                     is outside the file ({file_len} bytes)",
                    self.path,
                    n / cpf,
                    n % cpf
                )));
            }
        }
        Ok(())
    }

    /// Reads the codes of the box `[lo, hi)` (spatial, this dataset's indices) of `frame`,
    /// in `[i][j][k]` order of the box, touching only the chunks that intersect it.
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
        let clo: [usize; 3] = std::array::from_fn(|a| lo[a] / c[a]);
        let chi: [usize; 3] = std::array::from_fn(|a| (hi[a] - 1) / c[a] + 1);
        let n: [usize; 3] = std::array::from_fn(|a| chi[a] - clo[a]);
        let cpf = self.chunks_per_frame();
        let chunk_len = self.chunk_len();
        let axes = self.codec.axes();
        let code_table = self.code_table.as_deref();

        // Chunks of the region, C order over the region's chunk grid.
        let mut ids = Vec::with_capacity(n.iter().product());
        for ci in clo[0]..chi[0] {
            for cj in clo[1]..chi[1] {
                for ck in clo[2]..chi[2] {
                    ids.push([ci, cj, ck]);
                }
            }
        }

        // Decode each chunk into its intersection with the box: (box-local origin, dims, codes).
        let decode = |dec: &mut Option<Decoder>, cid: &[usize; 3]| -> Result<Block> {
            let lin = (cid[0] * self.grid[1] + cid[1]) * self.grid[2] + cid[2];
            let [offset, size] = self.row(map, frame * cpf + lin)?;
            let (offset, size) = (offset as usize, size as usize);
            let src = &map[offset..offset + size];
            if dec.is_none() {
                *dec = Some(Decoder::new()?);
            }
            let Some(dec) = dec.as_mut() else { unreachable!("decoder set above") };
            let buf = dec.decompress(src, chunk_len)?;
            counters.record(&self.path, frame, lin, size as u64, chunk_len as u64);
            // Intersection of the chunk with the box, chunk-local.
            let base: [usize; 3] = std::array::from_fn(|a| cid[a] * c[a]);
            let a0: [usize; 3] = std::array::from_fn(|a| lo[a].max(base[a]) - base[a]);
            let a1: [usize; 3] = std::array::from_fn(|a| hi[a].min(base[a] + c[a]) - base[a]);
            let dims: [usize; 3] = std::array::from_fn(|a| a1[a] - a0[a]);
            // Undo the predictor on the part of the chunk the box needs: from the chunk's
            // first index on each predicted axis, the box's range elsewhere.
            let u0: [usize; 3] = std::array::from_fn(|a| if axes[a] { 0 } else { a0[a] });
            self.codec.undo(buf, c, u0, a1);
            let mut out = Vec::with_capacity(dims.iter().product());
            for i in a0[0]..a1[0] {
                for j in a0[1]..a1[1] {
                    let start = (i * c[1] + j) * c[2];
                    let line = &buf[start + a0[2]..start + a1[2]];
                    match code_table {
                        Some(t) => out.extend(line.iter().map(|&b| t[usize::from(b)])),
                        None => out.extend_from_slice(line),
                    }
                }
            }
            let origin = std::array::from_fn(|a| base[a] + a0[a] - lo[a]);
            Ok(Block { origin, dims, codes: out })
        };
        let blocks: Vec<Block> =
            ids.par_iter().map_init(|| None, decode).collect::<Result<Vec<Block>>>()?;

        // Assemble, in parallel over i slabs of the box.
        let d: [usize; 3] = std::array::from_fn(|a| hi[a] - lo[a]);
        let mut out = vec![0u8; d.iter().product()];
        let slab = d[1] * d[2];
        out.par_chunks_mut(slab).enumerate().for_each(|(i, dst)| {
            let ci = (lo[0] + i) / c[0] - clo[0];
            for b in &blocks[ci * n[1] * n[2]..(ci + 1) * n[1] * n[2]] {
                let li = i - b.origin[0];
                for lj in 0..b.dims[1] {
                    let s = (li * b.dims[1] + lj) * b.dims[2];
                    let t = (b.origin[1] + lj) * d[2] + b.origin[2];
                    dst[t..t + b.dims[2]].copy_from_slice(&b.codes[s..s + b.dims[2]]);
                }
            }
        });
        Ok(out)
    }
}

/// One decoded chunk clipped to a box.
struct Block {
    /// Box-local position of the block's first value.
    origin: [usize; 3],
    /// Extents.
    dims: [usize; 3],
    /// Codes, C order of `dims`.
    codes: Vec<u8>,
}
