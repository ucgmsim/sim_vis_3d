//! GPU-ready buffers shared by the store, the engine and the renderer (DESIGN.md §24.1).
//!
//! R9: moved here from svs-store so svs-render can take them without depending on the
//! store (§10.3); svs-store re-exports them.

use crate::companding::Companding;

/// GPU-ready data of one scalar field, tagged by texture format.
#[derive(Debug, Clone, PartialEq)]
pub enum TexBuf {
    /// Companded wavefield codes (§23.2, §26.1) → `R8Unorm`; physical value by
    /// [`Companding::decode`].
    Codes {
        /// One code per node.
        data: Vec<u8>,
        /// The dataset's companding.
        companding: Companding,
    },
    /// Float data (Vs, the topography mask) → `R16Float`. Masked nodes are NaN.
    F16(Vec<half::f16>),
}

impl TexBuf {
    /// Number of values.
    pub fn len(&self) -> usize {
        match self {
            TexBuf::Codes { data, .. } => data.len(),
            TexBuf::F16(v) => v.len(),
        }
    }

    /// Whether empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The companding of a code buffer.
    pub fn companding(&self) -> Option<Companding> {
        match self {
            TexBuf::Codes { companding, .. } => Some(*companding),
            TexBuf::F16(_) => None,
        }
    }

    /// Physical value of entry `n` (decoded code, or the f16 widened).
    pub fn value(&self, n: usize) -> f32 {
        match self {
            TexBuf::Codes { data, companding } => companding.decode(data[n]),
            TexBuf::F16(v) => v[n].to_f32(),
        }
    }
}

/// A frame, plane or static volume of one scalar field.
#[derive(Debug, Clone, PartialEq)]
pub struct TexFrame {
    /// `[ni, nj, nk]` extents of the `[i][j][k]` (k fastest) layout; a plane has extent 1
    /// along its normal.
    pub dims: [usize; 3],
    /// The values.
    pub buf: TexBuf,
}

impl TexFrame {
    /// Physical value at node `[i, j, k]` of `dims`.
    pub fn value_at(&self, ijk: [usize; 3]) -> f32 {
        let [_, nj, nk] = self.dims;
        self.buf.value((ijk[0] * nj + ijk[1]) * nk + ijk[2])
    }
}
