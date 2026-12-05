//! GPU-ready buffers shared by the store, the engine and the renderer.
//!
//! Moved here from svs-store so svs-render can take them without depending on the
//! store; svs-store re-exports them.

use crate::companding::Companding;

/// GPU-ready data of one scalar field, tagged by texture format.
#[derive(Debug, Clone, PartialEq)]
pub enum TexBuf {
    /// Companded wavefield codes → `R8Unorm`; physical value by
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

    /// The codes and their companding of a code buffer.
    pub fn codes(&self) -> Option<(&[u8], Companding)> {
        match self {
            TexBuf::Codes { data, companding } => Some((data, *companding)),
            TexBuf::F16(_) => None,
        }
    }

    /// The companding of a code buffer.
    pub fn companding(&self) -> Option<Companding> {
        self.codes().map(|c| c.1)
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
