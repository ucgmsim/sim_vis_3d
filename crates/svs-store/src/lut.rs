//! The colour tables a store carries (`/display/lut`).

use crate::StoreError;
use crate::schema::LutName;

/// Entries in every colour table (`colour.LUT_SIZE`).
pub const LUT_SIZE: usize = 256;

/// One 256-entry sRGB colour table, as stored in `/display/lut/{name}` (256, 3) u8.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Lut {
    /// The 256 colours.
    pub rgb: Vec<[u8; 3]>,
}

impl Lut {
    /// A table from its colours; errors unless there are exactly [`LUT_SIZE`].
    pub(crate) fn new(rgb: Vec<[u8; 3]>) -> crate::Result<Self> {
        if rgb.len() != LUT_SIZE {
            return Err(StoreError::Other(format!(
                "a colour table has {LUT_SIZE} entries, not {}",
                rgb.len()
            )));
        }
        Ok(Lut { rgb })
    }

    /// A table from `(256, 3)` row-major bytes, as read from the store.
    pub(crate) fn from_flat(bytes: &[u8]) -> crate::Result<Self> {
        if bytes.len() != LUT_SIZE * 3 {
            return Err(StoreError::Other(format!(
                "a colour table is {LUT_SIZE} x 3 bytes, not {}",
                bytes.len()
            )));
        }
        Lut::new(bytes.as_chunks::<3>().0.to_vec())
    }
}

/// The LUTs the viewer uses, read from `/display/lut`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Luts {
    /// `magnitude` (magma).
    pub magnitude: Lut,
    /// `vs` (viridis).
    pub vs: Lut,
    /// `slip` (hot).
    pub slip: Lut,
}

impl Luts {
    /// The table called `name`.
    pub fn get(&self, name: LutName) -> &Lut {
        match name {
            LutName::Magnitude => &self.magnitude,
            LutName::Vs => &self.vs,
            LutName::Slip => &self.slip,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lut_lengths() {
        assert!(Lut::new(vec![[0; 3]; 255]).is_err());
        assert!(Lut::from_flat(&[0; 767]).is_err());
        assert_eq!(Lut::from_flat(&[7; 768]).unwrap().rgb[255], [7, 7, 7]);
    }
}
