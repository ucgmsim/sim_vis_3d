//! Display kinds, normalisers and LUT indices.
//!
//! Evaluated in f64 and cast to f32; the fragment shader (svs-render) implements the same
//! formulas in f32. With vmin = vmax·10^−decades:
//! - linear: s = v/vmax;
//! - log: s = 1 + log10(v/vmax)/decades, s = 0 for v ≤ 0;
//! - clamp to [0, 1] keeping NaN, then cast to f32;
//! - LUT index floor(s·255 + 0.5); masked or non-finite → [`MASKED_RGB`].

use crate::{CoreError, DisplayKind};
use serde::{Deserialize, Serialize};
use svs_schema::LutName;

/// Grey for masked or non-finite values (`colour.MASKED_RGB`).
pub const MASKED_RGB: [u8; 3] = [90, 90, 90];

/// Default number of decades of a log scale.
pub const DEFAULT_DECADES: f64 = 2.0;

/// Entries in every colour table (`colour.LUT_SIZE`).
pub const LUT_SIZE: usize = 256;

/// How values map to [0, 1] (`colour.Scale`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Scale {
    /// Proportional to the value.
    Linear,
    /// log10 over `decades` below vmax.
    Log,
}

/// How a display kind is coloured (`colour.DisplaySpec`, unsigned kinds only).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DisplaySpec {
    /// Default scale.
    pub scale: Scale,
    /// The kind's colour table.
    pub lut: LutName,
    /// Words for the scalar, for legends.
    pub label: &'static str,
}

/// How a display kind is coloured.
pub fn display_spec(kind: DisplayKind) -> DisplaySpec {
    let label = match kind {
        DisplayKind::Mag => "Speed",
        DisplayKind::PeakMag => "Peak speed",
    };
    DisplaySpec { scale: Scale::Log, lut: LutName::Magnitude, label }
}

/// A map from values to [0, 1] (`colour.Normaliser`).
///
/// Build it with [`Normaliser::new`] (or the `*_normaliser*` functions), which reject
/// a non-positive or non-finite vmax or decades.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Normaliser {
    /// The scale.
    pub scale: Scale,
    /// The value mapped to 1; positive.
    pub vmax: f64,
    /// Decades below vmax for log.
    pub decades: f64,
}

impl Normaliser {
    /// A checked normaliser: vmax and decades positive and finite.
    pub fn new(scale: Scale, vmax: f64, decades: f64) -> Result<Self, CoreError> {
        let n = Normaliser { scale, vmax, decades };
        n.validate()?;
        Ok(n)
    }

    fn validate(&self) -> Result<(), CoreError> {
        if !(self.vmax.is_finite() && self.vmax > 0.0) {
            return Err(CoreError::Domain(format!(
                "vmax must be positive and finite, not {}",
                self.vmax
            )));
        }
        if !(self.decades.is_finite() && self.decades > 0.0) {
            return Err(CoreError::Domain(format!(
                "decades must be positive and finite, not {}",
                self.decades
            )));
        }
        Ok(())
    }

    /// The log floor, `vmax · 10^−decades`.
    pub fn vmin(&self) -> f64 {
        self.vmax * 10f64.powf(-self.decades)
    }

    /// s in [0, 1] for one value, in f64 then cast to f32; NaN stays NaN.
    pub fn apply(&self, v: f64) -> f32 {
        let s = match self.scale {
            Scale::Linear => v / self.vmax,
            Scale::Log => {
                if v <= 0.0 {
                    0.0
                } else {
                    1.0 + (v / self.vmax).log10() / self.decades
                }
            }
        };
        // f64::clamp keeps NaN.
        s.clamp(0.0, 1.0) as f32
    }
}

/// The stored scalar `mag` = √(x² + y² + z²) of SW4 components.
pub fn magnitude(xyz: [f64; 3]) -> f64 {
    let [x, y, z] = xyz;
    (x * x + y * y + z * z).sqrt()
}

/// The normaliser of a kind with optional overrides (`colour.normaliser_for`): the kind's
/// default scale (or `scale`), `vmax` (the store's `{kind}_vmax` or
/// `surface_{kind}_vmax`) and `decades` (default [`DEFAULT_DECADES`]).
///
/// Errors if vmax or decades is not positive and finite.
pub fn normaliser_for(
    kind: DisplayKind,
    vmax: f64,
    scale: Option<Scale>,
    decades: Option<f64>,
) -> Result<Normaliser, CoreError> {
    let spec = display_spec(kind);
    Normaliser::new(scale.unwrap_or(spec.scale), vmax, decades.unwrap_or(DEFAULT_DECADES))
}

/// Vs normaliser: log with vmax = p99, decades = log10(p99/p1) (`colour.vs_normaliser`).
/// Errors unless 0 < p1 < p99.
pub fn vs_normaliser(p1: f64, p99: f64) -> Result<Normaliser, CoreError> {
    if !(0.0 < p1 && p1 < p99) {
        return Err(CoreError::Domain(format!("Vs range needs 0 < p1 < p99, not [{p1}, {p99}]")));
    }
    Normaliser::new(Scale::Log, p99, (p99 / p1).log10())
}

/// Slip normaliser: linear on [0, slip_max_m] (`colour.slip_normaliser`). Errors unless
/// slip_max_m is positive and finite.
pub fn slip_normaliser(slip_max_m: f64) -> Result<Normaliser, CoreError> {
    Normaliser::new(Scale::Linear, slip_max_m, DEFAULT_DECADES)
}

/// LUT index floor(s·255 + 0.5), out-of-range s clamped (+inf → 255, −inf → 0); `None`
/// for NaN (drawn [`MASKED_RGB`]).
pub fn lut_index(s: f32) -> Option<u8> {
    if s.is_nan() {
        return None;
    }
    let s = f64::from(s).clamp(0.0, 1.0);
    // In [0.5, 255.5] before the floor, so the cast is exact.
    Some((s * (LUT_SIZE - 1) as f64 + 0.5).floor() as u8)
}

/// One 256-entry sRGB colour table, as stored in `/display/lut/{name}` (256, 3) u8.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Lut {
    /// The 256 colours.
    pub rgb: Vec<[u8; 3]>,
}

impl Lut {
    /// A table from its colours; errors unless there are exactly [`LUT_SIZE`].
    pub fn new(rgb: Vec<[u8; 3]>) -> Result<Self, CoreError> {
        if rgb.len() != LUT_SIZE {
            return Err(CoreError::Domain(format!(
                "a colour table has {LUT_SIZE} entries, not {}",
                rgb.len()
            )));
        }
        Ok(Lut { rgb })
    }

    /// A table from `(256, 3)` row-major bytes, as read from the store.
    pub fn from_flat(bytes: &[u8]) -> Result<Self, CoreError> {
        if bytes.len() != LUT_SIZE * 3 {
            return Err(CoreError::Domain(format!(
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
    fn scales() {
        let lin = Normaliser::new(Scale::Linear, 2.0, 2.0).unwrap();
        assert_eq!(lin.apply(1.0), 0.5);
        assert!(lin.apply(f64::NAN).is_nan());
        assert_eq!(lin.apply(f64::INFINITY), 1.0);
        assert_eq!(lin.apply(f64::NEG_INFINITY), 0.0);
        let log = Normaliser::new(Scale::Log, 2.0, 2.0).unwrap();
        assert_eq!(log.apply(2.0), 1.0);
        assert!((log.apply(0.2) - 0.5).abs() < 1e-6);
        assert_eq!(log.apply(0.02), 0.0);
        assert_eq!(log.apply(-0.0), 0.0);
        assert!(log.apply(f64::NAN).is_nan());
        assert!((log.vmin() - 0.02).abs() < 1e-15);
        let vs = vs_normaliser(500.0, 5000.0).unwrap();
        assert_eq!((vs.scale, vs.vmax), (Scale::Log, 5000.0));
        assert!((vs.decades - 1.0).abs() < 1e-15);
        assert_eq!(slip_normaliser(3.0).unwrap().apply(1.5), 0.5);
        assert_eq!(normaliser_for(DisplayKind::Mag, 0.1, None, None).unwrap().scale, Scale::Log);
    }

    #[test]
    fn invalid_normalisers() {
        assert!(Normaliser::new(Scale::Linear, 0.0, 2.0).is_err());
        assert!(Normaliser::new(Scale::Linear, f64::NAN, 2.0).is_err());
        assert!(Normaliser::new(Scale::Linear, f64::INFINITY, 2.0).is_err());
        assert!(Normaliser::new(Scale::Log, 1.0, 0.0).is_err());
        assert!(normaliser_for(DisplayKind::Mag, 1.0, Some(Scale::Log), Some(0.0)).is_err());
        assert!(normaliser_for(DisplayKind::Mag, -1.0, None, None).is_err());
        assert!(vs_normaliser(500.0, 500.0).is_err());
        assert!(vs_normaliser(0.0, 500.0).is_err());
        assert!(vs_normaliser(f64::NAN, 500.0).is_err());
        assert!(slip_normaliser(0.0).is_err());
    }

    #[test]
    fn lut_index_edges() {
        assert_eq!(lut_index(f32::NAN), None);
        assert_eq!(lut_index(f32::INFINITY), Some(255));
        assert_eq!(lut_index(f32::NEG_INFINITY), Some(0));
        assert_eq!(lut_index(-0.0), Some(0));
        assert_eq!(lut_index(2.0), Some(255));
        assert_eq!(lut_index(0.5), Some(128)); // 127.5 rounds half up
        assert_eq!(lut_index(1.0 / 255.0), Some(1));
        assert!(Lut::new(vec![[0; 3]; 255]).is_err());
        assert!(Lut::from_flat(&[0; 767]).is_err());
        assert_eq!(Lut::from_flat(&[7; 768]).unwrap().rgb[255], [7, 7, 7]);
    }

    #[test]
    fn magnitude_kinds() {
        assert_eq!(magnitude([2.0, 3.0, 6.0]), 7.0);
        for k in DisplayKind::ALL {
            let spec = display_spec(*k);
            assert_eq!((spec.scale, spec.lut), (Scale::Log, LutName::Magnitude));
        }
    }
}
