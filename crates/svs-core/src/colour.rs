//! Display kinds, normalisers and LUT indices: the Rust port of `colour.py` (DESIGN.md §7).
//!
//! Evaluated in f64 and cast to f32 like Python; equal to `testdata/golden/colour.json`
//! bit for bit (§18.1, `tests/golden.rs`). The fragment shader (svs-render) implements the
//! same formulas in f32.
//!
//! Conventions reproduced exactly (`colour.py`'s module docstring), with
//! vmin = v0 = vmax·10^−decades:
//! - linear: s = v/vmax;
//! - log: s = 1 + log10(v/vmax)/decades, s = 0 for v ≤ 0;
//! - asinh: s = asinh(v/v0)/asinh(vmax/v0);
//!
//! R9 (§26.3): the viewer displays only the unsigned magnitude, so the signed normaliser
//! paths and the diverging LUT of `colour.py` are not ported.
//! - clamp to [0, 1] keeping NaN (and −0.0, as NumPy's `clip` does), then cast to f32;
//! - LUT index floor(s·255 + 0.5); masked or non-finite → [`MASKED_RGB`].

use crate::{CoreError, DisplayKind, fmath};
use serde::{Deserialize, Serialize};
use svs_schema::LutName;

/// Grey for masked or non-finite values (`colour.MASKED_RGB`).
pub const MASKED_RGB: [u8; 3] = [90, 90, 90];

/// Default number of decades for log and asinh scales (`colour.DEFAULT_DECADES`).
pub const DEFAULT_DECADES: f64 = 2.0;

/// Entries in every colour table (`colour.LUT_SIZE`).
pub const LUT_SIZE: usize = 256;

/// How values map to [0, 1] (`colour.Scale`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Scale {
    /// Proportional to the value.
    Linear,
    /// log10 over `decades` below vmax.
    Log,
    /// Linear within v0 of zero, logarithmic beyond.
    Asinh,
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

/// The §7 table entry of a kind (`colour.DISPLAY_SPECS`).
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
/// what Python's `__post_init__` rejects; a hand-built invalid one fails
/// [`Normaliser::validate`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Normaliser {
    /// The scale.
    pub scale: Scale,
    /// The value mapped to 1; positive.
    pub vmax: f64,
    /// Decades below vmax for log and asinh (v0 = vmax·10^−decades).
    pub decades: f64,
}

impl Normaliser {
    /// A checked normaliser: vmax and decades positive and finite.
    pub fn new(scale: Scale, vmax: f64, decades: f64) -> Result<Self, CoreError> {
        let n = Normaliser { scale, vmax, decades };
        n.validate()?;
        Ok(n)
    }

    /// The checks of `colour.Normaliser.__post_init__`.
    pub fn validate(&self) -> Result<(), CoreError> {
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

    /// The log floor and asinh v0, `vmax · 10^−decades`.
    pub fn vmin(&self) -> f64 {
        self.vmax * fmath::pow(10.0, -self.decades)
    }

    /// s in [0, 1] for one value in f64, before the cast to f32 (the golden `s64`):
    /// the formula, then the clamp. NaN stays NaN; −0.0 stays −0.0 where
    /// the formula gives it (NumPy's `clip` keeps it).
    pub fn apply_f64(&self, value: f64) -> f64 {
        let v = value;
        let s = match self.scale {
            Scale::Linear => v / self.vmax,
            Scale::Log => {
                if v <= 0.0 {
                    0.0
                } else {
                    1.0 + fmath::log10(v / self.vmax) / self.decades
                }
            }
            Scale::Asinh => {
                let v0 = self.vmin();
                fmath::asinh(v / v0) / fmath::asinh(self.vmax / v0)
            }
        };
        clamp01(s)
    }

    /// s in [0, 1] for one value, f64 maths cast to f32 as Python; NaN stays NaN (§7).
    pub fn apply(&self, value: f64) -> f32 {
        self.apply_f64(value) as f32
    }
}

/// NumPy's `clip(s, 0, 1)` for one value: NaN and −0.0 pass through.
fn clamp01(s: f64) -> f64 {
    // f64::clamp is `if s < min { min } else if s > max { max } else { s }`: it keeps NaN
    // and −0.0, like NumPy.
    s.clamp(0.0, 1.0)
}

/// The stored scalar `mag` = √(x² + y² + z²) of SW4 components (§26.1), in f64 before
/// the cast to f32 (`colour.display_scalar("mag", ...)`, bit for bit).
pub fn magnitude(xyz: [f64; 3]) -> f64 {
    let [x, y, z] = xyz;
    fmath::sqrt(x * x + y * y + z * z)
}

/// [`magnitude`] cast to f32 as `colour.display_scalar` returns it.
pub fn magnitude_f32(xyz: [f64; 3]) -> f32 {
    magnitude(xyz) as f32
}

/// The normaliser of a kind with optional overrides (`colour.normaliser_for`): the kind's
/// default scale (or `scale`), `vmax` (the store's `{kind}_vmax` or
/// `surface_{kind}_vmax`) and `decades` (default [`DEFAULT_DECADES`]).
///
/// Errors like Python: vmax or decades not positive and finite.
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
    Normaliser::new(Scale::Log, p99, fmath::log10(p99 / p1))
}

/// Slip normaliser: linear on [0, slip_max_m] (`colour.slip_normaliser`). Errors unless
/// slip_max_m is positive and finite.
pub fn slip_normaliser(slip_max_m: f64) -> Result<Normaliser, CoreError> {
    Normaliser::new(Scale::Linear, slip_max_m, DEFAULT_DECADES)
}

/// LUT index floor(s·255 + 0.5) of an f32 s widened to f64, out-of-range s clamped
/// (+inf → 255, −inf → 0); `None` for NaN (drawn [`MASKED_RGB`]; Python's `lut_index`
/// gives 0 there and `to_rgb` masks it).
pub fn lut_index(s: f32) -> Option<u8> {
    lut_index_f64(f64::from(s))
}

/// [`lut_index`] of an f64 s (`colour.lut_index`, evaluated in f64).
pub fn lut_index_f64(s: f64) -> Option<u8> {
    if s.is_nan() {
        return None;
    }
    let s = clamp01(s);
    // In [0.5, 255.5] before the floor, so the cast is exact.
    Some(fmath::floor(s * (LUT_SIZE - 1) as f64 + 0.5) as u8)
}

/// The colour of a normalised value (`colour.to_rgb` for one value): [`MASKED_RGB`] where
/// `masked` or `s` is not finite (±inf included), else `lut[lut_index(s)]`.
pub fn to_rgb(s: f64, lut: &Lut, masked: bool) -> [u8; 3] {
    match lut_index_f64(s) {
        Some(i) if !masked && s.is_finite() => lut.rgb[usize::from(i)],
        _ => MASKED_RGB,
    }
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

/// The LUTs the viewer uses, read from `/display/lut`. R9 (§26.3): the store's
/// `diverging` table is not read; the viewer has no signed kind.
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
    /// The table called `name`; `None` for `diverging` (not used by the viewer, §26.3).
    pub fn get(&self, name: LutName) -> Option<&Lut> {
        match name {
            LutName::Diverging => None,
            LutName::Magnitude => Some(&self.magnitude),
            LutName::Vs => Some(&self.vs),
            LutName::Slip => Some(&self.slip),
        }
    }

    /// `colour.LUTS` rebuilt from its anchors, byte-identical to `testdata/golden/luts.json`
    /// (tested). Only for stores without a file (`SyntheticStore`) and tests: a viewer on
    /// a real store reads `/display/lut` (§7), so a future change of the Python tables
    /// reaches it through the store, not through this copy.
    pub fn reference() -> Luts {
        Luts {
            magnitude: Lut { rgb: ramp(MAGMA_33) },
            vs: Lut { rgb: ramp(VIRIDIS_33) },
            slip: Lut { rgb: hot() },
        }
    }
}

/// `numpy.linspace(0, 1, n)`: i·(1/(n − 1)), the last element exactly 1.
fn linspace01(n: usize) -> Vec<f64> {
    let step = 1.0 / (n - 1) as f64;
    let mut v: Vec<f64> = (0..n).map(|i| i as f64 * step).collect();
    v[n - 1] = 1.0;
    v
}

/// `numpy.interp(x, xp, fp)` for x inside [xp[0], xp[-1]] (NumPy's compiled loop:
/// `slope·(x − xp[j]) + fp[j]`, exact `fp[j]` on a knot).
fn interp(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    let last = xp.len() - 1;
    if x >= xp[last] {
        return fp[last];
    }
    // Largest j with xp[j] <= x.
    let j = xp.partition_point(|&p| p <= x).saturating_sub(1);
    if xp[j] == x {
        return fp[j];
    }
    let slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
    slope * (x - xp[j]) + fp[j]
}

/// `colour._ramp`: anchors evenly spaced over [0, 1], interpolated per channel, rounded
/// with floor(v + 0.5).
fn ramp(anchors: &[[u8; 3]]) -> Vec<[u8; 3]> {
    let shade = linspace01(LUT_SIZE);
    let x = linspace01(anchors.len());
    let channels: Vec<Vec<f64>> =
        (0..3).map(|c| anchors.iter().map(|a| f64::from(a[c])).collect()).collect();
    shade
        .iter()
        .map(|&t| {
            let mut rgb = [0u8; 3];
            for (c, fp) in channels.iter().enumerate() {
                rgb[c] = fmath::floor(interp(t, &x, fp) + 0.5) as u8;
            }
            rgb
        })
        .collect()
}

/// `colour._hot`: each channel 255·clip((s − start)/span, 0, 1), rounded half up.
fn hot() -> Vec<[u8; 3]> {
    const RAMPS: [(f64, f64); 3] = [(0.0, 0.365), (0.365, 0.381), (0.746, 0.254)];
    linspace01(LUT_SIZE)
        .iter()
        .map(|&s| {
            let mut rgb = [0u8; 3];
            for (c, (start, span)) in RAMPS.iter().enumerate() {
                let v = 255.0 * clamp01((s - start) / span);
                rgb[c] = fmath::floor(v + 0.5) as u8;
            }
            rgb
        })
        .collect()
}

/// `colour._MAGMA_33`: matplotlib's magma (CC0) over [0.12, 1] at 33 anchors.
const MAGMA_33: &[[u8; 3]] = &[
    [26, 16, 66],
    [36, 18, 83],
    [47, 17, 99],
    [59, 15, 112],
    [71, 16, 120],
    [82, 19, 124],
    [93, 23, 127],
    [106, 28, 129],
    [117, 33, 129],
    [128, 37, 130],
    [139, 41, 129],
    [150, 44, 128],
    [161, 48, 126],
    [173, 52, 124],
    [184, 55, 121],
    [196, 60, 117],
    [207, 64, 112],
    [217, 70, 107],
    [227, 78, 101],
    [235, 87, 96],
    [242, 98, 93],
    [246, 110, 92],
    [249, 123, 93],
    [252, 137, 97],
    [253, 150, 104],
    [254, 163, 111],
    [254, 176, 120],
    [254, 189, 130],
    [254, 202, 141],
    [254, 215, 153],
    [253, 227, 165],
    [252, 240, 178],
    [252, 253, 191],
];

/// `colour._VIRIDIS_33`: matplotlib's viridis (CC0) at 33 anchors.
const VIRIDIS_33: &[[u8; 3]] = &[
    [68, 1, 84],
    [71, 13, 96],
    [72, 24, 106],
    [72, 35, 116],
    [71, 45, 123],
    [69, 55, 129],
    [66, 64, 134],
    [62, 73, 137],
    [59, 82, 139],
    [55, 91, 141],
    [51, 99, 141],
    [47, 107, 142],
    [44, 114, 142],
    [41, 122, 142],
    [38, 130, 142],
    [35, 137, 142],
    [33, 145, 140],
    [31, 152, 139],
    [31, 160, 136],
    [34, 167, 133],
    [40, 174, 128],
    [50, 182, 122],
    [63, 188, 115],
    [78, 195, 107],
    [94, 201, 98],
    [112, 207, 87],
    [132, 212, 75],
    [152, 216, 62],
    [173, 220, 48],
    [194, 223, 35],
    [216, 226, 25],
    [236, 229, 27],
    [253, 231, 37],
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_zero_and_nan() {
        let lin = Normaliser::new(Scale::Linear, 2.0, 2.0).unwrap();
        assert_eq!(lin.apply(-0.0).to_bits(), (-0.0f32).to_bits());
        assert_eq!(lin.apply(0.0).to_bits(), 0.0f32.to_bits());
        assert!(lin.apply(f64::NAN).is_nan());
        assert_eq!(lin.apply(f64::INFINITY), 1.0);
        assert_eq!(lin.apply(f64::NEG_INFINITY), 0.0);
        let log = Normaliser::new(Scale::Log, 2.0, 2.0).unwrap();
        assert_eq!(log.apply(-0.0).to_bits(), 0.0f32.to_bits());
        assert_eq!(log.apply(2.0), 1.0);
        assert!(log.apply(f64::NAN).is_nan());
        assert_eq!(log.apply(f64::INFINITY), 1.0);
        assert_eq!(log.apply(f64::NEG_INFINITY), 0.0);
        let asinh = Normaliser::new(Scale::Asinh, 2.0, 2.0).unwrap();
        assert_eq!(asinh.apply(0.0), 0.0);
        assert_eq!(asinh.apply(2.0), 1.0);
        assert_eq!(asinh.apply(-2.0), 0.0);
        assert!(asinh.apply(f64::NAN).is_nan());
        assert_eq!(asinh.apply(f64::INFINITY), 1.0);
        assert_eq!(asinh.apply(f64::NEG_INFINITY), 0.0);
    }

    #[test]
    fn invalid_normalisers() {
        assert!(Normaliser::new(Scale::Linear, 0.0, 2.0).is_err());
        assert!(Normaliser::new(Scale::Linear, f64::NAN, 2.0).is_err());
        assert!(Normaliser::new(Scale::Linear, f64::INFINITY, 2.0).is_err());
        assert!(Normaliser::new(Scale::Asinh, 1.0, 0.0).is_err());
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
        let lut = Lut::new(vec![[1, 2, 3]; LUT_SIZE]).unwrap();
        assert_eq!(to_rgb(f64::INFINITY, &lut, false), MASKED_RGB);
        assert_eq!(to_rgb(f64::NAN, &lut, false), MASKED_RGB);
        assert_eq!(to_rgb(0.5, &lut, true), MASKED_RGB);
        assert_eq!(to_rgb(0.5, &lut, false), [1, 2, 3]);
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
        assert!(Luts::reference().get(LutName::Diverging).is_none());
    }
}
