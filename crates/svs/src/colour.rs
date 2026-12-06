//! Display kinds, normalisers and LUT indices.
//!
//! Evaluated in f64 and cast to f32; the fragment shader (the renderer) implements the same
//! formulas in f32. With vmin = vmax·10^−decades:
//! - linear: s = v/vmax;
//! - log: s = 1 + log10(v/vmax)/decades, s = 0 for v ≤ 0;
//! - clamp to [0, 1] keeping NaN, then cast to f32;
//! - LUT index floor(s·255 + 0.5); masked or non-finite → [`MASKED_RGB`].

use serde::{Deserialize, Serialize};
use svs_store::DisplayKind;
use svs_store::LutName;
use svs_store::lut::LUT_SIZE;

/// Grey for masked or non-finite values (`colour.MASKED_RGB`).
pub const MASKED_RGB: [u8; 3] = [90, 90, 90];

/// Default number of decades of a log scale.
pub(crate) const DEFAULT_DECADES: f64 = 2.0;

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
    pub(crate) scale: Scale,
    /// The kind's colour table.
    pub lut: LutName,
    /// Words for the scalar, for legends.
    pub(crate) label: &'static str,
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
    pub(crate) scale: Scale,
    /// The value mapped to 1; positive.
    pub vmax: f64,
    /// Decades below vmax for log.
    pub(crate) decades: f64,
}

impl Normaliser {
    /// A checked normaliser: vmax and decades positive and finite.
    pub(crate) fn new(scale: Scale, vmax: f64, decades: f64) -> Result<Self, String> {
        let n = Normaliser { scale, vmax, decades };
        n.validate()?;
        Ok(n)
    }

    fn validate(&self) -> Result<(), String> {
        if !(self.vmax.is_finite() && self.vmax > 0.0) {
            return Err(format!("vmax must be positive and finite, not {}", self.vmax));
        }
        if !(self.decades.is_finite() && self.decades > 0.0) {
            return Err(format!("decades must be positive and finite, not {}", self.decades));
        }
        Ok(())
    }

    /// The log floor, `vmax · 10^−decades`.
    pub(crate) fn vmin(&self) -> f64 {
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

/// The normaliser of a kind with optional overrides (`colour.normaliser_for`): the kind's
/// default scale (or `scale`), `vmax` (the store's `{kind}_vmax` or
/// `surface_{kind}_vmax`) and `decades` (default [`DEFAULT_DECADES`]).
///
/// Errors if vmax or decades is not positive and finite.
pub(crate) fn normaliser_for(
    kind: DisplayKind,
    vmax: f64,
    scale: Option<Scale>,
    decades: Option<f64>,
) -> Result<Normaliser, String> {
    let spec = display_spec(kind);
    Normaliser::new(scale.unwrap_or(spec.scale), vmax, decades.unwrap_or(DEFAULT_DECADES))
}

/// Vs normaliser: log with vmax = p99, decades = log10(p99/p1) (`colour.vs_normaliser`).
/// Errors unless 0 < p1 < p99.
pub fn vs_normaliser(p1: f64, p99: f64) -> Result<Normaliser, String> {
    if !(0.0 < p1 && p1 < p99) {
        return Err(format!("Vs range needs 0 < p1 < p99, not [{p1}, {p99}]"));
    }
    Normaliser::new(Scale::Log, p99, (p99 / p1).log10())
}

/// Slip normaliser: linear on [0, slip_max_m] (`colour.slip_normaliser`). Errors unless
/// slip_max_m is positive and finite.
pub(crate) fn slip_normaliser(slip_max_m: f64) -> Result<Normaliser, String> {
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

#[cfg(test)]
mod tests {
    use super::*;

    use proptest::prelude::*;

    proptest! {
        #![proptest_config(ProptestConfig { cases: 256, failure_persistence: None, ..ProptestConfig::default() })]

        /// Every normaliser is monotone, clamped to [0, 1], maps vmin and vmax to 0 and 1,
        /// keeps NaN and sends ±inf to 1/0; the Vs and slip constructors map their range ends.
        #[test]
        fn normaliser_monotone_and_clamped(
            log in any::<bool>(),
            vmax in 1e-3f64..1e4,
            decades in 0.1f64..6.0,
            a in -1e5f64..1e5,
            b in -1e5f64..1e5,
            p1 in 1.0f64..1e3,
            ratio in 1.01f64..1e3,
        ) {
            let scale = if log { Scale::Log } else { Scale::Linear };
            let n = Normaliser::new(scale, vmax, decades).unwrap();
            let (lo, hi) = (a.min(b), a.max(b));
            let (sl, sh) = (n.apply(lo), n.apply(hi));
            prop_assert!((0.0..=1.0).contains(&sl) && (0.0..=1.0).contains(&sh));
            prop_assert!(sl <= sh, "{lo} -> {sl}, {hi} -> {sh}");
            prop_assert!(n.apply(f64::NAN).is_nan());
            prop_assert_eq!(n.apply(f64::INFINITY), 1.0);
            prop_assert_eq!(n.apply(f64::NEG_INFINITY), 0.0);
            prop_assert!((n.apply(vmax) - 1.0).abs() < 1e-6);
            if log {
                prop_assert!(n.apply(n.vmin()).abs() < 1e-6);
            } else {
                prop_assert_eq!(n.apply(0.0), 0.0);
            }
            let vs = vs_normaliser(p1, p1 * ratio).unwrap();
            prop_assert!(vs.apply(p1).abs() < 1e-5 && (vs.apply(p1 * ratio) - 1.0).abs() < 1e-5);
            let slip = slip_normaliser(vmax).unwrap();
            prop_assert!(slip.apply(0.0) == 0.0 && (slip.apply(vmax) - 1.0).abs() < 1e-6);
        }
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
    }
}
