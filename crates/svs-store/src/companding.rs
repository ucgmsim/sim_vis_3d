//! 8-bit log companding of the stored wavefield (;
//! `benchmarks/compression/RESULTS.md` §0.1, the `hmag` formula applied to `mag`).
//!
//! With D decades, b bits, reference `vref` (p99.9 of the per-node peaks) and `vclip`
//! (1.05 × the run maximum):
//!
//! - encode: `x = (log10 v − (log10 vref − D)) / (D + log10(vclip/vref))`,
//!   `q = 0 if x ≤ 0 else 1 + round(x·(2^b − 2))`, rounding half to even (NumPy's
//!   `rint`) and x clamped to 1 so q ≤ 2^b − 1. NaN and v ≤ 0 give code 0.
//! - decode: code 0 is "below the floor" `vref·10^−D` and decodes to 0.0; code q ≥ 1 is
//!   `10^((q − 1)/(2^b − 2) · (D + log10(vclip/vref)) + log10 vref − D)`.
//!
//! The shader (svs-render) evaluates the same decode in f32 from the uniforms of
//! [`Companding::shader_params`].

use crate::StoreError;
use serde::{Deserialize, Serialize};

/// Decades below `vref` that the codes resolve (D = 4).
pub(crate) const DEFAULT_COMPANDING_DECADES: f64 = 4.0;
/// Bits per code (b = 8).
pub(crate) const DEFAULT_COMPANDING_BITS: u32 = 8;

/// A log companding descriptor, one per stored dataset (the attributes `vref`, `vclip`,
/// `decades`, `bits`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Companding {
    /// Reference value (m/s): p99.9 over nodes of the per-node peak.
    pub vref: f64,
    /// Clip value (m/s): 1.05 × the run maximum.
    pub vclip: f64,
    /// Decades D below `vref` (4).
    pub decades: f64,
    /// Bits b per code (8).
    pub bits: u32,
}

impl Companding {
    /// A checked descriptor: 0 < vref ≤ vclip finite, decades > 0 finite, 2 ≤ bits ≤ 8.
    pub(crate) fn new(vref: f64, vclip: f64, decades: f64, bits: u32) -> crate::Result<Self> {
        let c = Companding { vref, vclip, decades, bits };
        c.validate()?;
        Ok(c)
    }

    /// D = 4, b = 8.
    pub fn standard(vref: f64, vclip: f64) -> crate::Result<Self> {
        Self::new(vref, vclip, DEFAULT_COMPANDING_DECADES, DEFAULT_COMPANDING_BITS)
    }

    /// The checks of [`Self::new`].
    pub(crate) fn validate(&self) -> crate::Result<()> {
        let ok = self.vref.is_finite()
            && self.vclip.is_finite()
            && self.vref > 0.0
            && self.vclip >= self.vref
            && self.decades.is_finite()
            && self.decades > 0.0
            && (2..=8).contains(&self.bits);
        if ok { Ok(()) } else { Err(StoreError::Other(format!("invalid companding {self:?}"))) }
    }

    /// 2^b − 2: the number of steps between code 1 and the top code.
    pub fn steps(&self) -> f64 {
        f64::from((1u32 << self.bits) - 2)
    }

    /// log10 of the floor, log10(vref) − D.
    pub fn log_floor(&self) -> f64 {
        self.vref.log10() - self.decades
    }

    /// Decades between the floor and `vclip`, D + log10(vclip/vref).
    pub fn span(&self) -> f64 {
        self.decades + (self.vclip / self.vref).log10()
    }

    /// The floor `vref·10^−D` (m/s): values at or below it are code 0.
    #[cfg(test)]
    pub(crate) fn floor(&self) -> f64 {
        10f64.powf(self.log_floor())
    }

    /// The code of a physical value (§0.1 formula, f64).
    #[cfg(test)]
    pub(crate) fn encode(&self, v: f32) -> u8 {
        self.encode_f64(f64::from(v))
    }

    /// The code of a binary64 value (`format.compand`).
    pub(crate) fn encode_f64(&self, v: f64) -> u8 {
        if v.is_nan() || v <= 0.0 {
            return 0;
        }
        let x = (v.log10() - self.log_floor()) / self.span();
        if x <= 0.0 {
            return 0;
        }
        let q = 1.0 + (x.min(1.0) * self.steps()).round_ties_even();
        q as u8
    }

    /// The physical value of a code as f32; code 0 decodes to 0.0.
    pub fn decode(&self, q: u8) -> f32 {
        self.decode_f64(q) as f32
    }

    /// The physical value of a code in binary64 (`format.expand`); code 0 decodes to 0.0.
    pub fn decode_f64(&self, q: u8) -> f64 {
        if q == 0 {
            return 0.0;
        }
        let x = f64::from(q - 1) / self.steps();
        10f64.powf(self.log_floor() + x * self.span())
    }

    /// Shader uniforms: (span · ln 10 · 255 / steps, log_floor · ln 10 − span · ln 10 /
    /// steps, 255, 0), so that for an R8Unorm sample u (code q = 255·u),
    /// v = exp(a·u + c) = decode(q) for q ≥ 1.
    pub fn shader_params(&self) -> [f32; 4] {
        let ln10 = std::f64::consts::LN_10;
        let k = self.span() * ln10 / self.steps();
        let max_code = f64::from((1u32 << self.bits) - 1);
        [(k * max_code) as f32, (self.log_floor() * ln10 - k) as f32, max_code as f32, 0.0]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edges() {
        let c = Companding::standard(0.2, 0.5).unwrap();
        assert_eq!(c.encode(0.0), 0);
        assert_eq!(c.encode(-1.0), 0);
        assert_eq!(c.encode(f32::NAN), 0);
        assert_eq!(c.encode(f32::INFINITY), 255);
        assert_eq!(c.encode(0.5), 255);
        assert_eq!(c.encode(10.0), 255);
        assert_eq!(c.decode(0), 0.0);
        assert!((c.decode(255) - 0.5).abs() < 1e-6);
        assert!((c.decode(1) as f64 - c.floor()).abs() < 1e-9);
        // Codes round-trip; code 1 decodes to the floor itself (x = 0), which is the
        // boundary with code 0, so it is excluded.
        for q in 2..=255u8 {
            assert_eq!(c.encode(c.decode(q)), q, "{q}");
        }
        assert!(Companding::standard(0.0, 1.0).is_err());
        assert!(Companding::standard(1.0, 0.5).is_err());
        assert!(Companding::new(0.1, 1.0, 4.0, 9).is_err());
    }

    #[test]
    fn values_and_round_trip() {
        // vref 0.1, vclip 1, D = 4: the floor is 1e-5 and the span 5 decades over 254 steps.
        let c = Companding::standard(0.1, 1.0).unwrap();
        assert!((c.floor() - 1e-5).abs() < 1e-15);
        assert_eq!(c.encode(1e-4), 1 + (254.0f64 / 5.0).round() as u8); // one decade up
        assert_eq!(c.encode(0.1), 1 + (254.0f64 * 4.0 / 5.0).round() as u8);
        assert!((c.decode(c.encode(0.1)) / 0.1 - 1.0).abs() < 0.03);
        // decode(encode(v)) is within half a code step (in log10) of v, above the floor.
        let half_step = c.span() / c.steps() / 2.0;
        for n in 0..1000 {
            let v = 10f64.powf(-4.9 + 4.9 * f64::from(n) / 999.0);
            let back = c.decode_f64(c.encode_f64(v));
            assert!((back / v).log10().abs() <= half_step * (1.0 + 1e-9), "{v}");
        }
        // A fractional decades (the noise-aware floor).
        let f = Companding::new(0.01525, 0.1374, 2.99975, 8).unwrap();
        assert!((f.decode(1) as f64 / (0.01525 * 10f64.powf(-2.99975)) - 1.0).abs() < 1e-6);
        assert_eq!(f.encode(0.1374), 255);
    }

    #[test]
    fn shader_params_reproduce_decode() {
        let c = Companding::standard(0.01238, 0.122).unwrap();
        let [a, b, m, _] = c.shader_params();
        for q in 1..=255u8 {
            let u = f32::from(q) / m;
            let v = (a * u + b).exp();
            let want = c.decode(q);
            assert!(((v - want) / want).abs() < 2e-5, "{q}: {v} {want}");
        }
    }
}
