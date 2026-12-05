//! The transcendental functions the Python reference's results depend on, in one place.
//!
//! The golden vectors were computed by CPython/NumPy on glibc's libm. Which Rust
//! implementation reproduces them bit for bit is decided here, function by function, and
//! proven by `tests/golden.rs`.

#[inline]
pub(crate) fn sin(x: f64) -> f64 {
    x.sin()
}

#[inline]
pub(crate) fn cos(x: f64) -> f64 {
    x.cos()
}

#[inline]
pub(crate) fn sqrt(x: f64) -> f64 {
    x.sqrt()
}

#[inline]
pub(crate) fn floor(x: f64) -> f64 {
    x.floor()
}

#[inline]
pub(crate) fn log10(x: f64) -> f64 {
    x.log10()
}

#[inline]
pub(crate) fn asinh(x: f64) -> f64 {
    x.asinh()
}

#[inline]
pub(crate) fn pow(x: f64, y: f64) -> f64 {
    x.powf(y)
}
