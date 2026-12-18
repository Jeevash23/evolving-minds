//! Deterministic maths. Only + - * / and sqrt are used, which IEEE 754 pins
//! down bit for bit, so results do not depend on the platform's libm.

pub const PI: f64 = 3.141592653589793;
pub const TAU: f64 = 6.283185307179586;
const LN2: f64 = 0.6931471805599453;
const SQRT2: f64 = 1.4142135623730951;

/// Natural log for positive finite `x`.
pub fn ln(x: f64) -> f64 {
    let bits = x.to_bits();
    let mut e = ((bits >> 52) & 0x7ff) as i64 - 1023;
    let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
    if m > SQRT2 {
        m *= 0.5;
        e += 1;
    }
    let s = (m - 1.0) / (m + 1.0);
    let s2 = s * s;
    let p = 1.0
        + s2 * (1.0 / 3.0
            + s2 * (1.0 / 5.0
                + s2 * (1.0 / 7.0
                    + s2 * (1.0 / 9.0
                        + s2 * (1.0 / 11.0
                            + s2 * (1.0 / 13.0 + s2 * (1.0 / 15.0 + s2 * (1.0 / 17.0))))))));
    e as f64 * LN2 + 2.0 * s * p
}

/// (sin, cos) of any finite angle in radians.
pub fn sin_cos(a: f64) -> (f64, f64) {
    let k = (a / TAU).round();
    let mut x = a - k * TAU;
    let mut cs = 1.0;
    if x > PI / 2.0 {
        x = PI - x;
        cs = -1.0;
    } else if x < -PI / 2.0 {
        x = -PI - x;
        cs = -1.0;
    }
    let x2 = x * x;
    let s = x
        * (1.0
            - x2 / 6.0
                * (1.0
                    - x2 / 20.0
                        * (1.0
                            - x2 / 42.0
                                * (1.0
                                    - x2 / 72.0
                                        * (1.0
                                            - x2 / 110.0
                                                * (1.0
                                                    - x2 / 156.0
                                                        * (1.0 - x2 / 210.0 * (1.0 - x2 / 272.0))))))));
    let c = 1.0
        - x2 / 2.0
            * (1.0
                - x2 / 12.0
                    * (1.0
                        - x2 / 30.0
                            * (1.0
                                - x2 / 56.0
                                    * (1.0
                                        - x2 / 90.0
                                            * (1.0
                                                - x2 / 132.0
                                                    * (1.0 - x2 / 182.0 * (1.0 - x2 / 240.0)))))));
    (s, cs * c)
}

/// (sin, cos) for small angles, |a| <= 1 rad. Used for the per-tick turn.
#[inline(always)]
pub fn sin_cos_small(a: f32) -> (f32, f32) {
    let a2 = a * a;
    let s = a * (1.0 - a2 / 6.0 * (1.0 - a2 / 20.0 * (1.0 - a2 / 42.0 * (1.0 - a2 / 72.0))));
    let c = 1.0 - a2 / 2.0 * (1.0 - a2 / 12.0 * (1.0 - a2 / 30.0 * (1.0 - a2 / 56.0)));
    (s, c)
}

/// The activation used by every brain. A rational approximation of tanh,
/// clamped so the output stays in [-1, 1].
#[inline(always)]
pub fn squash(x: f32) -> f32 {
    let x = x.clamp(-3.0, 3.0);
    let x2 = x * x;
    x * (27.0 + x2) / (27.0 + 9.0 * x2)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn close_to_libm() {
        for i in 1..2000 {
            let x = i as f64 * 0.37e-2;
            assert!((ln(x) - x.ln()).abs() < 1e-12, "ln {x}");
            let a = (i as f64 - 1000.0) * 0.013;
            let (s, c) = sin_cos(a);
            assert!((s - a.sin()).abs() < 1e-11 && (c - a.cos()).abs() < 1e-11, "sincos {a}");
        }
        for i in -100..=100 {
            let a = i as f32 * 0.01;
            let (s, c) = sin_cos_small(a);
            assert!((s - a.sin()).abs() < 1e-6 && (c - a.cos()).abs() < 1e-6);
            assert!((squash(a * 5.0) - (a * 5.0).tanh()).abs() < 0.03);
        }
    }
}
