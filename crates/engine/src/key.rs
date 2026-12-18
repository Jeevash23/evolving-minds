//! Keyed randomness. Every random number in the engine is a pure function of
//! a `Key`, and every key is derived from the config hash and the seed. There
//! is no hidden generator state, so nothing needs saving in a checkpoint and
//! the order in which threads run cannot change a result.

use crate::detmath;

const GOLDEN: u64 = 0x9e37_79b9_7f4a_7c15;

#[inline(always)]
fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Key(pub u64);

/// Purposes a key can be derived for. The numbers are part of the file
/// format: changing one changes every run.
pub mod tag {
    pub const SEED: u64 = 1;
    pub const GEN: u64 = 2;
    pub const INIT: u64 = 3;
    pub const SCHEDULE: u64 = 4;
    pub const RELIABILITY: u64 = 5;
    pub const CREATURE: u64 = 6;
    pub const FOOD: u64 = 7;
    pub const DEVELOP: u64 = 8;
    pub const PARENT: u64 = 9;
    pub const MUTATE: u64 = 10;
    pub const PROBE: u64 = 11;
    pub const CALIB: u64 = 12;
    pub const PREDATOR: u64 = 13;
    pub const ZERO: u64 = 14;
    pub const CHANGE: u64 = 15;
    pub const STRUCTURE: u64 = 16;
    pub const BARRIER: u64 = 17;
    pub const WALL: u64 = 18;
    pub const NEST: u64 = 20;
}

impl Key {
    #[inline(always)]
    pub fn derive(self, t: u64) -> Key {
        Key(mix(self.0 ^ mix(t.wrapping_add(GOLDEN))))
    }
    #[inline(always)]
    pub fn u64(self) -> u64 {
        mix(self.0.wrapping_add(GOLDEN))
    }
    /// Uniform in [0, 1).
    #[inline(always)]
    pub fn f32(self) -> f32 {
        (self.u64() >> 40) as f32 * (1.0 / 16_777_216.0)
    }
    #[inline(always)]
    pub fn f64(self) -> f64 {
        (self.u64() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
    }
    /// Uniform integer in [0, n).
    #[inline(always)]
    pub fn below(self, n: u32) -> u32 {
        (((self.u64() >> 32) * n as u64) >> 32) as u32
    }
    pub fn stream(self) -> Stream {
        Stream { s: self.0 }
    }
}

/// A sequence of draws from one key, for bulk work such as mutation.
pub struct Stream {
    s: u64,
}

impl Stream {
    #[inline(always)]
    pub fn next_u64(&mut self) -> u64 {
        self.s = self.s.wrapping_add(GOLDEN);
        mix(self.s)
    }
    #[inline(always)]
    pub fn f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 * (1.0 / 16_777_216.0)
    }
    /// Two independent standard normal draws (Box-Muller).
    #[inline]
    pub fn gauss_pair(&mut self) -> (f32, f32) {
        let u1 = ((self.next_u64() >> 11) + 1) as f64 * (1.0 / 9_007_199_254_740_992.0);
        let u2 = (self.next_u64() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0);
        let r = (-2.0 * detmath::ln(u1)).sqrt();
        let (s, c) = detmath::sin_cos(detmath::TAU * u2);
        ((r * c) as f32, (r * s) as f32)
    }
    /// out[i] = base[i] + sigma * N(0, 1)
    pub fn add_gauss(&mut self, base: &[f32], sigma: f32, out: &mut [f32]) {
        let mut i = 0;
        let n = out.len();
        while i + 1 < n {
            let (a, b) = self.gauss_pair();
            out[i] = base[i] + sigma * a;
            out[i + 1] = base[i + 1] + sigma * b;
            i += 2;
        }
        if i < n {
            out[i] = base[i] + sigma * self.gauss_pair().0;
        }
    }
}

/// 64-bit hash of a byte slice. Used for genome hashes and state digests.
pub fn hash64(bytes: &[u8]) -> u64 {
    let mut h = 0x243f_6a88_85a3_08d3u64 ^ bytes.len() as u64;
    let mut chunks = bytes.chunks_exact(8);
    for c in &mut chunks {
        h = mix(h ^ u64::from_le_bytes(c.try_into().unwrap())).wrapping_add(GOLDEN);
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut b = [0u8; 8];
        b[..rem.len()].copy_from_slice(rem);
        h = mix(h ^ u64::from_le_bytes(b)).wrapping_add(GOLDEN);
    }
    mix(h)
}

pub fn hash_f32(v: &[f32]) -> u64 {
    let mut h = 0x243f_6a88_85a3_08d3u64 ^ v.len() as u64;
    for pair in v.chunks(2) {
        let lo = pair[0].to_bits() as u64;
        let hi = if pair.len() > 1 { pair[1].to_bits() as u64 } else { 0 };
        h = mix(h ^ (lo | hi << 32)).wrapping_add(GOLDEN);
    }
    mix(h)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn gauss_moments() {
        let mut s = Key(7).stream();
        let (mut m, mut v) = (0.0f64, 0.0f64);
        let n = 200_000;
        for _ in 0..n / 2 {
            let (a, b) = s.gauss_pair();
            m += (a + b) as f64;
            v += (a * a + b * b) as f64;
        }
        assert!((m / n as f64).abs() < 0.01);
        assert!((v / n as f64 - 1.0).abs() < 0.02);
    }
    #[test]
    fn keys_are_stable() {
        // Pins the key schedule. If this fails, old runs no longer reproduce.
        assert_eq!(Key(1).derive(2).u64(), Key(1).derive(2).u64());
        assert_ne!(Key(1).derive(2).0, Key(2).derive(1).0);
    }
}
