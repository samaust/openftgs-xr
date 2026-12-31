// SPDX-License-Identifier: Apache-2.0

//! What the bone fit and the merge compute with: a seeded generator, symmetric eigenvalues,
//! the rotation of a rigid fit, and a parallel map whose result doesn't depend on the number
//! of threads.

use bevy::math::{DMat3, DQuat};

/// The splitmix64 generator: the same seed gives the same numbers on every machine.
pub(super) struct Rng(u64);

impl Rng {
    pub(super) fn new(seed: u64) -> Self {
        Rng(seed)
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// A number in [0, 1).
    pub(super) fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// An index in 0..n, for n ≥ 1.
    pub(super) fn below(&mut self, n: usize) -> usize {
        ((self.unit() * n as f64) as usize).min(n - 1)
    }

    /// `count` different indices of 0..n (all of them when there are no more), ascending.
    pub(super) fn sample(&mut self, n: usize, count: usize) -> Vec<usize> {
        let mut rows: Vec<usize> = (0..n).collect();
        if count < n {
            for i in 0..count {
                let j = i + self.below(n - i);
                rows.swap(i, j);
            }
            rows.truncate(count);
            rows.sort_unstable();
        }
        rows
    }
}

/// `f(0), …, f(n − 1)`, computed on every core.
pub(super) fn par_map<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let threads = std::thread::available_parallelism().map_or(1, |t| t.get());
    let chunk = n.div_ceil(threads).max(1);
    let run = |start: usize| (start..(start + chunk).min(n)).map(&f).collect::<Vec<T>>();
    if n <= chunk {
        return run(0);
    }
    let run = &run;
    std::thread::scope(|s| {
        let parts: Vec<_> = (0..n)
            .step_by(chunk)
            .map(|start| s.spawn(move || run(start)))
            .collect();
        let mut out = Vec::with_capacity(n);
        for part in parts {
            match part.join() {
                Ok(values) => out.extend(values),
                Err(panic) => std::panic::resume_unwind(panic),
            }
        }
        out
    })
}

/// The eigenvalues of a symmetric matrix and its eigenvectors, one per column, by Jacobi's
/// rotations.
#[expect(
    clippy::needless_range_loop,
    reason = "the rotations read and write two rows and two columns by index"
)]
pub(super) fn eigen<const N: usize>(mut a: [[f64; N]; N]) -> ([f64; N], [[f64; N]; N]) {
    let mut v = [[0.0; N]; N];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    let size: f64 = a.as_flattened().iter().map(|x| x * x).sum();
    // It converges quadratically: a few sweeps for a matrix this small.
    for _ in 0..30 {
        let off: f64 = (0..N)
            .flat_map(|i| (0..i).map(move |j| (i, j)))
            .map(|(i, j)| a[i][j] * a[i][j])
            .sum();
        if off <= 1e-30 * size {
            break;
        }
        for p in 0..N {
            for q in p + 1..N {
                if a[p][q] == 0.0 {
                    continue;
                }
                let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..N {
                    let (x, y) = (a[k][p], a[k][q]);
                    (a[k][p], a[k][q]) = (c * x - s * y, s * x + c * y);
                }
                for k in 0..N {
                    let (x, y) = (a[p][k], a[q][k]);
                    (a[p][k], a[q][k]) = (c * x - s * y, s * x + c * y);
                }
                for row in &mut v {
                    let (x, y) = (row[p], row[q]);
                    (row[p], row[q]) = (c * x - s * y, s * x + c * y);
                }
            }
        }
    }
    (std::array::from_fn(|i| a[i][i]), v)
}

/// The rotation R that makes tr(Rᵀ M) largest, for M = Σ w·target·sourceᵀ: the rigid fit's
/// rotation, never a reflection (Horn's quaternion form).
pub(super) fn fitted_rotation(m: &DMat3) -> DQuat {
    // s[a][b] = Σ source_a · target_b.
    let s = |a: usize, b: usize| m.col(a)[b];
    let (xx, yy, zz) = (s(0, 0), s(1, 1), s(2, 2));
    let (x, y, z) = (s(1, 2) - s(2, 1), s(2, 0) - s(0, 2), s(0, 1) - s(1, 0));
    let (xy, xz, yz) = (s(0, 1) + s(1, 0), s(0, 2) + s(2, 0), s(1, 2) + s(2, 1));
    let (values, vectors) = eigen([
        [xx + yy + zz, x, y, z],
        [x, xx - yy - zz, xy, xz],
        [y, xy, yy - xx - zz, yz],
        [z, xz, yz, zz - xx - yy],
    ]);
    let best = (1..4).fold(0, |b, i| if values[i] > values[b] { i } else { b });
    let [w, x, y, z] = std::array::from_fn(|i| vectors[i][best]);
    DQuat::from_xyzw(x, y, z, w).normalize()
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::math::DVec3;

    #[test]
    fn eigen_rebuilds_the_matrix() {
        let a = [
            [4.0, 1.0, -2.0, 0.5],
            [1.0, 3.0, 0.0, 1.5],
            [-2.0, 0.0, -1.0, 0.25],
            [0.5, 1.5, 0.25, 2.0],
        ];
        let (values, v) = eigen(a);
        for i in 0..4 {
            for j in 0..4 {
                let got: f64 = (0..4).map(|k| v[i][k] * values[k] * v[j][k]).sum();
                assert!((got - a[i][j]).abs() < 1e-12, "{i} {j}: {got}");
            }
        }
    }

    #[test]
    fn fitted_rotation_finds_a_rotation_and_never_mirrors() {
        let r = DQuat::from_axis_angle(DVec3::new(1.0, -2.0, 0.5).normalize(), 2.7);
        let points = [DVec3::X, DVec3::Y * 2.0, DVec3::new(0.3, -0.4, 1.0)];
        let outer = |a: DVec3, b: DVec3| DMat3::from_cols(a * b.x, a * b.y, a * b.z);
        let fit = |f: &dyn Fn(DVec3) -> DVec3| {
            let m = points.iter().fold(DMat3::ZERO, |m, &p| m + outer(f(p), p));
            fitted_rotation(&m)
        };
        assert!(fit(&|p| r * p).angle_between(r) < 1e-7);
        let mirrored = fit(&|p| p * DVec3::new(-1.0, 1.0, 1.0));
        assert!((DMat3::from_quat(mirrored).determinant() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn sample_and_par_map_are_ordered_and_repeatable() {
        let a = Rng::new(7).sample(1000, 50);
        assert_eq!(a, Rng::new(7).sample(1000, 50));
        assert!(a.len() == 50 && a.windows(2).all(|w| w[0] < w[1]) && a[49] < 1000);
        assert_eq!(Rng::new(7).sample(3, 50), [0, 1, 2]);
        assert_eq!(
            par_map(101, |i| i * i),
            (0..101).map(|i| i * i).collect::<Vec<_>>()
        );
        assert!(par_map(0, |i| i).is_empty());
    }
}
