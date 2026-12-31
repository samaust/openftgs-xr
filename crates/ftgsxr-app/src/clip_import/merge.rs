// SPDX-License-Identifier: Apache-2.0

//! §1.7 step 2: neighbouring primitives merged down to a target count on the rest frame, and
//! the same merge applied to every frame (D-63).

use bevy::math::{DMat3, DQuat, DVec3};
use ftgsxr_core::{Model, quat_from_wxyz, quat_to_wxyz};

use super::math::{eigen, par_map};
use super::neighbours::Tree;

// Q-481: from here to `ROUND_SHARE`.
/// The neighbours a primitive may merge with.
const NEIGHBOURS: usize = 4;
/// The cost of a squared distance as large as the two areas together.
const DISTANCE_COST: f64 = 0.15;
/// The cost of a squared difference of 1 between the color coefficients.
const COLOR_COST: f64 = 0.08;
/// The cost of a pair of equal primitives, so that the faint and small go first.
const BASE_COST: f64 = 0.01;
/// One pair per this many primitives in a round, at most.
const ROUND_SHARE: usize = 5;

/// Which merged primitive each of an object's primitives is part of.
pub(super) struct Merge {
    /// The merged primitive, by row.
    group: Vec<u32>,
    /// The row's part in its position: its opacity times its area at rest.
    weight: Vec<f64>,
    /// The sum of the parts, by merged primitive.
    total: Vec<f64>,
}

impl Merge {
    /// The merged primitives' positions, from the rows': the weighted mean of the members'.
    pub(super) fn positions(&self, rows: &[DVec3]) -> Vec<DVec3> {
        let mut sums = vec![DVec3::ZERO; self.total.len()];
        for ((p, &g), &w) in rows.iter().zip(&self.group).zip(&self.weight) {
            sums[g as usize] += *p * w;
        }
        sums.iter().zip(&self.total).map(|(p, w)| *p / *w).collect()
    }
}

/// How many primitives each object keeps of `most` for the whole clip: its share by count,
/// the remainder to the largest fractions, and at least one each. `most` is at least the
/// number of objects.
// Q-481
pub(super) fn shares(counts: &[usize], most: usize) -> Vec<usize> {
    let total: usize = counts.iter().sum();
    if total <= most {
        return counts.to_vec();
    }
    let part = |i: usize| counts[i] as u128 * most as u128;
    let mut kept: Vec<usize> = (0..counts.len())
        .map(|i| ((part(i) / total as u128) as usize).max(1))
        .collect();
    let mut order: Vec<usize> = (0..counts.len()).collect();
    order.sort_by_key(|&i| (std::cmp::Reverse(part(i) % total as u128), i));
    let given: usize = kept.iter().sum();
    for &i in order.iter().cycle().take(most.saturating_sub(given)) {
        kept[i] += 1;
    }
    // The ones given to objects too small for a share come from the largest.
    for _ in most..given {
        if let Some(largest) = kept.iter_mut().max() {
            *largest -= 1;
        }
    }
    kept
}

/// The merged primitives while they form.
struct Blobs {
    position: Vec<DVec3>,
    covariance: Vec<DMat3>,
    color: Vec<DVec3>,
    opacity: Vec<f64>,
    /// The sum of the members' opacities times areas.
    weight: Vec<f64>,
    /// Their number.
    members: Vec<u32>,
}

/// The variances along a covariance's axes, ascending, none under 10⁻¹² of the largest, and
/// the axes.
fn axes(covariance: &DMat3) -> ([f64; 3], [DVec3; 3]) {
    let (values, v) = eigen(covariance.transpose().to_cols_array_2d());
    let mut order = [0, 1, 2];
    order.sort_by(|&a, &b| values[a].total_cmp(&values[b]));
    let least = values[order[2]] * 1e-12;
    (
        order.map(|i| values[i].max(least)),
        order.map(|i| DVec3::new(v[0][i], v[1][i], v[2][i])),
    )
}

/// A primitive's area: the product of its two largest scales.
fn area(covariance: &DMat3) -> f64 {
    let ([_, b, c], _) = axes(covariance);
    (b * c).sqrt()
}

/// Merges `rest` down to `target` primitives (at least one) in rounds: the pairs of
/// neighbours that cost least, each primitive in at most one, and at most a fifth of them
/// all. Returns the merged primitives and what they are made of.
// Q-481
pub(super) fn merge(rest: &Model, target: usize) -> (Model, Merge) {
    let n = rest.len();
    let covariance: Vec<DMat3> = par_map(n, |i| {
        let turn = DMat3::from_quat(quat_from_wxyz(rest.rotation[i]).as_dquat());
        let s = DVec3::from(rest.scale[i].map(f64::from));
        turn * DMat3::from_diagonal(s * s) * turn.transpose()
    });
    let opacity: Vec<f64> = rest.opacity.iter().map(|&a| f64::from(a)).collect();
    let areas = par_map(n, |i| area(&covariance[i]) * opacity[i]);
    let least = areas.iter().copied().fold(0.0, f64::max) * 1e-12;
    let weight: Vec<f64> = areas.iter().map(|a| a.max(least)).collect();
    let per_row = rest.sh.len() / n;
    let colors = rest.sh.chunks_exact(per_row);
    let mut blobs = Blobs {
        position: super::rows(rest),
        covariance,
        color: colors
            .map(|c| DVec3::new(c[0].into(), c[1].into(), c[2].into()))
            .collect(),
        opacity,
        weight: weight.clone(),
        members: vec![1; n],
    };
    let mut group: Vec<u32> = (0..n as u32).collect();
    while blobs.position.len() > target {
        let pairs = cheapest_pairs(&blobs, blobs.position.len() - target);
        let moved = join(&mut blobs, &pairs);
        for g in &mut group {
            *g = moved[*g as usize];
        }
    }

    let count = blobs.position.len();
    let mut total = vec![0.0; count];
    // The row of a primitive that merged with none.
    let mut only = vec![0usize; count];
    for (i, (&g, w)) in group.iter().zip(&weight).enumerate() {
        total[g as usize] += w;
        only[g as usize] = i;
    }
    let shapes = par_map(count, |g| {
        if blobs.members[g] == 1 {
            return (rest.scale[only[g]], rest.rotation[only[g]]);
        }
        let (values, axes) = axes(&blobs.covariance[g]);
        let mut frame = DMat3::from_cols(axes[0], axes[1], axes[2]);
        if frame.determinant() < 0.0 {
            frame.x_axis = -frame.x_axis;
        }
        let turn = DQuat::from_mat3(&frame).normalize();
        let scale = values.map(|v| (v.sqrt() as f32).max(f32::MIN_POSITIVE));
        (scale, quat_to_wxyz(turn.as_quat()))
    });
    let merged = Merge {
        group,
        weight,
        total,
    };
    let position = merged.positions(&super::rows(rest));
    let model = Model {
        position: position.iter().map(|p| p.as_vec3().to_array()).collect(),
        time_center: vec![0.0; count],
        duration: vec![1.0; count],
        velocity: vec![[0.0; 3]; count],
        scale: shapes.iter().map(|s| s.0).collect(),
        rotation: shapes.iter().map(|s| s.1).collect(),
        opacity: blobs.opacity.iter().map(|&a| a as f32).collect(),
        sh: blobs
            .color
            .iter()
            .flat_map(|c| c.as_vec3().to_array())
            .collect(),
        sh_degree: 0,
        time: rest.time.clone(),
        conventions: rest.conventions.clone(),
        producer: rest.producer.clone(),
        identity: rest.identity,
        kind: rest.kind,
        skin: None,
    };
    (model, merged)
}

/// This round's pairs, at most `most`: the cheapest first, no primitive twice.
fn cheapest_pairs(blobs: &Blobs, most: usize) -> Vec<(usize, usize)> {
    let n = blobs.position.len();
    let tree = Tree::new(&blobs.position);
    let areas = par_map(n, |i| area(&blobs.covariance[i]));
    let costs = par_map(n, |i| {
        let of = |j: usize| {
            let (a, b) = (areas[i], areas[j]);
            let fainter = (a * blobs.opacity[i]).min(b * blobs.opacity[j]);
            let apart = blobs.position[i].distance_squared(blobs.position[j]) / (a + b);
            let color = blobs.color[i].distance_squared(blobs.color[j]);
            let cost = fainter * (apart * DISTANCE_COST + color * COLOR_COST + BASE_COST);
            (cost, i.min(j), i.max(j))
        };
        tree.nearest::<NEIGHBOURS>(i).map(of).collect::<Vec<_>>()
    });
    let mut costs = costs.concat();
    costs.sort_by(|a, b| a.0.total_cmp(&b.0).then((a.1, a.2).cmp(&(b.1, b.2))));
    let most = most.min((n / ROUND_SHARE).max(1));
    let mut used = vec![false; n];
    let mut pairs = Vec::new();
    for (_, i, j) in costs {
        if pairs.len() == most {
            break;
        }
        if !used[i] && !used[j] {
            (used[i], used[j]) = (true, true);
            pairs.push((i, j));
        }
    }
    pairs
}

/// Joins each pair: the pair's mean position and color, the covariance of the two together,
/// and the opacity that keeps opacity times area, though never under the fainter one's.
/// Returns each primitive's new index.
// Q-481
fn join(blobs: &mut Blobs, pairs: &[(usize, usize)]) -> Vec<u32> {
    let n = blobs.position.len();
    let mut partner = vec![None; n];
    for &(i, j) in pairs {
        partner[i] = Some(j);
        partner[j] = Some(i);
    }
    let alone: Vec<usize> = (0..n).filter(|&i| partner[i].is_none()).collect();
    let joined = par_map(pairs.len(), |k| {
        let (i, j) = pairs[k];
        let weight = blobs.weight[i] + blobs.weight[j];
        let (wi, wj) = (blobs.weight[i] / weight, blobs.weight[j] / weight);
        let position = blobs.position[i] * wi + blobs.position[j] * wj;
        let spread = |b: usize| {
            let d = blobs.position[b] - position;
            blobs.covariance[b] + DMat3::from_cols(d * d.x, d * d.y, d * d.z)
        };
        let covariance = spread(i) * wi + spread(j) * wj;
        let solid = |b: usize| area(&blobs.covariance[b]) * blobs.opacity[b];
        let opacity = ((solid(i) + solid(j)) / area(&covariance))
            .max(blobs.opacity[i].min(blobs.opacity[j]))
            .min(1.0 - 1e-6);
        let color = blobs.color[i] * wi + blobs.color[j] * wj;
        (position, covariance, color, opacity, weight)
    });
    let mut moved = vec![0; n];
    for (new, &old) in alone.iter().enumerate() {
        moved[old] = new as u32;
    }
    for (k, &(i, j)) in pairs.iter().enumerate() {
        let new = (alone.len() + k) as u32;
        (moved[i], moved[j]) = (new, new);
    }
    fn keep<T: Copy>(of: &mut Vec<T>, rows: &[usize], added: impl Iterator<Item = T>) {
        *of = rows.iter().map(|&i| of[i]).chain(added).collect();
    }
    let members: Vec<u32> = pairs
        .iter()
        .map(|&(i, j)| blobs.members[i] + blobs.members[j])
        .collect();
    keep(&mut blobs.position, &alone, joined.iter().map(|b| b.0));
    keep(&mut blobs.covariance, &alone, joined.iter().map(|b| b.1));
    keep(&mut blobs.color, &alone, joined.iter().map(|b| b.2));
    keep(&mut blobs.opacity, &alone, joined.iter().map(|b| b.3));
    keep(&mut blobs.weight, &alone, joined.iter().map(|b| b.4));
    keep(&mut blobs.members, &alone, members.into_iter());
    moved
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shares_follow_the_counts_and_never_pass_the_target() {
        assert_eq!(shares(&[300, 100], 200), [150, 50]);
        assert_eq!(shares(&[300, 100], 400), [300, 100]);
        assert_eq!(shares(&[300, 100], 1000), [300, 100]);
        assert_eq!(shares(&[1, 1, 1], 2 + 1), [1, 1, 1]);
        assert_eq!(shares(&[1000, 1, 1], 10), [8, 1, 1]);
        assert_eq!(shares(&[5, 5, 5], 10), [4, 3, 3]);
        for most in 3..60 {
            let kept = shares(&[40, 7, 13], most);
            assert_eq!(kept.iter().sum::<usize>(), most);
            assert!(
                kept.iter()
                    .zip([40, 7, 13])
                    .all(|(k, n)| (1..=n).contains(k))
            );
        }
    }

    /// Primitives at `at`, all of scale (0.1, 0.05, 0.02), opacity 0.5 and grey.
    fn model(at: &[[f32; 3]]) -> Model {
        let path = ftgsxr_testkit::fixtures_dir().join("clip/ball/frame_000.ply");
        let mut m = ftgsxr_core::read_ply(&std::fs::read(path).unwrap()).unwrap();
        let n = at.len();
        m.position = at.to_vec();
        m.scale = vec![[0.1, 0.05, 0.02]; n];
        m.rotation = vec![[1.0, 0.0, 0.0, 0.0]; n];
        m.opacity = vec![0.5; n];
        m.sh = vec![0.0; 3 * n];
        m
    }

    // Two pairs side by side, one primitive far off: the pairs merge, the other stays as it is.
    #[test]
    fn near_pairs_merge_and_keep_opacity_times_area() {
        let rest = model(&[
            [0.0, 0.0, 0.0],
            [5.0, 0.0, 0.0],
            [0.1, 0.0, 0.0],
            [9.0, 9.0, 9.0],
            [5.0, 0.1, 0.0],
        ]);
        let (merged, merge) = merge(&rest, 3);
        assert_eq!(merged.len(), 3);
        assert_eq!(merged.position[0], [9.0, 9.0, 9.0]);
        assert_eq!((merged.scale[0], merged.opacity[0]), (rest.scale[3], 0.5));
        let mut middles: Vec<[f32; 3]> = merged.position[1..].to_vec();
        middles.sort_by(|a, b| a[0].total_cmp(&b[0]));
        for (got, want) in middles.iter().zip([[0.05, 0.0, 0.0], [5.0, 0.05, 0.0]]) {
            assert!((0..3).all(|a| (got[a] - want[a]).abs() < 1e-6), "{got:?}");
        }
        for i in 1..3 {
            let [_, b, c] = merged.scale[i];
            let solid = b * c * merged.opacity[i];
            assert!(
                (solid / (2.0 * 0.1 * 0.05 * 0.5) - 1.0).abs() < 1e-3,
                "{solid}"
            );
        }
        // Along x the variance is one's own and the two centers': 0.1² + 0.05².
        let along_x = (0..3).filter(|&i| (merged.scale[i][2] - 0.1118).abs() < 1e-4);
        assert_eq!(along_x.count(), 1, "{:?}", merged.scale);
        // Another frame: the mean of the members' places.
        let moved: Vec<DVec3> = super::super::rows(&rest)
            .iter()
            .map(|p| *p + DVec3::Y)
            .collect();
        for (p, q) in merge.positions(&moved).iter().zip(&merged.position) {
            let rest = DVec3::from(q.map(f64::from));
            assert!((*p - rest - DVec3::Y).length() < 1e-6);
        }
    }

    #[test]
    fn a_merge_reaches_one() {
        let rest = model(&[[0.0; 3]; 7]);
        let (merged, _) = merge(&rest, 1);
        assert_eq!(merged.len(), 1);
        merged.validate().unwrap();
    }
}
