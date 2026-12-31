// SPDX-License-Identifier: Apache-2.0

//! §1.7 steps 3 and 4: the bones that move a sample of an object's primitives, and the four
//! bones and weights of every one (D-61). Positions are those of the frames, the object's
//! size factor divided out.

use bevy::math::{DMat3, DVec3};

use super::math::{Rng, fitted_rotation, par_map};

/// The primitives the bones are fitted on (§1.7 step 3).
pub(super) const SAMPLE: usize = 20_000;
/// The frames the weights are found from (§1.7 step 4).
const WEIGHT_FRAMES: usize = 45;
// Q-482: from here to `PUSH`.
/// The nearest bones a primitive's weights are found among.
const NEAREST: usize = 10;
/// The alternations of bones and weights.
const ALTERNATIONS: usize = 6;
/// k-means' rounds.
const CLUSTER_ROUNDS: usize = 15;
/// How much of what a bone could take over it takes per step, for a stable alternation.
const STEP: f64 = 0.9;
/// What the weights' normal equations gain on their diagonal, per candidate, as a share of
/// their trace: equal shares where the candidates move alike.
const RIDGE: f64 = 1e-5;
/// What a negative weight's diagonal gains, as a multiple of the trace: it is then about 0.
const PUSH: f64 = 1e6;
/// The seed of every random choice: an import gives the same file each time.
pub(super) const SEED: u64 = 876;

/// A bone's rigid motion from the rest frame to another: p ↦ turn · p + shift.
#[derive(Clone, Copy)]
pub(super) struct Rigid {
    pub(super) turn: DMat3,
    pub(super) shift: DVec3,
}

impl Rigid {
    const IDENTITY: Rigid = Rigid {
        turn: DMat3::IDENTITY,
        shift: DVec3::ZERO,
    };

    pub(super) fn apply(&self, p: DVec3) -> DVec3 {
        self.turn * p + self.shift
    }
}

/// An object's bones.
pub(super) struct Bones {
    /// Each bone's motion, by frame.
    pub(super) motion: Vec<Vec<Rigid>>,
    /// Each bone's center at rest; the object's own for a bone that moves nothing.
    pub(super) centers: Vec<DVec3>,
    /// Whether the bone moves any primitive of the sample.
    used: Vec<bool>,
}

/// Up to four bones and their weights, the largest first; a bone of weight 0 fills a place.
pub(super) type Influence = [(usize, f64); 4];

/// The frames the weights are found from: every one, or 45 evenly spaced.
pub(super) fn weight_frames(frames: usize) -> Vec<usize> {
    let count = frames.min(WEIGHT_FRAMES);
    (0..count).map(|i| i * (frames - 1) / (count - 1)).collect()
}

/// Fits `bones` bones (one per primitive when there are fewer) to `track`, the sample's
/// positions by frame.
// Q-482
pub(super) fn fit(track: &[Vec<DVec3>], rest: usize, bones: usize) -> Bones {
    let at_rest = &track[rest];
    let n = at_rest.len();
    let bones = bones.min(n);
    let looked_at = weight_frames(track.len());
    let mut influences: Vec<Influence> = clusters(track, &looked_at, at_rest, bones)
        .into_iter()
        .map(|b| [(b, 1.0), (b, 0.0), (b, 0.0), (b, 0.0)])
        .collect();
    let mut motion = vec![vec![Rigid::IDENTITY; bones]; track.len()];
    move_bones(&mut motion, track, at_rest, &influences);
    let mut out = with_centers(motion, at_rest, &influences);
    for _ in 0..ALTERNATIONS {
        let mut weights = Weights::new(&out, at_rest);
        for &t in &looked_at {
            weights.add(t, &track[t]);
        }
        influences = weights.solve();
        move_bones(&mut out.motion, track, at_rest, &influences);
        out = with_centers(out.motion, at_rest, &influences);
    }
    out
}

/// The bones with each one's center, the weighted mean of what it moves at rest.
fn with_centers(motion: Vec<Vec<Rigid>>, at_rest: &[DVec3], influences: &[Influence]) -> Bones {
    let bones = motion[0].len();
    let mut sums = vec![(DVec3::ZERO, 0.0); bones];
    for (p, influence) in at_rest.iter().zip(influences) {
        for &(b, w) in influence {
            sums[b].0 += *p * w;
            sums[b].1 += w;
        }
    }
    let middle = at_rest.iter().sum::<DVec3>() / at_rest.len() as f64;
    let used: Vec<bool> = sums.iter().map(|s| s.1 > 1e-9).collect();
    let center = |&(p, w): &(DVec3, f64)| if w > 1e-9 { p / w } else { middle };
    Bones {
        motion,
        centers: sums.iter().map(center).collect(),
        used,
    }
}

/// The start: k-means over each primitive's positions in `frames`, with half its rest
/// position beside them, so that what moves together and lies together shares a bone.
fn clusters(track: &[Vec<DVec3>], frames: &[usize], rest: &[DVec3], bones: usize) -> Vec<usize> {
    let n = rest.len();
    if bones == n {
        return (0..n).collect();
    }
    let per_frame = 1.0 / (frames.len() as f64).sqrt();
    let features: Vec<Vec<f32>> = par_map(n, |i| {
        let moving = frames.iter().map(|&t| track[t][i] * per_frame);
        let all = moving.chain([rest[i] * 0.5]);
        all.flat_map(|p| p.as_vec3().to_array()).collect()
    });
    let distance =
        |a: &[f32], b: &[f32]| -> f32 { a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum() };
    // The k-means++ start: each center drawn in proportion to its squared distance from
    // those before it.
    let mut rng = Rng::new(SEED);
    let mut centers = vec![features[rng.below(n)].clone()];
    let mut nearest = vec![f32::INFINITY; n];
    while centers.len() < bones {
        let last = &centers[centers.len() - 1];
        nearest = par_map(n, |i| nearest[i].min(distance(&features[i], last)));
        let total: f64 = nearest.iter().map(|&d| f64::from(d)).sum();
        let mut left = rng.unit() * total;
        let drawn = nearest.iter().position(|&d| {
            left -= f64::from(d);
            left < 0.0
        });
        // Every primitive stands on a center already: the other bones stay empty.
        let Some(i) = drawn else { break };
        centers.push(features[i].clone());
    }
    let mut labels = vec![usize::MAX; n];
    for _ in 0..CLUSTER_ROUNDS {
        let new = par_map(n, |i| {
            let near = centers.iter().map(|c| distance(&features[i], c));
            let best = near.enumerate().min_by(|a, b| a.1.total_cmp(&b.1));
            best.map_or(0, |(b, _)| b)
        });
        if new == labels {
            break;
        }
        labels = new;
        let mut sums = vec![(vec![0.0f64; features[0].len()], 0usize); centers.len()];
        for (feature, &b) in features.iter().zip(&labels) {
            for (s, &x) in sums[b].0.iter_mut().zip(feature) {
                *s += f64::from(x);
            }
            sums[b].1 += 1;
        }
        for (center, (sum, count)) in centers.iter_mut().zip(&sums) {
            if *count > 0 {
                *center = sum.iter().map(|s| (s / *count as f64) as f32).collect();
            }
        }
    }
    labels
}

/// What a bone moves, the same in every frame.
struct Load {
    /// The primitives and their weights.
    members: Vec<(usize, f64)>,
    /// Σ w².
    mass: f64,
    /// The mean rest position, weighted by w².
    center: DVec3,
    /// Σ w² · |p − center|².
    spread: f64,
}

/// One rigid fit per bone and frame: each bone in turn takes the motion that best carries
/// what the other bones leave of its primitives' positions. A bone that moves nothing keeps
/// its motion.
fn move_bones(
    motion: &mut Vec<Vec<Rigid>>,
    track: &[Vec<DVec3>],
    at_rest: &[DVec3],
    influences: &[Influence],
) {
    let mut members = vec![Vec::new(); motion[0].len()];
    for (i, influence) in influences.iter().enumerate() {
        for &(b, w) in influence {
            if w > 0.0 {
                members[b].push((i, w));
            }
        }
    }
    let loads: Vec<Load> = members
        .into_iter()
        .map(|members| {
            let mass: f64 = members.iter().map(|(_, w)| w * w).sum();
            let sum: DVec3 = members.iter().map(|&(i, w)| at_rest[i] * (w * w)).sum();
            let center = sum / mass.max(f64::MIN_POSITIVE);
            let spread = |&(i, w): &(usize, f64)| w * w * at_rest[i].distance_squared(center);
            Load {
                spread: members.iter().map(spread).sum(),
                members,
                mass,
                center,
            }
        })
        .collect();
    *motion = par_map(track.len(), |t| {
        let mut maps = motion[t].clone();
        let mut placed: Vec<DVec3> = at_rest
            .iter()
            .zip(influences)
            .map(|(&p, influence)| influence.iter().map(|&(b, w)| maps[b].apply(p) * w).sum())
            .collect();
        for (map, load) in maps.iter_mut().zip(&loads) {
            if load.members.is_empty() {
                continue;
            }
            let old = *map;
            // Where this bone alone would have to carry the primitive.
            let goal = |i: usize| old.apply(at_rest[i]) + (track[t][i] - placed[i]) * STEP;
            let sum: DVec3 = load.members.iter().map(|&(i, w)| goal(i) * (w * w)).sum();
            let middle = sum / load.mass;
            // The least rotation where the primitives leave it open: one, two, or a line.
            let hold = 1e-6 * load.spread + f64::MIN_POSITIVE;
            let mut m = DMat3::from_diagonal(DVec3::splat(hold));
            for &(i, w) in &load.members {
                let (a, b) = (goal(i) - middle, (at_rest[i] - load.center) * (w * w));
                m += DMat3::from_cols(a * b.x, a * b.y, a * b.z);
            }
            let turn = DMat3::from_quat(fitted_rotation(&m));
            *map = Rigid {
                turn,
                shift: middle - turn * load.center,
            };
            for &(i, w) in &load.members {
                placed[i] += (map.apply(at_rest[i]) - old.apply(at_rest[i])) * w;
            }
        }
        maps
    });
}

/// The products of the candidate bones' errors, summed over the frames seen so far: the
/// lower triangle, row by row.
type Gram = [f64; NEAREST * (NEAREST + 1) / 2];

/// The weights of a set of primitives, found from one frame at a time: what is kept per
/// primitive doesn't grow with the frames.
pub(super) struct Weights<'a> {
    bones: &'a Bones,
    at_rest: &'a [DVec3],
    /// How many candidates each primitive has.
    candidates: usize,
    nearest: Vec<[u16; NEAREST]>,
    grams: Vec<Gram>,
}

impl<'a> Weights<'a> {
    /// The candidates: the bones whose centers are nearest at rest, among those in use.
    pub(super) fn new(bones: &'a Bones, at_rest: &'a [DVec3]) -> Self {
        let used: Vec<usize> = (0..bones.used.len()).filter(|&b| bones.used[b]).collect();
        let candidates = used.len().min(NEAREST);
        let nearest = par_map(at_rest.len(), |i| {
            let mut near: Vec<(f64, usize)> = used
                .iter()
                .map(|&b| (bones.centers[b].distance_squared(at_rest[i]), b))
                .collect();
            near.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            std::array::from_fn(|k| near.get(k).map_or(0, |&(_, b)| b as u16))
        });
        Weights {
            bones,
            at_rest,
            candidates,
            nearest,
            grams: vec![[0.0; NEAREST * (NEAREST + 1) / 2]; at_rest.len()],
        }
    }

    /// Takes frame `t`, where the primitives stand at `goals`.
    pub(super) fn add(&mut self, t: usize, goals: &[DVec3]) {
        let maps = &self.bones.motion[t];
        self.grams = par_map(self.at_rest.len(), |i| {
            let mut gram = self.grams[i];
            let mut errors = [DVec3::ZERO; NEAREST];
            let mut at = 0;
            for a in 0..self.candidates {
                let map = &maps[usize::from(self.nearest[i][a])];
                errors[a] = map.apply(self.at_rest[i]) - goals[i];
                for b in 0..=a {
                    gram[at] += errors[a].dot(errors[b]);
                    at += 1;
                }
            }
            gram
        });
    }

    /// Each primitive's four best bones and weights: the least-squares fit over the
    /// candidates, non-negative and summing to one, cut to its largest four and solved again.
    pub(super) fn solve(&self) -> Vec<Influence> {
        let k = self.candidates;
        par_map(self.at_rest.len(), |i| {
            let product = |a: usize, b: usize| {
                let (hi, lo) = (a.max(b), a.min(b));
                self.grams[i][hi * (hi + 1) / 2 + lo]
            };
            let all: Vec<usize> = (0..k).collect();
            let first = blend(&all, product);
            let mut order = all;
            order.sort_by(|&a, &b| first[b].total_cmp(&first[a]).then(a.cmp(&b)));
            order.truncate(4);
            let weights = blend(&order, product);
            let bone = |a: usize| usize::from(self.nearest[i][a]);
            let mut out = [(bone(order[0]), 0.0); 4];
            for (slot, (&a, &w)) in out.iter_mut().zip(order.iter().zip(&weights)) {
                *slot = (bone(a), w);
            }
            out.sort_by(|a, b| b.1.total_cmp(&a.1));
            out
        })
    }
}

/// The weights x ≥ 0, Σ x = 1, that make xᵀ G x small, G the `product`s of the candidates in
/// `of`: solved without the sign first, then with the negative ones pushed to 0.
fn blend(of: &[usize], product: impl Fn(usize, usize) -> f64) -> [f64; NEAREST] {
    let k = of.len();
    let trace: f64 = of.iter().map(|&a| product(a, a)).sum();
    let mut g = [[0.0; NEAREST]; NEAREST];
    for (i, &a) in of.iter().enumerate() {
        for (j, &b) in of.iter().enumerate() {
            g[i][j] = product(a, b);
        }
        g[i][i] += RIDGE * trace / k as f64 + f64::MIN_POSITIVE.sqrt();
    }
    let mut x = solve_ones(&g, k);
    for _ in 0..3 {
        let mut pushed = g;
        for i in 0..k {
            if x[i] <= 0.0 {
                pushed[i][i] += PUSH * trace;
            }
        }
        x = solve_ones(&pushed, k);
    }
    let sum: f64 = x.iter().map(|w| w.max(0.0)).sum();
    x.map(|w| w.max(0.0) / sum)
}

/// G⁻¹ 1 over its sum, for the leading k × k block of a positive definite G (Cholesky).
fn solve_ones(g: &[[f64; NEAREST]; NEAREST], k: usize) -> [f64; NEAREST] {
    let mut l = [[0.0; NEAREST]; NEAREST];
    for i in 0..k {
        for j in 0..=i {
            let rest = g[i][j] - (0..j).map(|m| l[i][m] * l[j][m]).sum::<f64>();
            l[i][j] = if i == j {
                rest.max(g[i][i] * 1e-15).sqrt()
            } else {
                rest / l[j][j]
            };
        }
    }
    let mut x = [0.0; NEAREST];
    for i in 0..k {
        x[i] = (1.0 - (0..i).map(|m| l[i][m] * x[m]).sum::<f64>()) / l[i][i];
    }
    for i in (0..k).rev() {
        x[i] = (x[i] - (i + 1..k).map(|m| l[m][i] * x[m]).sum::<f64>()) / l[i][i];
    }
    let sum: f64 = x.iter().sum();
    x.map(|w| w / sum)
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::math::DQuat;

    /// `n` points in a 1 × 2 × 1 block.
    fn block(n: usize) -> Vec<DVec3> {
        let mut rng = Rng::new(1);
        let mut point = || DVec3::new(rng.unit(), 2.0 * rng.unit(), rng.unit());
        (0..n).map(|_| point()).collect()
    }

    fn worst(bones: &Bones, track: &[Vec<DVec3>], influences: &[Influence]) -> f64 {
        let at_rest = &track[0];
        let placed = |t: usize, i: usize| -> DVec3 {
            let own = influences[i].iter();
            own.map(|&(b, w)| bones.motion[t][b].apply(at_rest[i]) * w)
                .sum()
        };
        (0..track.len())
            .flat_map(|t| (0..at_rest.len()).map(move |i| (t, i)))
            .map(|(t, i)| placed(t, i).distance(track[t][i]))
            .fold(0.0, f64::max)
    }

    fn weights(bones: &Bones, track: &[Vec<DVec3>]) -> Vec<Influence> {
        let mut w = Weights::new(bones, &track[0]);
        for t in weight_frames(track.len()) {
            w.add(t, &track[t]);
        }
        w.solve()
    }

    // Two halves that turn apart: two bones carry them exactly.
    #[test]
    fn two_rigid_parts_take_two_bones() {
        let rest = block(400);
        let track: Vec<Vec<DVec3>> = (0..60)
            .map(|t| {
                let turn = DQuat::from_rotation_z(0.03 * f64::from(t));
                let part = |p: &DVec3| {
                    if p.y > 1.0 {
                        turn * *p
                    } else {
                        *p - DVec3::X * 0.01
                    }
                };
                rest.iter().map(part).collect()
            })
            .map(|mut frame: Vec<DVec3>| {
                frame.iter_mut().for_each(|p| *p += DVec3::Y);
                frame
            })
            .collect();
        let bones = fit(&track, 0, 2);
        let error = worst(&bones, &track, &weights(&bones, &track));
        assert!(error < 1e-3, "{error}");
    }

    // Fewer primitives than bones: one bone each, which carries it anywhere.
    #[test]
    fn a_few_primitives_take_a_bone_each() {
        let rest = block(3);
        let away = |t: f64, i: usize| rest[i] + DVec3::new(t, t * i as f64, -t);
        let track: Vec<Vec<DVec3>> = (0..4)
            .map(|t| (0..3).map(|i| away(f64::from(t), i)).collect())
            .collect();
        let bones = fit(&track, 0, 128);
        assert_eq!(bones.centers.len(), 3);
        let error = worst(&bones, &track, &weights(&bones, &track));
        assert!(error < 2e-2, "{error}");
    }

    // Primitives that never move, all at one place: no bone moves, no weight is lost.
    #[test]
    fn still_primitives_stay() {
        let track = vec![vec![DVec3::ONE; 20]; 3];
        let bones = fit(&track, 1, 4);
        let influences = weights(&bones, &track);
        assert!(worst(&bones, &track, &influences) < 1e-12);
        for influence in influences {
            let sum: f64 = influence.iter().map(|(_, w)| w).sum();
            assert!((sum - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn weight_frames_are_even_and_hold_both_ends() {
        assert_eq!(weight_frames(2), [0, 1]);
        assert_eq!(weight_frames(9), (0..9).collect::<Vec<_>>());
        let many = weight_frames(1000);
        assert_eq!((many.len(), many[0], many[44]), (45, 0, 999));
        assert!(many.windows(2).all(|w| w[0] < w[1]));
    }
}
