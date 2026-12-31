// SPDX-License-Identifier: Apache-2.0

//! The synthetic skinned clip that B-10 and Dv-15 play (§3.4, §3.5, §1.12 P-6; Q-486):
//! two moving figures side by side, their primitives flat discs on the figures' skin.
// Q-486

use std::f32::consts::TAU;

use ftgsxr_core::{Aabb, ClipObject, Model, ModelKind, Quat, Skin, TimeSpan, Vec3};

/// The clip's frames and rate: 80 at 24 frames a second.
const FRAMES: u32 = 80;
const FPS: f64 = 24.0;
/// The range a bone's position is stored over, metres per axis.
const RANGE: [f32; 2] = [-2.0, 2.0];

/// A figure's part: a capsule from `a`, its joint, to `b`, which is one bone.
struct Part {
    a: Vec3,
    b: Vec3,
    radius: f32,
    /// The part it hangs on.
    parent: Option<usize>,
    /// The turn about the joint at its widest, radians, about x and about z.
    swing: [f32; 2],
}

/// A figure 1.7 m tall, the parents first.
fn figure() -> Vec<Part> {
    let part = |a: [f32; 3], b: [f32; 3], radius, parent, swing| Part {
        a: a.into(),
        b: b.into(),
        radius,
        parent,
        swing,
    };
    let mut parts = vec![
        part([0.0, 0.9, 0.0], [0.0, 1.35, 0.0], 0.14, None, [0.1, 0.15]),
        part([0.0, 1.5, 0.0], [0.0, 1.6, 0.0], 0.1, Some(0), [0.2, 0.2]),
    ];
    for side in [-1.0, 1.0] {
        let at = |x: f32, y, z| [side * x, y, z];
        let (shoulder, elbow) = (at(0.19, 1.38, 0.0), at(0.4, 1.2, 0.0));
        let arm = parts.len();
        parts.push(part(shoulder, elbow, 0.045, Some(0), [0.6, 0.5]));
        let wrist = at(0.55, 1.05, 0.1);
        parts.push(part(elbow, wrist, 0.035, Some(arm), [0.8, 0.0]));
        let (hip, knee) = (at(0.09, 0.88, 0.0), at(0.11, 0.48, 0.0));
        parts.push(part(hip, knee, 0.075, Some(0), [side * 0.5, 0.1]));
        let ankle = at(0.11, 0.05, 0.0);
        parts.push(part(knee, ankle, 0.05, Some(arm + 2), [0.4, 0.0]));
    }
    parts
}

/// Numbers in \[0, 1): SplitMix64, by its published constants.
struct Draw(u64);

impl Draw {
    fn unit(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// A point of the capsule's skin, uniform by area, and its outward normal: the height
/// along the axis is uniform on the caps as on the side (Archimedes).
fn skin_point(p: &Part, draw: &mut Draw) -> (Vec3, Vec3) {
    let along = p.b - p.a;
    let (length, axis) = (along.length(), along.normalize());
    let s = draw.unit() * (length + 2.0 * p.radius) - p.radius;
    let core = s.clamp(0.0, length);
    let up = (s - core) / p.radius;
    let (side, turn) = (axis.any_orthonormal_vector(), TAU * draw.unit());
    let around = Quat::from_axis_angle(axis, turn) * side;
    let normal = up * axis + (1.0 - up * up).max(0.0).sqrt() * around;
    (p.a + core * axis + p.radius * normal, normal)
}

/// The distance from `x` to the capsule's skin.
fn distance(p: &Part, x: Vec3) -> f32 {
    let along = p.b - p.a;
    let s = ((x - p.a).dot(along) / along.length_squared()).clamp(0.0, 1.0);
    ((x - p.a - s * along).length() - p.radius).abs()
}

/// The four nearest parts and their weights times 255, which sum to 255.
fn influences(parts: &[Part], x: Vec3) -> ([u16; 4], [u8; 4]) {
    let mut near: Vec<(usize, f32)> = parts.iter().map(|p| distance(p, x)).enumerate().collect();
    near.sort_by(|a, b| a.1.total_cmp(&b.1));
    let weight = |k: usize| (near[k].1 + 0.01).powi(-2);
    let sum: f32 = (0..4).map(weight).sum();
    let mut codes: [i32; 4] = std::array::from_fn(|k| (255.0 * weight(k) / sum).round() as i32);
    codes[0] += 255 - codes.iter().sum::<i32>();
    (
        std::array::from_fn(|k| near[k].0 as u16),
        codes.map(|c| c as u8),
    )
}

/// Each part's rotation and its center's position at `phase` of the loop.
fn pose(parts: &[Part], phase: f32) -> Vec<(Quat, Vec3)> {
    // x ↦ r x + t for each part, its parent's first.
    let mut maps: Vec<(Quat, Vec3)> = Vec::new();
    for (i, p) in parts.iter().enumerate() {
        let swing = (TAU * phase + i as f32).sin();
        let turn =
            Quat::from_rotation_x(swing * p.swing[0]) * Quat::from_rotation_z(swing * p.swing[1]);
        let step = Vec3::new(0.08 * (TAU * phase).sin(), 0.0, 0.0);
        let (r, t) = p.parent.map_or((Quat::IDENTITY, step), |up| maps[up]);
        maps.push((r * turn, r * (p.a - turn * p.a) + t));
    }
    let centers = parts.iter().map(|p| (p.a + p.b) / 2.0);
    let placed = maps.iter().zip(centers).map(|(&(r, t), c)| (r, r * c + t));
    placed.collect()
}

/// A skinned clip of `n` primitives in all: two figures 1.7 m tall and 0.6 m apart, the
/// second turned to face away, each of 10 parts that swing about their joints. The
/// primitives are uniform on the figures' skin: discs of σ = √(area / n) along it and a
/// tenth of that across, so the figures stay covered alike at every `n`, as an import
/// merged down to `n` keeps its area; opacity 0.6 to 0.99, SH degree 0.
// Q-486
pub fn two_figures(n: usize) -> Model {
    let parts = figure();
    let area = |p: &Part| TAU * p.radius * ((p.b - p.a).length() + 2.0 * p.radius);
    let total: f32 = parts.iter().map(area).sum();
    let sigma = (2.0 * total / n as f32).sqrt();
    let counts = [n - n / 2, n / 2];
    let stand = [
        (Quat::IDENTITY, Vec3::new(-0.3, 0.0, 0.0)),
        (Quat::from_rotation_y(TAU / 2.0), Vec3::new(0.3, 0.0, 0.0)),
    ];
    let mut draw = Draw(15);
    // The exchange fixtures' conventions and a row for each primitive.
    let mut m = ftgsxr_testkit::random_model(15, n, 0);
    let zero = Aabb {
        min: Vec3::ZERO,
        max: Vec3::ZERO,
    };
    let mut skin = Skin {
        objects: Vec::new(),
        bones: Vec::with_capacity(n),
        weights: Vec::with_capacity(n),
        center: Vec::new(),
        position: Vec::new(),
        rotation: Vec::new(),
        object_scale: vec![1.0; 2 * FRAMES as usize],
        position_bounds: [RANGE; 3],
        // `write_clip` computes the boxes.
        model_bounds: zero,
        content_bounds: zero,
        frame_rate: FPS,
        frames: FRAMES,
    };
    let mut row = 0;
    for (object, (turn, place)) in stand.into_iter().enumerate() {
        for _ in 0..counts[object] {
            let mut left = draw.unit() * total;
            let part = parts.iter().find(|p| {
                left -= area(p);
                left < 0.0
            });
            let (x, normal) = skin_point(part.unwrap_or(&parts[0]), &mut draw);
            let (bones, weights) = influences(&parts, x);
            let disc = turn * Quat::from_rotation_arc(Vec3::Z, normal);
            m.position[row] = (turn * x + place).to_array();
            m.rotation[row] = [disc.w, disc.x, disc.y, disc.z];
            m.scale[row] = [sigma, sigma, 0.1 * sigma];
            m.opacity[row] = 0.6 + 0.39 * draw.unit();
            skin.bones
                .push(bones.map(|b| b + (object * parts.len()) as u16));
            skin.weights.push(weights);
            row += 1;
        }
        let centers = parts.iter().map(|p| turn * ((p.a + p.b) / 2.0) + place);
        skin.center.extend(centers.map(|c| c.to_array()));
        skin.objects.push(ClipObject {
            name: ["left", "right"][object].to_owned(),
            gaussians: counts[object] as u32,
            bones: parts.len() as u32,
        });
    }
    for f in 0..FRAMES {
        let placed = pose(&parts, f as f32 / (FRAMES - 1) as f32);
        for (turn, place) in stand {
            for (r, t) in &placed {
                // The bone's turn in the figure's own axes, carried to where it stands.
                let q = turn * *r * turn.inverse();
                let [lo, hi] = RANGE;
                let code = |x: f32| ((x - lo) / (hi - lo) * 65535.0).round() as u16;
                skin.position.push((turn * *t + place).to_array().map(code));
                skin.rotation
                    .push([q.w, q.x, q.y, q.z].map(|x| (x * 32767.0).round() as i16));
            }
        }
    }
    m.time_center = vec![0.0; n];
    m.duration = vec![1.0; n];
    m.velocity = vec![[0.0; 3]; n];
    m.time = TimeSpan {
        tau0: 0.0,
        tau1: f64::from(FRAMES - 1) / FPS,
        time_unit: "s".to_owned(),
    };
    m.kind = ModelKind::Clip {
        frame_rate: FPS,
        frames: FRAMES,
    };
    m.skin = Some(skin);
    m
}
