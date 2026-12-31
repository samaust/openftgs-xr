// SPDX-License-Identifier: Apache-2.0

//! I-26 (`cpu`; source of truth §1.5 Several objects as one group, Poses, E10, E11, D-64): a
//! clip of two objects is one instance, whichever object a ray points at: one-hand and
//! two-hand grabs move both objects by the one pose, and its pose is saved, reloaded, fitted
//! and trimmed like any other instance's. The scene panel's list of the two names is the
//! dock's private test.

use crate::support::{Setup, TestApp};

use bevy::prelude::*;
use ftgsxr_app::{
    Grabbed, Hand, InstanceAction, Intent, LibraryCommand, LoadedModel, ModelRef, Poses,
    SettingsRes, SplatTime,
};
use ftgsxr_core::{Model, Pose, bones_at, open_model, quat_from_wxyz, skinned};
use ftgsxr_render::{SplatAsset, SplatModel};
use ftgsxr_testkit::fixtures_dir;

const TOL: f32 = 1e-4;

fn clip() -> Model {
    open_model(&fixtures_dir().join("clip/two.safetensors")).unwrap()
}

/// The mean of each object's visible primitives at τ₀, posed by E19, in model space.
fn centers(clip: &Model) -> [Vec3; 2] {
    let skin = clip.skin.as_ref().unwrap();
    let bones = bones_at(skin, clip.time.tau0, clip.time.tau0);
    let first = skin.objects[0].gaussians as usize;
    let mean = |rows: std::ops::Range<usize>| {
        let n = rows.len() as f32;
        rows.map(|i| {
            let q = quat_from_wxyz(clip.rotation[i]);
            skinned(skin, i, Vec3::from(clip.position[i]), q, &bones).0
        })
        .sum::<Vec3>()
            / n
    };
    [mean(0..first), mean(first..clip.len())]
}

fn loaded(t: &mut TestApp) -> Entity {
    let path = fixtures_dir().join("clip/two.safetensors");
    t.command(LibraryCommand::LoadRef(ModelRef::File(path)));
    let ok = t.until(600, |app| {
        app.world_mut()
            .query::<(&LoadedModel, &SplatTime)>()
            .iter(app.world())
            .count()
            == 1
    });
    assert!(ok, "the clip loads as one instance");
    t.frames(1);
    let mut q = t
        .app
        .world_mut()
        .query_filtered::<Entity, With<LoadedModel>>();
    q.single(t.app.world()).unwrap()
}

/// The app with the clip loaded, 2 m in front of the stage's origin.
fn app(name: &str) -> (TestApp, Entity) {
    let mut t = TestApp::new(name);
    // Free rotation: E11's rigid grabs.
    t.app
        .world_mut()
        .resource_mut::<SettingsRes>()
        .0
        .xr
        .keep_upright = false;
    let e = loaded(&mut t);
    let at = Transform::from_xyz(0.2, 1.0, -2.0).with_rotation(Quat::from_rotation_y(0.4));
    *t.app.world_mut().get_mut::<Transform>(e).unwrap() = at;
    t.frames(1);
    (t, e)
}

fn send(t: &mut TestApp, intents: &[Intent]) {
    for i in intents {
        t.app.world_mut().write_message(*i);
    }
    t.frames(2);
}

/// The instance's pose where it is drawn.
fn pose(t: &TestApp, e: Entity) -> Pose {
    let (s, rotation, translation) = t
        .app
        .world()
        .get::<GlobalTransform>(e)
        .unwrap()
        .to_scale_rotation_translation();
    Pose {
        translation,
        rotation,
        scale: s.x,
    }
}

fn at(translation: Vec3) -> Pose {
    Pose {
        translation,
        ..Pose::IDENTITY
    }
}

/// A hand 1.5 m along +z of `target`, its ray toward it, and its grab press.
fn grab(hand: Hand, target: Vec3) -> [Intent; 2] {
    let from = target + Vec3::Z * 1.5;
    [
        Intent::Pointer {
            hand,
            origin: from,
            dir: -Vec3::Z,
        },
        Intent::GrabBegin {
            hand,
            pose: at(from),
        },
    ]
}

/// Both objects stand at `want` of where they stood under `before`.
fn assert_moved(t: &TestApp, e: Entity, before: &Pose, want: impl Fn(Vec3) -> Vec3, what: &str) {
    let now = pose(t, e);
    for (o, c) in centers(&clip()).into_iter().enumerate() {
        let (got, want) = (now.transform_point(c), want(before.transform_point(c)));
        assert!(
            (got - want).length() < TOL,
            "{what}, object {o}: {got} against {want}"
        );
    }
}

#[test]
fn i26_a_grab_on_either_object_moves_both() {
    for o in 0..2 {
        let (mut t, e) = app(&format!("i26_one_hand_{o}"));
        let before = pose(&t, e);
        let target = before.transform_point(centers(&clip())[o]);
        send(&mut t, &grab(Hand::Right, target));
        assert!(matches!(
            t.app.world().get::<Grabbed>(e),
            Some(Grabbed::One { .. })
        ));
        // E11: the hand's motion H is the instance's, so it is both objects'.
        let h0 = target + Vec3::Z * 1.5;
        let r = Quat::from_rotation_x(20f32.to_radians());
        let delta = Vec3::new(0.3, 0.1, -0.2);
        let moved = Pose {
            translation: h0 + delta,
            rotation: r,
            scale: 1.0,
        };
        let hand = Hand::Right;
        send(&mut t, &[Intent::GrabMove { hand, pose: moved }]);
        let want = |p: Vec3| h0 + delta + r * (p - h0);
        assert_moved(&t, e, &before, want, "one hand");
        send(&mut t, &[Intent::GrabEnd { hand }]);
        assert_moved(&t, e, &before, want, "released");
    }
}

#[test]
fn i26_a_hand_on_each_object_scales_both() {
    two_hands("i26_two_hands", |c| c);
}

/// The clip is one instance (D-64), so where on it the hands hold makes no difference.
#[test]
fn i26_both_hands_on_one_object_scale_both() {
    two_hands("i26_two_hands_first", |[a, _]| [a, a + Vec3::X * 0.05]);
    two_hands("i26_two_hands_second", |[_, b]| [b, b + Vec3::X * 0.05]);
}

/// Grabs the clip where `hold` says, from the objects' centers in the world, and moves the
/// hands together, then apart.
fn two_hands(name: &str, hold: impl Fn([Vec3; 2]) -> [Vec3; 2]) {
    let (mut t, e) = app(name);
    let before = pose(&t, e);
    let targets = hold(centers(&clip()).map(|c| before.transform_point(c)));
    let mut begin = grab(Hand::Left, targets[0]).to_vec();
    begin.extend(grab(Hand::Right, targets[1]));
    send(&mut t, &begin);
    assert!(matches!(
        t.app.world().get::<Grabbed>(e),
        Some(Grabbed::Two { .. })
    ));
    let hands = targets.map(|p| p + Vec3::Z * 1.5);
    let p0 = pose(&t, e);
    let shift = Vec3::new(0.1, 0.2, 0.3);
    let moves =
        [(Hand::Left, hands[0]), (Hand::Right, hands[1])].map(|(hand, p)| Intent::GrabMove {
            hand,
            pose: at(p + shift),
        });
    send(&mut t, &moves);
    assert_moved(&t, e, &p0, |p| p + shift, "both hands moved together");
    let out = (hands[1] - hands[0]) * 0.25;
    let moves = [
        (Hand::Left, hands[0] + shift - out),
        (Hand::Right, hands[1] + shift + out),
    ]
    .map(|(hand, p)| Intent::GrabMove { hand, pose: at(p) });
    send(&mut t, &moves);
    // One similarity for both: the distance between the objects grew by the instance's scale.
    let now = pose(&t, e);
    assert!(now.scale > 1.2 * p0.scale, "{}", now.scale);
    let c = centers(&clip());
    let gap = |p: &Pose| (p.transform_point(c[1]) - p.transform_point(c[0])).length();
    assert!((gap(&now) / gap(&p0) - now.scale / p0.scale).abs() < TOL);
}

#[test]
fn i26_the_clips_pose_is_saved_and_loaded() {
    let (mut t, e) = app("i26_saved");
    let act = |t: &mut TestApp, e, action| {
        send(
            t,
            &[Intent::Instance {
                instance: e,
                action,
            }],
        );
    };
    let saved = pose(&t, e);
    act(&mut t, e, InstanceAction::SavePose);
    let poses = t.app.world().resource::<Poses>().0.clone();
    *t.app.world_mut().get_mut::<Transform>(e).unwrap() = Transform::IDENTITY;
    act(&mut t, e, InstanceAction::ResetPose);
    assert_moved(&t, e, &saved, |p| p, "reset");
    // Another session: the clip appears at its saved pose.
    let mut t = TestApp::with("i26_reloaded", Setup::default(), |app| {
        app.insert_resource(Poses(poses));
    });
    let e = loaded(&mut t);
    assert_moved(&t, e, &saved, |p| p, "reloaded");
}

#[test]
fn i26_a_fit_places_both_objects_in_one_box() {
    let (mut t, e) = app("i26_fit");
    let h = t.app.world().get::<SplatModel>(e).unwrap().0.clone();
    let b = t
        .app
        .world()
        .resource::<Assets<SplatAsset>>()
        .get(&h)
        .unwrap()
        .content_bounds;
    let action = InstanceAction::Fit;
    send(
        &mut t,
        &[Intent::Instance {
            instance: e,
            action,
        }],
    );
    // §1.5 Poses: the file's content box, over every object and frame, is the one fitted.
    let p = pose(&t, e);
    assert!((p.scale * b.size().max_element() - 1.0).abs() < TOL);
    let c = p.transform_point(b.center());
    assert!(c.x.abs() < TOL && (c.z + 1.5).abs() < TOL, "{c}");
}
