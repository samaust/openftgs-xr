// SPDX-License-Identifier: Apache-2.0

//! I-25 (`cpu`; source of truth §1.5 Library, Sources and Scene files, §1.6, E19, D-31, D-64,
//! Q-477): a skinned clip in a directory, in an HTTP index that names its kind and in an HTML
//! page that doesn't: listed as a clip with its duration and frame count, loaded, played,
//! looped, stepped by its own frame, held outside its span, and saved in a scene.

use crate::support;

use bevy::prelude::*;
use ftgsxr_app::{
    EntryState, InstanceAction, Intent, Library, LibraryCommand, LoadedModel, PersistCommand,
    Playback, PlaybackCommand, SplatTime, scene_from_world,
};
use ftgsxr_core::{EndRule, LoopMode, ModelKind, Pose};
use ftgsxr_io::{EntryKind, ListingFlavor, SourceSpec};
use ftgsxr_testkit::{fixtures_dir, layer_messages};
use support::{FRAME, StubPlatform, TestApp};

const TOL: f64 = 1e-6;

/// The three sources that offer `clip/two.safetensors`.
#[derive(Clone, Copy, Debug)]
enum From {
    Directory,
    Index,
    Html,
}

/// The app with the source added, once the clip is listed with its header's information;
/// the entry's index.
fn listed(name: &str, from: From) -> (TestApp, usize) {
    listed_in(TestApp::new(name), from)
}

fn listed_in(mut t: TestApp, from: From) -> (TestApp, usize) {
    let (kind, location, flavor) = match from {
        From::Directory => (
            "dir",
            fixtures_dir().join("clip").to_string_lossy().into_owned(),
            None,
        ),
        From::Index => ("http", t.server.url_of("clip/"), Some(ListingFlavor::Index)),
        From::Html => ("http", t.server.url_of("clip/"), Some(ListingFlavor::Html)),
    };
    t.command(LibraryCommand::AddSource(SourceSpec {
        kind: kind.into(),
        location,
        name: "clips".into(),
        flavor,
    }));
    let find = |lib: &Library| {
        lib.entries
            .iter()
            .position(|e| e.source == 1 && e.entry.name == "two" && e.info.is_some())
    };
    let ok = t.until(2000, |app| {
        find(app.world().resource::<Library>()).is_some()
    });
    assert!(ok, "{from:?}: the clip's information arrives");
    let i = find(t.app.world().resource::<Library>()).unwrap();
    (t, i)
}

/// The listed clip loaded: its instance.
fn loaded(name: &str, from: From) -> (TestApp, Entity) {
    let (mut t, entry) = listed(name, from);
    t.command(LibraryCommand::Load {
        entry,
        reduce: false,
    });
    let ok = t.until(2000, |app| {
        app.world_mut()
            .query::<(&LoadedModel, &SplatTime)>()
            .iter(app.world())
            .count()
            == 1
    });
    assert!(ok, "{from:?}: the clip loads");
    let e = instance(&mut t);
    (t, e)
}

fn instance(t: &mut TestApp) -> Entity {
    let mut q = t
        .app
        .world_mut()
        .query_filtered::<Entity, With<LoadedModel>>();
    q.single(t.app.world()).unwrap()
}

fn play(t: &mut TestApp, c: PlaybackCommand) {
    t.app.world_mut().write_message(Intent::Playback(c));
}

fn clock_t(t: &TestApp) -> f64 {
    t.app.world().resource::<Playback>().clock.time()
}

fn time(t: &TestApp, e: Entity) -> SplatTime {
    *t.app.world().get::<SplatTime>(e).unwrap()
}

#[test]
fn i25_a_clip_is_listed_with_its_kind_duration_and_frames() {
    for from in [From::Directory, From::Index, From::Html] {
        let (t, i) = listed(&format!("i25_list_{from:?}"), from);
        let e = &t.app.world().resource::<Library>().entries[i];
        assert_eq!(e.entry.kind, EntryKind::Clip, "{from:?}");
        assert_eq!(e.state, EntryState::Listed);
        let info = e.info.as_ref().unwrap();
        let kind = ModelKind::Clip {
            frame_rate: 8.0,
            frames: 9,
        };
        assert_eq!((info.kind, info.n), (kind, 400), "{from:?}");
        assert_eq!((info.time.tau0, info.time.tau1), (1.5, 2.5));
        // The header alone is read (§1.5): two ranges of the file, never the whole of it.
        let size = std::fs::metadata(fixtures_dir().join("clip/two.safetensors"))
            .unwrap()
            .len();
        let sent: u64 = t
            .server
            .requests()
            .iter()
            .filter(|r| r.path == "/clip/two.safetensors")
            .map(|r| r.body_bytes)
            .sum();
        assert!(sent < size, "{from:?}: {sent} of {size} bytes");
    }
}

// The state "loaded" follows the upload, so it needs a device.
#[test]
#[ignore = "gpu"]
fn gpu_i25_a_listed_clip_becomes_loaded() {
    let _layer = layer_messages(); // R-16, Q-105
    let (mut t, entry) = listed_in(TestApp::gpu("i25_gpu"), From::Html);
    t.command(LibraryCommand::Load {
        entry,
        reduce: false,
    });
    let state = |app: &App| {
        app.world().resource::<Library>().entries[entry]
            .state
            .clone()
    };
    let ok = t.until(2000, |app| matches!(state(app), EntryState::Loaded(_)));
    assert!(ok, "{:?}", state(&t.app));
    let e = instance(&mut t);
    assert_eq!(state(&t.app), EntryState::Loaded(e));
    assert_eq!(
        t.app.world().get::<Visibility>(e),
        Some(&Visibility::Visible)
    );
}

#[test]
fn i25_a_clip_plays_loops_and_steps_by_its_own_frame() {
    for from in [From::Directory, From::Index, From::Html] {
        let (mut t, e) = loaded(&format!("i25_play_{from:?}"), from);
        let dt = FRAME.as_secs_f64();
        assert!((t.app.world().resource::<Playback>().clock.length() - 1.0).abs() < TOL);
        play(&mut t, PlaybackCommand::Pause);
        play(&mut t, PlaybackCommand::Seek(0.25));
        t.frames(1);
        assert!((time(&t, e).tau - 1.75).abs() < TOL);
        play(&mut t, PlaybackCommand::Play);
        t.frames(6);
        assert!((clock_t(&t) - (0.25 + 6.0 * dt)).abs() < TOL, "{from:?}");
        assert!((time(&t, e).tau - (1.75 + 6.0 * dt)).abs() < TOL);
        // Looped: three frames before the end, six frames wrap to three after the start.
        play(&mut t, PlaybackCommand::Loop(LoopMode::Loop));
        play(&mut t, PlaybackCommand::Seek(1.0 - 3.0 * dt));
        t.frames(6);
        assert!((clock_t(&t) - 3.0 * dt).abs() < TOL, "{}", clock_t(&t));
        assert!((time(&t, e).tau - (1.5 + 3.0 * dt)).abs() < TOL);
        // §1.6: a step is the clip's own frame, 1/8 s.
        play(&mut t, PlaybackCommand::Pause);
        play(&mut t, PlaybackCommand::Seek(0.25));
        play(&mut t, PlaybackCommand::StepFrames(1));
        t.frames(1);
        assert!((clock_t(&t) - 0.375).abs() < TOL, "{}", clock_t(&t));
        play(&mut t, PlaybackCommand::StepFrames(-2));
        t.frames(1);
        assert!((clock_t(&t) - 0.125).abs() < TOL, "{}", clock_t(&t));
    }
}

// E19 clamps, so §1.6's "extrapolate" acts as "hold": no time outside the span, no badge.
#[test]
fn i25_a_clip_holds_under_the_extrapolate_rule() {
    let (mut t, e) = loaded("i25_hold", From::Directory);
    let rule = EndRule::Extrapolate;
    play(&mut t, PlaybackCommand::Pause);
    play(&mut t, PlaybackCommand::EndRule { instance: e, rule });
    let offset_s = 0.5;
    play(
        &mut t,
        PlaybackCommand::Offset {
            instance: e,
            offset_s,
        },
    );
    for (seek, tau) in [(0.0, 1.5), (1.0, 2.0), (1.5, 2.5)] {
        play(&mut t, PlaybackCommand::Seek(seek));
        t.frames(2);
        let want = SplatTime {
            tau,
            extrapolating: false,
        };
        assert_eq!(time(&t, e), want, "T = {seek}");
    }
}

#[test]
fn i25_a_scene_restores_a_clip() {
    for from in [From::Directory, From::Index, From::Html] {
        let (mut t, e) = loaded(&format!("i25_scene_{from:?}"), from);
        let pose = Pose {
            translation: Vec3::new(0.5, 0.25, -1.0),
            rotation: Quat::from_rotation_y(0.3),
            scale: 2.0,
        };
        *t.app.world_mut().get_mut::<Transform>(e).unwrap() = Transform {
            translation: pose.translation,
            rotation: pose.rotation,
            scale: Vec3::splat(pose.scale),
        };
        let offset_s = 0.125;
        play(
            &mut t,
            PlaybackCommand::Offset {
                instance: e,
                offset_s,
            },
        );
        play(&mut t, PlaybackCommand::Pause);
        play(&mut t, PlaybackCommand::Seek(0.5));
        t.frames(2);
        let before = scene_from_world(t.app.world());
        assert_eq!(before.models.len(), 1);
        let w = t.app.world_mut();
        w.write_message(PersistCommand::SaveScene("clip".into()));
        t.frames(1);
        t.command(LibraryCommand::UnloadAll);
        t.frames(2);
        let w = t.app.world_mut();
        w.write_message(PersistCommand::LoadScene("clip".into()));
        let ok = t.until(2000, |app| {
            app.world_mut()
                .query::<(&LoadedModel, &SplatTime)>()
                .iter(app.world())
                .count()
                == 1
        });
        assert!(ok, "{from:?}: the scene loads the clip");
        t.frames(3);
        let after = scene_from_world(t.app.world());
        assert_eq!(after.models, before.models, "{from:?}");
        assert_eq!(after.models[0].pose, pose);
        assert_eq!(after.clock, before.clock);
        let e = instance(&mut t);
        assert!((time(&t, e).tau - 1.875).abs() < TOL);
    }
}

// A soundtrack beside the clip is found as beside any model (§1.10).
#[test]
fn i25_a_clip_finds_its_audio_sidecar() {
    let dir = support::scratch("i25_audio_models");
    let _ = std::fs::remove_dir_all(&dir);
    let platform = StubPlatform::new(&dir);
    let models = dir.join("models");
    std::fs::create_dir_all(&models).unwrap();
    let clip = models.join("two.safetensors");
    std::fs::copy(fixtures_dir().join("clip/two.safetensors"), &clip).unwrap();
    // The stub decodes any non-empty file.
    std::fs::write(models.join("two.wav"), b"RIFF").unwrap();
    let mut t = TestApp::on("i25_audio", platform);
    t.command(LibraryCommand::LoadRef(ftgsxr_app::ModelRef::File(clip)));
    let audio = t.audio.clone();
    assert!(
        t.until(600, |_| audio.sinks().len() == 1),
        "the clip's soundtrack plays"
    );
    let e = instance(&mut t);
    let intent = Intent::Instance {
        instance: e,
        action: InstanceAction::Unload,
    };
    t.app.world_mut().write_message(intent);
    t.frames(2);
    assert!(t.audio.sinks().is_empty());
}
