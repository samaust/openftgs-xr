// SPDX-License-Identifier: Apache-2.0

//! The session's runs that play a model over its span (`Plan`): Dv-5, and a skinned
//! clip's Dv-15 and B-10.
//!
//! Dv-5 on the headset (§3.4 Dv-5, §1.12 P-1, P-3, P-4; Q-407, Q-438, Q-439): the
//! session benchmark `Dv-5`. In `quest-balanced`, with passthrough and occlusion on and
//! the governor off, the budget model loads as a held instance, its load timed from the
//! file's read to its `Uploaded` (B-5's span, per 10⁸ of the file's bytes); once the
//! device shows the setup the instance is posed each frame where the eyes' midpoint sees
//! it as orbit camera 0 does, and played at speed 1 over the model's span, every distinct
//! statistics block's f_gpu and sort time kept. The file holds P-1 on the largest f_gpu,
//! P-3 on the load and P-4 on the largest sort time (`protocol::conclude_dv5`); the host
//! judges them (Q-438).
//!
//! Dv-15 and B-10 (§3.4, §3.5, §1.12 P-6; Q-486) take the same steps with occlusion off:
//! the clip, fitted to 1 m, is held straight ahead of the eyes' midpoint and played once
//! at each of the run's distances, 2 m for Dv-15, which holds P-6 on the largest f_gpu,
//! 2 m then 0.5 m for B-10, which judges nothing (`protocol::conclude_clip`).
// Q-407, Q-438, Q-439, Q-486

use std::path::PathBuf;
use std::time::{Duration, Instant};

use bevy::log::{info, warn};
use bevy::prelude::{Entity, On, ResMut, Resource, World};
use ftgsxr_core::{ModelKind, Pose, hex, open_model};
use ftgsxr_io::Settings;
use ftgsxr_render::{FrameStats, SplatEvent, SplatStats, SplatTierState};

use super::protocol::{
    Observed, Play, Setup, View, ahead, conclude_clip, conclude_dv5, play_tau, steps, transplant,
    with,
};
use super::{
    LOAD_TIMEOUT, Prepared, REACH_TIMEOUT, SAVE_WAIT, SETTLE, WARM_UP, adapter, finish, head,
    place, reached, setup_json, spawn, tier_of, write,
};
use crate::benchmark::Measured;
use crate::benchmark::json::Json;
use crate::persist::SettingsRes;
use crate::ui::{HudData, XrDisplay};

/// Where a run holds its model.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Hold {
    /// Where orbit camera 0 sees it (Q-438).
    Orbit,
    /// Fitted to 1 m, straight ahead at this distance in metres (Q-486).
    Ahead(f64),
}

/// A run that plays its model, by its name in `SessionBench`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Plan {
    name: &'static str,
    /// Where the model is held; it is played once at each.
    holds: &'static [Hold],
    /// Whether the run is on a skinned clip, and takes no other model.
    on_clip: bool,
    /// Whether the figures are held against budgets; B-10's are only recorded.
    judged: bool,
}

/// The runs: Dv-5 (Q-438), and P-6's Dv-15 and B-10 on a skinned clip (Q-486).
// Q-438, Q-486
const PLANS: [Plan; 3] = [
    Plan {
        name: "Dv-5",
        holds: &[Hold::Orbit],
        on_clip: false,
        judged: true,
    },
    Plan {
        name: "Dv-15",
        holds: &[Hold::Ahead(2.0)],
        on_clip: true,
        judged: true,
    },
    Plan {
        name: "B-10",
        holds: &[Hold::Ahead(2.0), Hold::Ahead(0.5)],
        on_clip: true,
        judged: false,
    },
];

impl Plan {
    /// The run named `name`, if it plays its model.
    pub(super) fn named(name: &str) -> Option<Plan> {
        PLANS.into_iter().find(|p| p.name == name)
    }

    /// The setup: passthrough on, lighting off, the runtime's rate, and occlusion on for
    /// Dv-5 (§3.4), off for a clip (§1.12 P-6).
    fn setup(self) -> Setup {
        Setup {
            tier: TIER,
            sort: None,
            refresh_hz: None,
            occlusion: !self.on_clip,
            lighting: "off",
            view: View::Orbit,
        }
    }
}

/// The runs' tier (§3.4, §1.12 P-6).
const TIER: &str = "quest-balanced";
/// Frames the eyes draw before the load's clock starts (Q-439): after the session's
/// start and its warm-up, and a tier switch's new device (Q-239).
const SWITCH_FRAMES: u32 = 30;
/// Blocks arrive two frames late (Q-81): the play's first frames bring the warm-up's,
/// and it runs this many frames past τ₁ for its own last ones.
const LAG_FRAMES: u32 = 2;
/// How long the play may run past its span without a block before the run fails.
const PLAY_SLACK: Duration = Duration::from_secs(20);

/// The note on Dv-5's figures.
const NOTE: &str = "Dv-5 (Q-407, Q-438): the instance is posed each frame where the eyes' midpoint sees it as orbit camera 0 does and played at speed 1 over the model's span; every distinct statistics block of the play (the first two frames' blocks, the warm-up's, left out; two frames past the span's end kept) is judged: P-1 on frame_gpu_ms_max, the largest gpu_times_ms.total (f_gpu, Q-403), P-4 on frame_sort_ms_max, the largest gpu_times_ms.sort; blocks skipped while the GPU falls behind (Q-81) are not seen, so blocks may be fewer than frames";
/// The note on Dv-5's load time.
const LOAD_NOTE: &str = "Dv-5's load_s (Q-439) is one load in the running session (begun once both eyes have drawn 30 frames and 2 s more have passed), from the start of the file's read to the instance's Uploaded (read, parse, validate, pack on the task pool, upload at 64 MB per frame), against B-5's median of three on the headless device; the file was just read for its bounds, so the page cache may hold it and the time is a lower bound for a cold read (as B-5's)";
/// The note on Dv-15's and B-10's figures.
// Q-486
const CLIP_NOTE: &str = "the skinned clip, its content box's longest side fitted to 1 m, is held each frame straight ahead of the eyes' midpoint with the box's center at distance_m, and played once at speed 1 over its span at each distance; every distinct statistics block of a play (the first two frames' blocks, the warm-up's, left out; two frames past the span's end kept) counts in frame_gpu_ms_max and frame_gpu_ms_median, gpu_times_ms.total (f_gpu, Q-403); passthrough on, occlusion and lighting off, the governor off (Q-486)";
/// The note when the running tier was switched before the load.
const SWITCH_NOTE: &str = "the app started in another tier; the run switched to quest-balanced before the load's clock started";

/// Where the run is.
enum Phase {
    /// Frames drawn with both eyes since the tier was set (Q-439: the load starts
    /// in the running session, not during its start).
    Switch(u32),
    /// The eyes have drawn `SWITCH_FRAMES` frames; settling before the load.
    Ready(Instant),
    /// The load's clock runs since the read's start.
    Load(Instant),
    /// Uploaded; waiting until the device shows the setup.
    Reach(Instant),
    /// Reached, or moved to the next distance; settling.
    Settle(Instant),
    /// Warm-up frames at the hold's pose, τ₀.
    Warm(u32),
    /// Playing since the instant, this many frames so far.
    Play(Instant, u32),
    /// The settings are restored; the result waits for their save.
    Restore(Instant, Result<(), String>),
}

/// A run.
#[derive(Resource)]
pub(super) struct PlayRun {
    plan: Plan,
    /// The current one of the plan's holds.
    hold: usize,
    out: PathBuf,
    headset: Option<String>,
    path: PathBuf,
    model: Prepared,
    file_bytes: u64,
    saved: Settings,
    switched: bool,
    camera: Pose,
    phase: Phase,
    instance: Option<Entity>,
    uploaded: bool,
    failed: Option<String>,
    load_s: f64,
    last_block: Option<FrameStats>,
    /// The play's frames since τ₁.
    past: u32,
    play: Play,
    observed: Observed,
    measured: Measured,
}

pub(super) fn on_event(event: On<SplatEvent>, run: Option<ResMut<PlayRun>>) {
    let Some(mut r) = run else { return };
    match event.event() {
        SplatEvent::Uploaded { entity, .. } if Some(*entity) == r.instance => r.uploaded = true,
        SplatEvent::Failed { entity, error } if Some(*entity) == r.instance => {
            r.failed = Some(error.clone());
        }
        _ => {}
    }
}

/// Starts `plan` on the model at `path`: reads its figures (outside the load's span),
/// applies the setup's settings and tier.
pub(super) fn start(
    world: &mut World,
    plan: Plan,
    out: PathBuf,
    headset: Option<String>,
    path: PathBuf,
) {
    let model = match open_model(&path) {
        Ok(m) => m,
        Err(e) => return finish(world, Err(format!("{}: {}: {e}", e.code(), path.display()))),
    };
    if plan.on_clip && !matches!(model.kind, ModelKind::Clip { .. }) {
        let e = format!(
            "E-FILE-FORMAT: {}: {} is not a skinned clip",
            plan.name,
            path.display()
        );
        return finish(world, Err(e));
    }
    let file_bytes = match std::fs::metadata(&path) {
        Ok(m) => m.len(),
        Err(e) => return finish(world, Err(format!("E-IO: {}: {e}", path.display()))),
    };
    let prepared = Prepared {
        path: path.clone(),
        bytes: Vec::new(),
        label: Json::str(hex(&model.identity)),
        n: model.len(),
        bounds: model.content_bounds(),
        tau: (model.time.tau0, model.time.tau1),
    };
    drop(model);
    let camera = steps(
        View::Orbit,
        &prepared.bounds,
        prepared.tau.0,
        prepared.tau.1,
    )[0]
    .0;
    let s = plan.setup();
    let saved = world
        .get_resource::<SettingsRes>()
        .map(|s| s.0.clone())
        .unwrap_or_default();
    if let Some(mut settings) = world.get_resource_mut::<SettingsRes>() {
        let env = &mut settings.0.environment;
        env.mode = "passthrough".into();
        env.occlusion = s.occlusion;
        env.lighting_mode = s.lighting.into();
        settings.0.xr.refresh_rate = s.refresh_hz;
    }
    let tier = tier_of(TIER);
    let switched = world
        .get_resource::<SplatTierState>()
        .is_none_or(|t| t.tier.name != TIER);
    if switched {
        world.insert_resource(SplatTierState::of(&tier));
    } else if let Some(mut t) = world.get_resource_mut::<SplatTierState>()
        && t.sort_mode != tier.sort_mode
    {
        t.sort_mode = tier.sort_mode;
    }
    info!(
        "session bench {}: {} rows, {file_bytes} bytes from {}, span [{}, {}]{}",
        plan.name,
        prepared.n,
        path.display(),
        prepared.tau.0,
        prepared.tau.1,
        if switched { ", tier switched" } else { "" }
    );
    let r = PlayRun {
        plan,
        hold: 0,
        out,
        headset,
        path,
        model: prepared,
        file_bytes,
        saved,
        switched,
        camera,
        phase: Phase::Switch(0),
        instance: None,
        uploaded: false,
        failed: None,
        load_s: 0.0,
        last_block: None,
        past: 0,
        play: Play::default(),
        observed: Observed::default(),
        measured: Measured::default(),
    };
    world.insert_resource(r);
}

/// Starts the load's clock, reads the file and spawns the held instance (B-5's span
/// begins at the read, Q-439).
fn begin_load(world: &mut World) -> Phase {
    let started = Instant::now();
    let path = world.resource::<PlayRun>().path.clone();
    let bytes = match std::fs::read(&path) {
        Ok(b) => b,
        Err(e) => {
            restore(world, Err(format!("E-IO: {}: {e}", path.display())));
            return take_phase(world);
        }
    };
    let tau0 = world.resource::<PlayRun>().model.tau.0;
    let e = spawn(world, bytes, tau0);
    world.resource_mut::<PlayRun>().instance = Some(e);
    Phase::Load(started)
}

fn take_phase(world: &mut World) -> Phase {
    std::mem::replace(&mut world.resource_mut::<PlayRun>().phase, Phase::Warm(0))
}

/// Restores the settings the run changed, then waits for their save.
fn restore(world: &mut World, result: Result<(), String>) {
    let saved = world.resource::<PlayRun>().saved.clone();
    if let Some(mut settings) = world.get_resource_mut::<SettingsRes>() {
        settings.0.environment = saved.environment;
        settings.0.xr.refresh_rate = saved.xr.refresh_rate;
    }
    world.resource_mut::<PlayRun>().phase = Phase::Restore(Instant::now(), result);
}

/// Advances the run a frame.
pub(super) fn step(world: &mut World) {
    if let Some(e) = world.resource_mut::<PlayRun>().failed.take() {
        return restore(world, Err(format!("the model failed to load: {e}")));
    }
    let (plan, instance, tau) = {
        let r = world.resource::<PlayRun>();
        let tau = match r.phase {
            Phase::Play(since, _) => {
                play_tau(r.model.tau.0, r.model.tau.1, since.elapsed().as_secs_f64())
            }
            _ => r.model.tau.0,
        };
        (r.plan, r.instance, tau)
    };
    if let (Some(e), Some(head)) = (instance, head(world)) {
        let r = world.resource::<PlayRun>();
        let pose = match plan.holds[r.hold] {
            Hold::Orbit => transplant(head, r.camera),
            Hold::Ahead(distance) => ahead(head, &r.model.bounds, distance as f32),
        };
        place(world, e, pose, tau);
    }
    let block = world.get_resource::<SplatStats>().and_then(|s| s.0);
    let fresh = {
        let mut r = world.resource_mut::<PlayRun>();
        let fresh = block.filter(|b| r.last_block != Some(*b));
        if fresh.is_some() {
            r.last_block = block;
        }
        fresh
    };
    let phase = take_phase(world);
    let next = match phase {
        Phase::Switch(n) if n >= SWITCH_FRAMES => Phase::Ready(Instant::now()),
        Phase::Switch(n) if head(world).is_some() => Phase::Switch(n + 1),
        Phase::Switch(n) => Phase::Switch(n),
        Phase::Ready(since) if since.elapsed() >= SETTLE => begin_load(world),
        Phase::Ready(since) => Phase::Ready(since),
        Phase::Load(started) => {
            if world.resource::<PlayRun>().uploaded {
                let load_s = started.elapsed().as_secs_f64();
                world.resource_mut::<PlayRun>().load_s = load_s;
                info!("session bench {}: loaded in {load_s:.3} s", plan.name);
                Phase::Reach(Instant::now())
            } else if started.elapsed() > LOAD_TIMEOUT {
                let e = format!(
                    "the model did not upload within {} s",
                    LOAD_TIMEOUT.as_secs()
                );
                return restore(world, Err(e));
            } else {
                Phase::Load(started)
            }
        }
        Phase::Reach(since) => {
            let heads = head(world).is_some();
            match reached(world, &plan.setup()) {
                Ok(()) if heads => Phase::Settle(Instant::now()),
                result if since.elapsed() > REACH_TIMEOUT => {
                    let reason = match result {
                        Err(e) => e,
                        Ok(()) => "no eye camera".to_owned(),
                    };
                    return restore(world, Err(format!("setup not reached: {reason}")));
                }
                _ => Phase::Reach(since),
            }
        }
        Phase::Settle(since) if since.elapsed() >= SETTLE => Phase::Warm(0),
        Phase::Settle(since) => Phase::Settle(since),
        Phase::Warm(n) if n + 1 >= WARM_UP => Phase::Play(Instant::now(), 0),
        Phase::Warm(n) => Phase::Warm(n + 1),
        Phase::Play(since, frames) => return play_frame(world, since, frames, fresh),
        Phase::Restore(since, result) => {
            if since.elapsed() >= SAVE_WAIT {
                world.remove_resource::<PlayRun>();
                return finish(world, result);
            }
            Phase::Restore(since, result)
        }
    };
    world.resource_mut::<PlayRun>().phase = next;
}

/// One frame of the play: its block kept, the end after the span and the lag.
fn play_frame(world: &mut World, since: Instant, frames: u32, fresh: Option<FrameStats>) {
    let counters = world
        .get_resource::<HudData>()
        .map(|h| h.runtime_counters.clone())
        .unwrap_or_default();
    let display = world
        .get_resource::<XrDisplay>()
        .map(|d| (d.refresh_hz, [d.swapchain.x, d.swapchain.y]));
    let elapsed = since.elapsed().as_secs_f64();
    let frames = frames + 1;
    let mut r = world.resource_mut::<PlayRun>();
    let span = r.model.tau.1 - r.model.tau.0;
    if let Some(b) = fresh
        && frames > LAG_FRAMES
    {
        r.play.gpu_ms.push(f64::from(b.gpu_times_ms.total));
        r.play.sort_ms.push(f64::from(b.gpu_times_ms.sort));
        r.play.visible.push(b.visible_splats);
        if b.overflow {
            r.play.overflow_blocks += 1;
        }
    }
    for c in counters {
        let Some(v) = c.value else { continue };
        match r.observed.counters.iter_mut().find(|(p, ..)| *p == c.path) {
            Some((_, _, values)) => values.push(v),
            None => r.observed.counters.push((c.path, c.unit, vec![v])),
        }
    }
    if let Some((hz, size)) = display {
        r.observed.refresh_hz = hz;
        r.observed.swapchain = size;
    }
    r.play.frames = frames;
    // The frames past the span's end that bring its last blocks.
    if elapsed >= span {
        r.past += 1;
    }
    let (past, plan) = (r.past, r.plan);
    let has_blocks = !r.play.gpu_ms.is_empty();
    if past > LAG_FRAMES && has_blocks {
        r.play.play_s = elapsed;
        conclude_hold(world);
        let mut r = world.resource_mut::<PlayRun>();
        r.hold += 1;
        if r.hold < plan.holds.len() {
            r.past = 0;
            r.play = Play::default();
            r.observed = Observed::default();
            r.phase = Phase::Settle(Instant::now());
            return;
        }
        let result = write_run(world);
        return restore(world, result);
    }
    if elapsed > span + PLAY_SLACK.as_secs_f64() {
        let e = format!(
            "no statistics block within {} s of the play (no GPU times?)",
            PLAY_SLACK.as_secs()
        );
        return restore(world, Err(e));
    }
    r.phase = Phase::Play(since, frames);
}

/// Records the figures and budgets of the play that just ended, and logs them.
fn conclude_hold(world: &mut World) {
    let mut r = world.resource_mut::<PlayRun>();
    let r = &mut *r;
    let mut setup = setup_json(&r.model, &r.plan.setup());
    let tau = r.model.tau;
    let budgets = r.measured.budgets.len();
    let end = |setup: &Json| {
        let speed = with(setup, "speed", Json::Num(1.0));
        with(&speed, "span_s", Json::Num(tau.1 - tau.0))
    };
    match r.plan.holds[r.hold] {
        Hold::Orbit => {
            let setup = end(&with(&setup, "orbit_camera", Json::Num(0.0)));
            let (m, load) = (&mut r.measured, r.load_s);
            conclude_dv5(m, &setup, &r.play, &r.observed, load, r.file_bytes);
        }
        Hold::Ahead(distance) => {
            if let Json::Obj(members) = &mut setup {
                // Held ahead, not on the orbit.
                members.retain(|(key, _)| key != "view");
            }
            let fit = with(&setup, "fit_m", Json::Num(1.0));
            let setup = end(&with(&fit, "distance_m", Json::Num(distance)));
            let m = &mut r.measured;
            conclude_clip(m, &setup, &r.play, &r.observed, r.plan.judged);
        }
    }
    let judged = &r.measured.budgets[budgets..];
    let mut summary = format!(
        "session bench {}: {:?}: {} blocks over {} frames in {:.2} s; f_gpu max {:.3} ms",
        r.plan.name,
        r.plan.holds[r.hold],
        r.play.gpu_ms.len(),
        r.play.frames,
        r.play.play_s,
        r.play.gpu_ms.iter().copied().fold(0.0, f64::max),
    );
    for b in judged {
        let met = if b.pass() { "met" } else { "missed" };
        summary.push_str(&format!(
            "; {} {:.3} (limit {}, {met})",
            b.id, b.value, b.limit
        ));
    }
    if judged.iter().all(|b| b.pass()) {
        info!("{summary}");
    } else {
        warn!("{summary}");
    }
}

/// Writes the run's file; the error's text otherwise.
fn write_run(world: &mut World) -> Result<(), String> {
    let gpu = adapter(world);
    let mut r = world.resource_mut::<PlayRun>();
    let r = &mut *r;
    let m = &mut r.measured;
    if r.plan.on_clip {
        m.notes.push(CLIP_NOTE);
    } else {
        m.notes.extend([NOTE, LOAD_NOTE]);
    }
    if r.switched {
        m.notes.push(SWITCH_NOTE);
    }
    let notes = m.notes.iter().map(|n| (*n).to_owned()).collect();
    write(r.plan.name, &r.out, &gpu, m, notes, r.headset.as_deref())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// §3.4 Dv-15 and Dv-5, §3.5 B-10: a clip runs with occlusion off (P-6), at 2 m for
    /// Dv-15 and at 2 m and 0.5 m for B-10; Dv-5 keeps occlusion on and orbit camera 0.
    #[test]
    fn the_runs_that_play_a_model_hold_it_where_their_rows_say() {
        let plan = |name| Plan::named(name).expect(name);
        assert_eq!(plan("Dv-15").holds, [Hold::Ahead(2.0)]);
        assert_eq!(plan("B-10").holds, [Hold::Ahead(2.0), Hold::Ahead(0.5)]);
        assert_eq!(plan("Dv-5").holds, [Hold::Orbit]);
        for (name, occlusion) in [("Dv-15", false), ("B-10", false), ("Dv-5", true)] {
            let s = plan(name).setup();
            assert_eq!(
                (s.tier, s.occlusion),
                ("quest-balanced", occlusion),
                "{name}"
            );
        }
        assert_eq!(Plan::named("B-2"), None);
    }
}
