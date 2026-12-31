// SPDX-License-Identifier: Apache-2.0

//! `SplatPasses` (§2.1): the pipelines of §1.4's stages, compiled once per (formats, tier).
//! This module holds stages 1–3 (prepare, cull, size) of `encode_prepare`, which then runs
//! stage 4's sort (`sort.rs`), the splat and centers draws of stages 5 and 6 in
//! `encode_draw`, stage 7's `encode_resolve` and stage 8's `encode_stats`.

use std::fmt;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use bevy::render::render_resource::{BufferDescriptor, BufferUsages};
use ftgsxr_core::{
    Camera, DMat3, DMat4, DVec3, Mat3, RenderConventions, SH_BINDINGS, Skin, TrimMode, Vec3,
    bones_at,
};

use super::device::SplatDevice;
use super::error::RenderError;
use super::frame::{
    ALL_TIMESTAMPS, Claim, FrameBuffers, PREPARE_TIMESTAMPS, RecordMode, SLOT_FREE, SLOT_PENDING,
    SLOT_READY, STATS_BYTES, STATS_TIMESTAMPS, TIMESTAMPS, claim_slot,
};
use super::inputs::{
    ColorTransform, Colormap, ModelDraw, OcclusionInput, RenderMode, SortPose, ViewParams,
};
use super::model::{MODEL_UNIFORM_BYTES, sh_ranges};
use super::sort::{RadixSort, SORT_BLOCK};
use super::tier::{QualityTier, SortKey};

/// `cull.wgsl`: stages 2 and 3 (§1.4).
pub(crate) const CULL_WGSL: &str = include_str!("shaders/cull.wgsl");
/// `projection.wgsl`: E6's projection for one view, prepended to `cull.wgsl` and
/// `splat.wgsl` (Q-400).
pub(crate) const PROJECTION_WGSL: &str = include_str!("shaders/projection.wgsl");
/// `splat.wgsl`: stage 5's splat draw (§1.4).
pub(crate) const SPLAT_WGSL: &str = include_str!("shaders/splat.wgsl");
/// `occlusion.wgsl`: E13's depth decode and weight, prepended to `splat.wgsl` (Q-340).
pub(crate) const OCCLUSION_WGSL: &str = include_str!("shaders/occlusion.wgsl");
/// `centers.wgsl`: stage 6's centers draw (§1.4).
pub(crate) const CENTERS_WGSL: &str = include_str!("shaders/centers.wgsl");
/// `resolve.wgsl`: stage 7's resolve (§1.4, D-6).
pub(crate) const RESOLVE_WGSL: &str = include_str!("shaders/resolve.wgsl");
/// The view target's format the resolve is compiled for: Bevy's non-HDR view target,
/// `TextureFormat::bevy_default()`. // Q-91
pub(crate) const RESOLVE_TARGET_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
/// One instance's draw constants (`splat.wgsl`'s and `centers.wgsl`'s
/// `InstanceConstants`): E7's, then the centers' colormap, ρ and scales.
const DRAW_CONSTANTS_BYTES: usize = 64;
/// The resolve's block (`resolve.wgsl`'s `Resolve`).
const RESOLVE_BYTES: usize = 16;
/// The byte offset of the centers draw's indirect arguments (`frame.rs`'s counters).
const CENTERS_INDIRECT_OFFSET: u64 = 16;
/// The draw's view block (`splat.wgsl`'s `DrawView`).
const DRAW_VIEW_BYTES: usize = 224;
/// Where the view block's world-to-camera transform starts (Q-400).
const DRAW_VIEW_WORLD_TO_CAMERA: usize = 144;
/// The byte offset of `DrawView.env_decode`, Q-340's decode terms (#790, Q-445).
// Q-445
const DRAW_VIEW_ENV_DECODE: usize = 208;
/// The engine's near plane for the other geometry (§1.7: 0.01 m), which the splats' reverse-Z
/// depth test maps their depth with. // Q-87
pub(crate) const ENGINE_NEAR: f32 = 0.01;

/// The cull's workgroup size (`cull.wgsl`).
const WORKGROUP: u32 = 256;
/// The most workgroups in one dimension of a dispatch (wgpu's default limit).
const MAX_GROUPS_PER_DIMENSION: u32 = 65_535;
/// One instance's uniform block (`cull.wgsl`'s `Instance`).
const INSTANCE_BYTES: usize = 176; // Q-373
/// Instances sit 256 bytes apart, the largest uniform offset alignment wgpu allows.
const INSTANCE_STRIDE: usize = 256;
/// The frame's uniform block (`cull.wgsl`'s `Frame`).
const FRAME_BYTES: usize = 256;
/// One cull view in the frame block (`cull.wgsl`'s `ViewCam`).
const VIEW_BYTES: usize = 96;
/// The cull reads seven model buffers and the SH array's `SH_BINDINGS` SH ranges (Q-377),
/// and writes four frame buffers (§2.4 GPU data layout).
const STORAGE_BUFFERS: u32 = (SH_RANGE_BINDING - 1) + SH_BINDINGS + 4; // Q-377
/// The model bind group's first SH-range binding (`cull.wgsl`'s `sh0`), after the uniform
/// and the seven whole fields.
// Q-377
const SH_RANGE_BINDING: u32 = 8;
/// The size pass's first binding (`cull.wgsl`'s `size_counters`): past the SH ranges, which
/// share the module's group 0.
const SIZE_BINDING: u32 = 16;
// `cull.wgsl` declares the ranges `sh0` … `sh7` at bindings 8–15 and switches over eight of
// them, and its size bindings start at 16 (Q-377).
const _: () = assert!(SH_BINDINGS == 8);
const _: () = assert!(SH_RANGE_BINDING + SH_BINDINGS <= SIZE_BINDING);

const FLAG_TRANSFORM: u32 = 1;
const FLAG_COUNT_ACTIVE: u32 = 2;

/// Which cull entry point an instance's dispatch runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Splats,
    Centers,
}

/// The cull's entry points as pipelines: one pair for models moved by E1 and E2, and one
/// for skinned clips (E19).
struct CullPipelines {
    splats: wgpu::ComputePipeline,
    centers: wgpu::ComputePipeline,
    splats_clip: wgpu::ComputePipeline,
    centers_clip: wgpu::ComputePipeline,
}

/// The pipelines and layouts of §1.4's passes (§2.1), compiled once per (formats, tier).
pub struct SplatPasses {
    device: wgpu::Device,
    mode: RecordMode,
    depth_format: Option<wgpu::TextureFormat>,
    model_layout: wgpu::BindGroupLayout,
    frame_layout: wgpu::BindGroupLayout,
    instance_layout: wgpu::BindGroupLayout,
    size_layout: wgpu::BindGroupLayout,
    cull: CullPipelines,
    size: wgpu::ComputePipeline,
    sort: RadixSort,
    draw_layout: wgpu::BindGroupLayout,
    splat: wgpu::RenderPipeline,
    centers: wgpu::RenderPipeline,
    /// The twins of `splat` and `centers` made for a pass with a fragment density map,
    /// where the device has `FRAGMENT_DENSITY_MAP` (D-58, Q-457): a flagged pipeline runs
    /// only in a pass with a map, an unflagged one only in a pass without.
    mapped: Option<(wgpu::RenderPipeline, wgpu::RenderPipeline)>,
    resolve_layout: wgpu::BindGroupLayout,
    resolve: wgpu::RenderPipeline,
    /// The mesh branch of the depth-gated resolve, with a depth format only (Q-101).
    resolve_mesh: Option<wgpu::RenderPipeline>,
    resolve_sampler: wgpu::Sampler,
    /// E13's 1 × 1 placeholder depth, bound when a draw has no `OcclusionInput`.
    env_placeholder: wgpu::TextureView,
    /// E13's non-filtering sampler, bound but unread: the fragment reads the depth image's
    /// 2 × 2 nearest texels with `textureLoad` (Q-340, #601).
    env_sampler: wgpu::Sampler,
    /// How long each shader module and pipeline took to make (#736).
    compile_times: CompileTimes,
}

/// The time each shader module (naga's parse and validation) and each pipeline (the
/// backend's translation and the driver's compile) took in `SplatPasses::new`, in the
/// order they were made (#736).
#[derive(Clone, Debug, Default)]
pub(crate) struct CompileTimes(Vec<(&'static str, Duration)>);

impl CompileTimes {
    /// Runs `make`, recording its time under `name`.
    pub(crate) fn time<T>(&mut self, name: &'static str, make: impl FnOnce() -> T) -> T {
        let start = Instant::now();
        let made = make();
        self.0.push((name, start.elapsed()));
        made
    }

    /// The sum of the recorded times.
    pub(crate) fn total(&self) -> Duration {
        self.0.iter().map(|(_, d)| *d).sum()
    }
}

impl fmt::Display for CompileTimes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, (name, d)) in self.0.iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            write!(f, "{name} {:.3}", d.as_secs_f64())?;
        }
        Ok(())
    }
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn uniform_entry(binding: u32, dynamic: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: dynamic,
            min_binding_size: None,
        },
        count: None,
    }
}

impl SplatPasses {
    /// Compiles the passes for `tier`'s record layout (§1.4) and the given layer and depth
    /// formats; a shader that fails to compile, or a device with fewer than the nineteen
    /// storage buffers per stage the cull binds (Q-377), is `RenderError::Shader`.
    pub fn new(
        dev: &SplatDevice,
        layer_format: wgpu::TextureFormat,
        depth_format: Option<wgpu::TextureFormat>,
        tier: &QualityTier,
    ) -> Result<SplatPasses, RenderError> {
        let limit = dev.limits().max_storage_buffers_per_shader_stage;
        if limit < STORAGE_BUFFERS {
            return Err(RenderError::Shader(format!(
                "the cull pass binds {STORAGE_BUFFERS} storage buffers per stage; the device allows {limit}"
            )));
        }
        let device = dev.device().clone();
        let mode = RecordMode::of(tier);
        // D-58, Q-457: the map's twin pipelines only where a pass can carry a map.
        let map = device
            .features()
            .contains(wgpu::Features::FRAGMENT_DENSITY_MAP);
        let mut times = CompileTimes::default();
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);

        let module = times.time("cull.wgsl", || {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("ftgsxr cull.wgsl"),
                source: wgpu::ShaderSource::Wgsl(cull_source().into()),
            })
        });
        // The uniform, the seven whole fields and the SH array's ranges.
        // Q-377
        let model_entries: Vec<wgpu::BindGroupLayoutEntry> =
            std::iter::once(uniform_entry(0, false))
                .chain((1..SH_RANGE_BINDING + SH_BINDINGS).map(|b| storage_entry(b, true)))
                .collect();
        let model_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ftgsxr model"),
            entries: &model_entries,
        });
        let frame_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ftgsxr frame"),
            entries: &[
                storage_entry(0, false),
                storage_entry(1, false),
                storage_entry(2, false),
                storage_entry(3, false),
                uniform_entry(4, false),
            ],
        });
        let instance_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ftgsxr instance"),
            entries: &[uniform_entry(0, true)],
        });
        let size_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ftgsxr size"),
            entries: &[
                storage_entry(SIZE_BINDING, false),
                storage_entry(SIZE_BINDING + 1, false),
                storage_entry(SIZE_BINDING + 2, false),
                uniform_entry(SIZE_BINDING + 3, false),
            ],
        });
        let cull_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ftgsxr cull"),
            bind_group_layouts: &[
                Some(&model_layout),
                Some(&frame_layout),
                Some(&instance_layout),
            ],
            immediate_size: 0,
        });
        let size_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ftgsxr size"),
            bind_group_layouts: &[Some(&size_layout)],
            immediate_size: 0,
        });
        // E8: `cull.wgsl`'s key, k̄ (0) or `Depth16`'s k̄₁₆ (1, D-33).
        let key16 = match tier.sort_key {
            SortKey::Depth32 => 0u32,
            SortKey::Depth16 => 1,
        };
        let constants = [
            ("RECORD_MODE", f64::from(mode.shader_value())),
            ("SORT_BLOCK", f64::from(SORT_BLOCK)),
            ("KEY16", f64::from(key16)),
        ];
        let pipeline = |times: &mut CompileTimes,
                        label: &'static str,
                        layout: &wgpu::PipelineLayout,
                        entry: &str| {
            times.time(label, || {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(label),
                    layout: Some(layout),
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants: &constants,
                        ..Default::default()
                    },
                    cache: None,
                })
            })
        };
        // Q-437: `cull_splats` and `cull_splats_clip`, the largest compiles, each on a
        // thread of its own while this one makes the others, under that thread's own
        // validation scope (wgpu's scopes are per thread, Q-436); a thread that cannot
        // start leaves its pipeline to this one.
        let alone = |entry: &'static str| {
            let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let mut side = CompileTimes::default();
            let made = pipeline(&mut side, entry, &cull_layout, entry);
            (made, side, bevy::tasks::block_on(scope.pop()))
        };
        let (sides, others, size, sort, draw, centers, resolves) = std::thread::scope(|s| {
            let alone = &alone;
            let sides = ["cull_splats", "cull_splats_clip"].map(|entry| {
                let thread = std::thread::Builder::new()
                    .name(format!("ftgsxr {entry}"))
                    .spawn_scoped(s, move || alone(entry));
                (entry, thread)
            });
            let others = ["cull_centers", "cull_centers_clip"]
                .map(|entry| pipeline(&mut times, entry, &cull_layout, entry));
            let size = pipeline(&mut times, "size", &size_pipeline_layout, "size");
            let sort = RadixSort::new(&device, tier.sort_key, &mut times);
            let draw = splat_pipeline(&device, layer_format, depth_format, mode, map, &mut times);
            let centers = centers_pipeline(
                &device,
                &draw.0,
                layer_format,
                depth_format,
                mode,
                map,
                &mut times,
            );
            let resolves =
                resolve_pipelines(&device, RESOLVE_TARGET_FORMAT, depth_format, &mut times);
            let sides = sides.map(|(entry, thread)| match thread {
                Ok(h) => h.join().unwrap_or_else(|p| std::panic::resume_unwind(p)),
                Err(_) => {
                    let made = pipeline(&mut times, entry, &cull_layout, entry);
                    (made, CompileTimes::default(), None)
                }
            });
            (sides, others, size, sort, draw, centers, resolves)
        });
        let [
            (splats, splats_times, splats_error),
            (splats_clip, clip_times, clip_error),
        ] = sides;
        let [cull_centers, centers_clip] = others;
        let cull = CullPipelines {
            splats,
            centers: cull_centers,
            splats_clip,
            centers_clip,
        };
        // The side threads' times after the shader module's, where they started.
        let side_times = splats_times.0.into_iter().chain(clip_times.0);
        times.0.splice(1..1, side_times);
        let (draw_layout, splat, splat_mapped) = draw;
        let (centers, centers_mapped) = centers;
        let mapped = splat_mapped.zip(centers_mapped);
        let (resolve_layout, resolve, resolve_mesh) = resolves;
        let resolve_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("ftgsxr resolve"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let env_placeholder = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("ftgsxr environment depth placeholder"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&wgpu::TextureViewDescriptor::default());
        let env_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("ftgsxr environment depth"),
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });
        if let Some(e) = bevy::tasks::block_on(scope.pop())
            .or(splats_error)
            .or(clip_error)
        {
            return Err(RenderError::Shader(e.to_string()));
        }
        Ok(SplatPasses {
            device,
            mode,
            depth_format,
            model_layout,
            frame_layout,
            instance_layout,
            size_layout,
            cull,
            size,
            sort,
            draw_layout,
            splat,
            centers,
            mapped,
            resolve_layout,
            resolve,
            resolve_mesh,
            resolve_sampler,
            env_placeholder,
            env_sampler,
            compile_times: times,
        })
    }

    /// How long each shader module and pipeline took to make (#736).
    pub(crate) fn compile_times(&self) -> &CompileTimes {
        &self.compile_times
    }

    /// Stages 1–4 of §1.4 for every model at `sort_pose`; `cull_views` holds the view (per view) or both eyes (shared center): a primitive passes when inside either frustum.
    ///
    /// Stage 1 on the CPU: each instance's uniform block (its pose, τ_m − τ₀ as float32,
    /// the SH degree, E14's transform, the mode) and its dispatch ranges from the temporal
    /// index (E3), and for a skinned clip its bones at τ_m (E19). Stage 2: one cull dispatch per instance and kind, splats before centers,
    /// so the centers region follows the splats (Q-78). Stage 3: one workgroup clamps
    /// the counts to C and writes the sort's dispatch arguments. Stage 4: the radix sort
    /// of the splats' (k̄, slot) pairs, its own compute pass, every dispatch indirect; the
    /// sorted slots end in the first payload buffer (D-33). In per-view mode E4's eye
    /// and E8's depth are the camera's of `cull_views[0]` (`sort_pose` is not read); in
    /// shared-center mode they are `sort_pose`'s (D-4). Nothing is read back (D-34).
    ///
    /// # Panics
    ///
    /// When `cull_views` is empty or holds more than two views, or when `frame` was made
    /// for another tier's record layout.
    pub fn encode_prepare(
        &self,
        enc: &mut wgpu::CommandEncoder,
        frame: &FrameBuffers,
        models: &[ModelDraw],
        sort_pose: &SortPose,
        cull_views: &[ViewParams],
    ) {
        assert!(
            (1..=2).contains(&cull_views.len()),
            "one or two cull views (§1.4 Stereo)"
        );
        assert_eq!(
            frame.mode, self.mode,
            "the frame buffers' record layout is the passes' tier's"
        );
        let set = &frame.set;
        enc.clear_buffer(&set.indirect, 0, None);

        let eye = match self.mode {
            RecordMode::PerView => camera_center(&cull_views[0].camera),
            RecordMode::Shared | RecordMode::SharedHalf => sort_pose.origin,
        };
        let frame_block =
            frame_uniform(cull_views, frame.capacity(), sort_pose, key16_range(models));
        let frame_uniform = self.uniform_buffer("ftgsxr frame uniform", &frame_block);

        // Stage 1: splat dispatches first, then centers (Q-78).
        let mut dispatches = Vec::new();
        for kind in [Kind::Splats, Kind::Centers] {
            for (i, draw) in models.iter().enumerate() {
                let (splats, centers) = match draw.mode {
                    RenderMode::Splats => (true, false),
                    RenderMode::Centers { .. } => (false, true),
                    RenderMode::Both { .. } => (true, true),
                    RenderMode::Hidden => (false, false),
                };
                let wanted = match kind {
                    Kind::Splats => splats,
                    Kind::Centers => centers,
                };
                // Q-79, Q-118: a row's E3 pass, and its non-finite cull, are counted
                // once, by its instance's splat dispatch, or by its centers dispatch for
                // a centers-only instance.
                let count_active = match kind {
                    Kind::Splats => true,
                    Kind::Centers => !splats,
                };
                if wanted {
                    dispatches.push((i, kind, count_active));
                }
            }
        }
        let mut blocks = vec![0u8; dispatches.len().max(1) * INSTANCE_STRIDE];
        let mut groups = Vec::with_capacity(dispatches.len());
        for (k, &(i, kind, count_active)) in dispatches.iter().enumerate() {
            let draw = &models[i];
            let range = draw.model.index.range(draw.tau);
            let rows = range.persistent.len() as u32 + range.transient.len() as u32;
            let block = instance_uniform(draw, i as u32, eye, &range, count_active);
            blocks[k * INSTANCE_STRIDE..k * INSTANCE_STRIDE + INSTANCE_BYTES]
                .copy_from_slice(&block);
            groups.push((kind, i, k, dispatch_groups(rows)));
        }
        let instances = self.uniform_buffer("ftgsxr instance uniforms", &blocks);
        // The draw's constants per instance (D-39, and stage 6's), indexed by the records'
        // instance. Q-87
        let mut constants = vec![0u8; models.len().max(1) * DRAW_CONSTANTS_BYTES];
        for (i, draw) in models.iter().enumerate() {
            constants[i * DRAW_CONSTANTS_BYTES..(i + 1) * DRAW_CONSTANTS_BYTES]
                .copy_from_slice(&draw_constants(draw));
        }
        let constants =
            self.buffer_with("ftgsxr draw constants", &constants, BufferUsages::STORAGE);
        *frame
            .draw_constants
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(constants);
        let instance_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ftgsxr instance"),
            layout: &self.instance_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &instances,
                    offset: 0,
                    size: wgpu::BufferSize::new(INSTANCE_BYTES as u64),
                }),
            }],
        });
        let frame_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ftgsxr frame"),
            layout: &self.frame_layout,
            entries: &[
                buffer_entry(0, &set.records),
                buffer_entry(1, &set.keys[0]),
                buffer_entry(2, &set.payloads[0]),
                buffer_entry(3, &set.indirect),
                buffer_entry(4, &frame_uniform),
            ],
        });
        let size_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ftgsxr size"),
            layout: &self.size_layout,
            entries: &[
                buffer_entry(SIZE_BINDING, &set.indirect),
                buffer_entry(SIZE_BINDING + 1, &set.dispatch),
                buffer_entry(SIZE_BINDING + 2, &set.stats),
                buffer_entry(SIZE_BINDING + 3, &frame_uniform),
            ],
        });
        let model_groups: Vec<wgpu::BindGroup> = models
            .iter()
            .map(|draw| {
                let b = &draw.model.buffers;
                // E19: a clip's bones and weights, and its bones at this instance's τ, in
                // the places of the time center and the velocity (§2.4).
                let bones = draw.model.motion.as_ref().map(|motion| {
                    let block = bone_block(motion, draw.model.tau0, draw.tau);
                    self.buffer_with("ftgsxr bones", &block, BufferUsages::STORAGE)
                });
                let (second, fourth) = match &bones {
                    Some(bones) => (&b.skin, bones),
                    None => (&b.time_center, &b.velocity),
                };
                let mut entries = vec![
                    buffer_entry(0, &b.uniform),
                    buffer_entry(1, &b.position),
                    buffer_entry(2, second),
                    buffer_entry(3, &b.duration),
                    buffer_entry(4, fourth),
                    buffer_entry(5, &b.scale),
                    buffer_entry(6, &b.rotation),
                    buffer_entry(7, &b.opacity),
                ];
                entries.extend(sh_range_entries(&b.sh, draw.model.sh_range_bytes));
                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("ftgsxr model"),
                    layout: &self.model_layout,
                    entries: &entries,
                })
            })
            .collect();

        let timestamp_writes =
            set.queries
                .as_ref()
                .map(|(queries, _)| wgpu::ComputePassTimestampWrites {
                    query_set: queries,
                    beginning_of_pass_write_index: Some(0),
                    end_of_pass_write_index: Some(1),
                });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("ftgsxr prepare"),
                timestamp_writes,
            });
            pass.set_bind_group(1, &frame_group, &[]);
            for &(kind, i, k, (x, y)) in &groups {
                if x == 0 {
                    continue;
                }
                let clip = models[i].model.motion.is_some();
                pass.set_pipeline(match (kind, clip) {
                    (Kind::Splats, false) => &self.cull.splats,
                    (Kind::Centers, false) => &self.cull.centers,
                    (Kind::Splats, true) => &self.cull.splats_clip,
                    (Kind::Centers, true) => &self.cull.centers_clip,
                });
                pass.set_bind_group(0, &model_groups[i], &[]);
                pass.set_bind_group(1, &frame_group, &[]);
                pass.set_bind_group(2, &instance_group, &[(k * INSTANCE_STRIDE) as u32]);
                pass.dispatch_workgroups(x, y, 1);
            }
            // Stage 3.
            pass.set_pipeline(&self.size);
            pass.set_bind_group(0, &size_group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        // Stage 4.
        let timestamp_writes =
            set.queries
                .as_ref()
                .map(|(queries, _)| wgpu::ComputePassTimestampWrites {
                    query_set: queries,
                    beginning_of_pass_write_index: Some(2),
                    end_of_pass_write_index: Some(3),
                });
        self.sort.encode(enc, set, timestamp_writes);
        if set.queries.is_some() {
            // The draw's timestamps may already be marked (Q-114).
            frame
                .ring
                .written
                .fetch_or(PREPARE_TIMESTAMPS, Ordering::AcqRel);
        }
    }

    /// Stages 5 and 6 into the file-space layer, depth-tested against `depth` when given.
    ///
    /// Stage 5's splats (`splat.wgsl`): one indirect instanced draw of four-vertex strips
    /// from stage 3's arguments, in the sort's order (pair 0's payloads), blended
    /// `One, OneMinusSrcAlpha` on color and alpha into the pass's layer, which the caller
    /// cleared to (0, 0, 0, 0). With the passes' depth format the splats test against the
    /// pass's opaque depth (reverse Z, Q-87) and write none. Each fragment's α is
    /// multiplied by E13's weight w_occ (D-45, Q-63): with `occlusion`, p_f on the
    /// fragment's own view ray at the record's depth is projected into the depth image's
    /// camera, and weighed hard or soft with δ against each of its 2 × 2 nearest texels,
    /// each decoded to metres from the image's near and far planes, the four weights
    /// blended bilinearly (Q-340, #601); a fragment outside the image or behind its camera
    /// gets 1, and an invalid texel weighs 1. Without `occlusion` (or whatever the tier's
    /// flag says: the caller gates it, Q-338) w_occ is 1, a 1 × 1 placeholder bound in
    /// the depth's place. `occlusion.depth` is any single-sample 2D view whose format
    /// samples as an unfilterable float (a depth format, `R16Unorm`, `R32Float`), its first
    /// channel the stored depth. In shared-center mode (D-4) the vertex stage projects
    /// each record's μ^S and Σ^S for `view` with E6 in full (the Jacobian clamp, Σ′ + εI, the
    /// determinant guard, the opacity-aware extent and its cap, the near, far and box culls),
    /// for the 64-byte and the half-Σ^S 48-byte records alike, and a record E6 culls in this
    /// eye gets a degenerate quad; the color and the order are the midpoint's, and the depth
    /// test and E13 take this eye's z_c (Q-400). The draw writes no timestamps: the pass is the caller's (Q-87).
    ///
    /// Stage 6's centers (`centers.wgsl`), after the splats (Q-96): one indirect
    /// instanced draw of discs of radius ρ camera pixels at the records' μ′ (Q-78), or in
    /// shared-center mode at μ^S projected for `view`, with this eye's z_c, a center this
    /// eye's near or far cull rejects drawing nothing (Q-400, Q-422), opaque,
    /// colored by the instance's colormap (Q-92); with the passes' depth format they
    /// test `GreaterEqual` and write the depth (reverse Z, Q-87).
    ///
    /// # Panics
    ///
    /// When `frame` was made for another tier's record layout, or `encode_prepare` has not
    /// run on it.
    pub fn encode_draw(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        frame: &FrameBuffers,
        view: &ViewParams,
        occlusion: Option<&OcclusionInput>,
    ) {
        self.encode_draw_in(pass, frame, view, occlusion, false);
    }

    /// Whether the passes hold the twin pipelines of a pass with a fragment density map
    /// (D-58): the device has `FRAGMENT_DENSITY_MAP`.
    pub(crate) fn has_map_pipelines(&self) -> bool {
        self.mapped.is_some()
    }

    /// `encode_draw` into a pass begun with a fragment density map when `mapped` (D-58,
    /// Q-457), with the flagged twins of the splat and centers pipelines.
    ///
    /// # Panics
    ///
    /// As `encode_draw`, and when `mapped` on passes without the twins
    /// (`has_map_pipelines`).
    pub(crate) fn encode_draw_in(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        frame: &FrameBuffers,
        view: &ViewParams,
        occlusion: Option<&OcclusionInput>,
        mapped: bool,
    ) {
        let (splat, centers) = if mapped {
            let (s, c) = self
                .mapped
                .as_ref()
                .expect("invariant: a map pass only on passes with the twins (# Panics)");
            (s, c)
        } else {
            (&self.splat, &self.centers)
        };
        assert_eq!(
            frame.mode, self.mode,
            "the frame buffers' record layout is the passes' tier's"
        );
        let set = &frame.set;
        let constants = frame
            .draw_constants
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
            .expect("invariant: encode_prepare runs before encode_draw (# Panics above)");
        let env = occlusion.map(|o| EnvParams {
            camera: o.camera,
            near: o.near,
            far: o.far,
            soft: o.soft,
            delta_m: o.delta_m,
        });
        let block = draw_view_uniform(view, self.depth_format.is_some(), env.as_ref());
        let view_buffer = self.uniform_buffer("ftgsxr draw view", &block);
        let env_view = occlusion.map_or(&self.env_placeholder, |o| o.depth);
        let env_entries = [
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(env_view),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::Sampler(&self.env_sampler),
            },
        ];
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ftgsxr draw"),
            layout: &self.draw_layout,
            entries: &[
                buffer_entry(0, &set.records),
                buffer_entry(1, &set.payloads[0]),
                buffer_entry(2, &constants),
                buffer_entry(3, &view_buffer),
                env_entries[0].clone(),
                env_entries[1].clone(),
            ],
        });
        pass.set_pipeline(splat);
        pass.set_bind_group(0, &group, &[]);
        // D-30: the indirect draw is kept, not the full-capacity fallback. On the Quest 3 it
        // draws both eyes at C = 1,000,000 at 71.4 Hz once wgpu's `VALIDATION_INDIRECT_CALL`
        // is off on Android (on both devices); the fallback held 40.9 Hz.
        pass.draw_indirect(&set.indirect, 0);

        // Stage 6, the same bindings with the counters in place of the payloads; in
        // shared-center mode the vertex stage projects each center's μ^S for `view` (Q-400).
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ftgsxr centers"),
            layout: &self.draw_layout,
            entries: &[
                buffer_entry(0, &set.records),
                buffer_entry(1, &set.indirect),
                buffer_entry(2, &constants),
                buffer_entry(3, &view_buffer),
                env_entries[0].clone(),
                env_entries[1].clone(),
            ],
        });
        pass.set_pipeline(centers);
        pass.set_bind_group(0, &group, &[]);
        pass.draw_indirect(&set.indirect, CENTERS_INDIRECT_OFFSET);
    }

    /// Stage 7: the layer over the engine target, decoded for display, with an optional opaque background.
    ///
    /// One full-screen triangle (`resolve.wgsl`, D-6) into `pass`, whose one color target
    /// is the view target in `Rgba8UnormSrgb` (Q-91), with the view's depth in the
    /// passes' depth format when they have one and no depth attachment otherwise: each
    /// pixel of `layer` (sampled at the target pixel's center, Q-95) is un-premultiplied,
    /// decoded from sRGB, re-premultiplied and composited over the target with the over
    /// operator, so the target keeps the layer's alpha (passthrough, D-14). With
    /// `background` (VR mode, a file-space color) E7's C + (1 − A)·c_bg is decoded and
    /// written opaque (Q-94), only where the depth holds its clear value when there is a
    /// depth; where opaque geometry wrote depth the passthrough form is blended over it
    /// (Q-101).
    pub fn encode_resolve(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        layer: &wgpu::TextureView,
        background: Option<[f32; 3]>,
    ) {
        let block = resolve_uniform(background);
        let uniform = self.uniform_buffer("ftgsxr resolve", &block);
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ftgsxr resolve"),
            layout: &self.resolve_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(layer),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.resolve_sampler),
                },
                buffer_entry(2, &uniform),
            ],
        });
        pass.set_pipeline(&self.resolve);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..3, 0..1);
        // Q-101
        if let Some(mesh) = &self.resolve_mesh {
            pass.set_pipeline(mesh);
            pass.draw(0..3, 0..1);
        }
    }

    /// Stage 8: the statistics block to the staging buffer; `FrameStats::poll` reads it two frames later.
    ///
    /// The timestamps the frame wrote are resolved into the block first, the others zeroed
    /// (Q-81). Each frame takes the next of four staging buffers, mapped when the encoder's
    /// submission completes; a buffer still waiting for its mapping skips this frame's copy
    /// and keeps the frame it holds, and one mapped but never returned is unmapped and
    /// reused (Q-81). Nothing waits (P-5).
    pub fn encode_stats(&self, enc: &mut wgpu::CommandEncoder, frame: &FrameBuffers) {
        let set = &frame.set;
        let ring = &frame.ring;
        let written = ring.written.swap(0, Ordering::AcqRel) & ALL_TIMESTAMPS;
        if let Some((queries, resolve)) = &set.queries {
            // Q-81: a timestamp not written this frame is 0, not an earlier frame's, so a
            // frame that skips stages 1–4 (Q-100) times its draw alone.
            enc.clear_buffer(
                &set.stats,
                STATS_TIMESTAMPS,
                Some(u64::from(TIMESTAMPS) * 8),
            );
            if written != 0 {
                // The written indices are one run: stages 1–4's, the draw's, or both.
                let (first, end) = (written.trailing_zeros(), 32 - written.leading_zeros());
                debug_assert_eq!(written >> first, (1 << (end - first)) - 1, "one run");
                enc.resolve_query_set(queries, first..end, resolve, 0);
                enc.copy_buffer_to_buffer(
                    resolve,
                    0,
                    &set.stats,
                    STATS_TIMESTAMPS + u64::from(first) * 8,
                    u64::from(end - first) * 8,
                );
            }
        }
        let n = ring.encoded.fetch_add(1, Ordering::AcqRel);
        // Q-81
        let (slot, claim) = claim_slot(n, &ring.states());
        let state = &ring.state[slot];
        match claim {
            Claim::Reuse => {
                set.staging[slot].unmap();
                state.store(SLOT_FREE, Ordering::Release);
            }
            Claim::Skip => return,
            Claim::Copy => {}
        }
        enc.copy_buffer_to_buffer(&set.stats, 0, &set.staging[slot], 0, STATS_BYTES);
        state.store(SLOT_PENDING, Ordering::Release);
        ring.frame[slot].store(n, Ordering::Release);
        let flag = state.clone();
        enc.map_buffer_on_submit(&set.staging[slot], wgpu::MapMode::Read, .., move |r| {
            flag.store(
                if r.is_ok() { SLOT_READY } else { SLOT_FREE },
                Ordering::Release,
            );
        });
    }

    /// A uniform buffer holding `bytes`, written through its mapping at creation, so each
    /// call has its own (no queue write races an earlier, unsubmitted encoder).
    fn uniform_buffer(&self, label: &str, bytes: &[u8]) -> wgpu::Buffer {
        self.buffer_with(label, bytes, BufferUsages::UNIFORM)
    }

    /// A buffer of `usage` holding `bytes`, written through its mapping at creation.
    fn buffer_with(&self, label: &str, bytes: &[u8], usage: BufferUsages) -> wgpu::Buffer {
        let buffer = self.device.create_buffer(&BufferDescriptor {
            label: Some(label),
            size: bytes.len() as u64,
            usage,
            mapped_at_creation: true,
        });
        buffer
            .slice(..)
            .get_mapped_range_mut()
            .copy_from_slice(bytes);
        buffer.unmap();
        buffer
    }
}

/// The cull's WGSL: `projection.wgsl`'s E6, then `cull.wgsl`.
fn cull_source() -> String {
    format!("{PROJECTION_WGSL}\n{CULL_WGSL}")
}

/// The splat draw's WGSL: `occlusion.wgsl`'s E13 functions, `projection.wgsl`'s E6 (the
/// shared-center vertex stage's, Q-400), then `splat.wgsl`.
fn splat_source() -> String {
    format!("{OCCLUSION_WGSL}\n{PROJECTION_WGSL}\n{SPLAT_WGSL}")
}

/// Stage 5's splat pipeline and its bind group layout (`splat.wgsl`): the records, the
/// sorted payloads and the instances' E7 constants as read-only storage, the view block,
/// E13's environment depth and its sampler.
fn splat_pipeline(
    device: &wgpu::Device,
    layer_format: wgpu::TextureFormat,
    depth_format: Option<wgpu::TextureFormat>,
    mode: RecordMode,
    map: bool,
    times: &mut CompileTimes,
) -> (
    wgpu::BindGroupLayout,
    wgpu::RenderPipeline,
    Option<wgpu::RenderPipeline>,
) {
    let module = times.time("splat.wgsl", || {
        device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ftgsxr splat.wgsl"),
            source: wgpu::ShaderSource::Wgsl(splat_source().into()),
        })
    });
    let stages = wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT;
    let storage = |binding| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: stages,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("ftgsxr draw"),
        entries: &[
            storage(0),
            storage(1),
            storage(2),
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: stages,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            // E13's environment depth: an unfilterable float view, which a depth format
            // binds as too, read with `textureLoad` at the 2 × 2 nearest texels (Q-340, #601).
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
                count: None,
            },
        ],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("ftgsxr splat"),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    // §1.4 stage 5: the premultiplied over operator on color and alpha.
    let over = wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
        operation: wgpu::BlendOperation::Add,
    };
    let descriptor = wgpu::RenderPipelineDescriptor {
        label: Some("ftgsxr splat"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs_splat"),
            // Q-400: the record layout the vertex stage reads.
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &[("RECORD_MODE", f64::from(mode.shader_value()))],
                ..Default::default()
            },
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleStrip,
            cull_mode: None,
            ..Default::default()
        },
        // The depth test against the pass's opaque depth, no depth write (Q-87).
        depth_stencil: depth_format.map(|format| wgpu::DepthStencilState {
            format,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("fs_splat"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: layer_format,
                blend: Some(wgpu::BlendState {
                    color: over,
                    alpha: over,
                }),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        fragment_density_map: false, // D-58: no density map (#807)
        cache: None,
    };
    let pipeline = times.time("splat", || device.create_render_pipeline(&descriptor));
    // D-58, Q-457: the twin for a pass with a density map.
    let mapped = map.then(|| {
        let descriptor = wgpu::RenderPipelineDescriptor {
            label: Some("ftgsxr splat (density map)"),
            fragment_density_map: true,
            ..descriptor.clone()
        };
        times.time("splat (density map)", || {
            device.create_render_pipeline(&descriptor)
        })
    });
    (layout, pipeline, mapped)
}

/// Stage 6's pipeline (`centers.wgsl`) on the splat draw's bind group layout: discs written
/// opaque (no blending), the depth tested `GreaterEqual` and written (reverse Z, Q-87).
fn centers_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    layer_format: wgpu::TextureFormat,
    depth_format: Option<wgpu::TextureFormat>,
    mode: RecordMode,
    map: bool,
    times: &mut CompileTimes,
) -> (wgpu::RenderPipeline, Option<wgpu::RenderPipeline>) {
    let module = times.time("centers.wgsl", || {
        device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ftgsxr centers.wgsl"),
            source: wgpu::ShaderSource::Wgsl(CENTERS_WGSL.into()),
        })
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("ftgsxr centers"),
        bind_group_layouts: &[Some(layout)],
        immediate_size: 0,
    });
    let constants = [("RECORD_MODE", f64::from(mode.shader_value()))];
    let descriptor = wgpu::RenderPipelineDescriptor {
        label: Some("ftgsxr centers"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs_center"),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &constants,
                ..Default::default()
            },
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleStrip,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: depth_format.map(|format| wgpu::DepthStencilState {
            format,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("fs_center"),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &constants,
                ..Default::default()
            },
            targets: &[Some(wgpu::ColorTargetState {
                format: layer_format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        fragment_density_map: false, // D-58: no density map (#807)
        cache: None,
    };
    let pipeline = times.time("centers", || device.create_render_pipeline(&descriptor));
    // D-58, Q-457: the twin for a pass with a density map.
    let mapped = map.then(|| {
        let descriptor = wgpu::RenderPipelineDescriptor {
            label: Some("ftgsxr centers (density map)"),
            fragment_density_map: true,
            ..descriptor.clone()
        };
        times.time("centers (density map)", || {
            device.create_render_pipeline(&descriptor)
        })
    });
    (pipeline, mapped)
}

/// Stage 7's pipelines (`resolve.wgsl`) and their layout: the layer as a filterable float
/// texture, its sampler, the resolve block; blended `One, OneMinusSrcAlpha` on color and
/// alpha into `target_format`. Without `depth_format` one pipeline and no depth (Q-91);
/// with it the depth-gated pair, depth write off (Q-101): `fs_resolve` where the stored
/// depth equals the triangle's z = 0, reverse-Z's clear value (compare `Equal`), and
/// `fs_resolve_mesh` where opaque geometry stored a depth greater than it, which wgpu's
/// compare (fragment against stored) writes as `Less`.
fn resolve_pipelines(
    device: &wgpu::Device,
    target_format: wgpu::TextureFormat,
    depth_format: Option<wgpu::TextureFormat>,
    times: &mut CompileTimes,
) -> (
    wgpu::BindGroupLayout,
    wgpu::RenderPipeline,
    Option<wgpu::RenderPipeline>,
) {
    let module = times.time("resolve.wgsl", || {
        device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ftgsxr resolve.wgsl"),
            source: wgpu::ShaderSource::Wgsl(RESOLVE_WGSL.into()),
        })
    });
    let fragment = wgpu::ShaderStages::FRAGMENT;
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("ftgsxr resolve"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: fragment,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: fragment,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: fragment,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("ftgsxr resolve"),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    // §1.4 stage 7: the over operator on color and alpha.
    let over = wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
        operation: wgpu::BlendOperation::Add,
    };
    let make = |times: &mut CompileTimes, name: &'static str, entry: &str, compare| {
        times.time(name, || {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("ftgsxr resolve"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_resolve"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: depth_format.map(|format| wgpu::DepthStencilState {
                    format,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(compare),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: target_format,
                        blend: Some(wgpu::BlendState {
                            color: over,
                            alpha: over,
                        }),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                fragment_density_map: false, // D-58: no density map (#807)
                cache: None,
            })
        })
    };
    let pipeline = make(times, "resolve", "fs_resolve", wgpu::CompareFunction::Equal);
    // Q-101
    let mesh = depth_format.map(|_| {
        make(
            times,
            "resolve_mesh",
            "fs_resolve_mesh",
            wgpu::CompareFunction::Less,
        )
    });
    (layout, pipeline, mesh)
}

/// The resolve block (`resolve.wgsl`'s `Resolve`): the background and whether there is one.
fn resolve_uniform(background: Option<[f32; 3]>) -> [u8; RESOLVE_BYTES] {
    let mut out = [0u8; RESOLVE_BYTES];
    let mut b = Block {
        bytes: &mut out,
        at: 0,
    };
    b.vec3(Vec3::from(background.unwrap_or([0.0; 3])));
    b.u32(u32::from(background.is_some()));
    out
}

/// One instance's draw constants (`InstanceConstants` of `splat.wgsl` and `centers.wgsl`):
/// α_max, α_skip and the pixel center offset of its model (D-39), then the colormap
/// (0 DC, 1 time center, 2 speed, 3 opacity), ρ, 1 / (τ₁ − τ₀), 0 for a single timestamp
/// (Q-97), and 1 / the speeds' 99th percentile, 0 when that is 0 (Q-92, Q-93); from byte
/// 32, E6's near, far, ε, Jacobian clamp margin and extent cap of its model for the
/// shared-center vertex stage (D-39, Q-400).
fn draw_constants(draw: &ModelDraw) -> [u8; DRAW_CONSTANTS_BYTES] {
    let c = &draw.model.conventions;
    let (colormap, pixel_radius) = match draw.mode {
        RenderMode::Centers {
            pixel_radius,
            colormap,
        }
        | RenderMode::Both {
            pixel_radius,
            colormap,
        } => (colormap, pixel_radius),
        RenderMode::Splats | RenderMode::Hidden => (Colormap::Dc, 0.0),
    };
    // A clip's rows have no time center and no velocity (§1.4 stage 6).
    let clip = draw.model.motion.is_some();
    let colormap: u32 = match colormap {
        Colormap::Dc => 0,
        Colormap::TimeCenter | Colormap::Speed if clip => 0,
        Colormap::TimeCenter => 1,
        Colormap::Speed => 2,
        Colormap::Opacity => 3,
    };
    let p99 = draw.model.speed_p99;
    let mut out = [0u8; DRAW_CONSTANTS_BYTES];
    let mut b = Block {
        bytes: &mut out,
        at: 0,
    };
    b.f32(c.alpha_max);
    b.f32(c.alpha_skip);
    b.f32(c.pixel_center_offset);
    b.u32(colormap);
    b.f32(pixel_radius);
    // Q-97: the time-center map's inverse span, in float64 before the rounding (τ₀ may be
    // 10⁹ s); a single timestamp (τ₁ = τ₀, D-9) gives 0, every center at viridis(0).
    let span = draw.model.tau1 - draw.model.tau0;
    b.f32(if span > 0.0 { (1.0 / span) as f32 } else { 0.0 });
    b.f32(if p99 > 0.0 { 1.0 / p99 } else { 0.0 });
    // E6's constants for the shared-center vertex stage (D-39, Q-400).
    b.at = 32;
    b.f32(c.near);
    b.f32(c.far);
    b.f32(c.eps2d);
    b.f32(c.jacobian_clamp_margin);
    b.f32(c.screen_extent_max);
    out
}

/// An `OcclusionInput` without its texture: what the view block carries of it.
struct EnvParams {
    camera: Camera,
    near: f32,
    far: f32,
    soft: bool,
    delta_m: f32,
}

/// The draw's view block (`splat.wgsl`'s `DrawView`): the camera's W × H, the target's
/// size, the engine's near plane when depth-tested (else 0), E13's switches, the view's
/// intrinsics, with `occlusion` the depth camera's intrinsics, the depth image's W × H and
/// planes, and the view's pixels to the depth camera's (`env_projection`, Q-446), composed
/// in float64, then the view's world-to-camera transform in float32 (Q-400), then with
/// `occlusion` the planes' decode terms (`env_decode`, #790).
fn draw_view_uniform(
    view: &ViewParams,
    depth_test: bool,
    occlusion: Option<&EnvParams>,
) -> [u8; DRAW_VIEW_BYTES] {
    let mut out = [0u8; DRAW_VIEW_BYTES];
    let mut b = Block {
        bytes: &mut out,
        at: 0,
    };
    b.f32(view.camera.width as f32);
    b.f32(view.camera.height as f32);
    b.f32(view.target_size.x as f32);
    b.f32(view.target_size.y as f32);
    b.f32(if depth_test { ENGINE_NEAR } else { 0.0 });
    let intrinsics = |b: &mut Block, k: &DMat3| {
        for v in [k.x_axis.x, k.y_axis.y, k.z_axis.x, k.z_axis.y] {
            b.f32(v as f32);
        }
    };
    // The view's intrinsics and its world-to-camera transform, as `frame_uniform` rounds
    // them: the shared-center vertex stage's E6 (Q-400) and E13's view ray.
    b.at = 32;
    intrinsics(&mut b, &view.camera.k);
    b.at = DRAW_VIEW_WORLD_TO_CAMERA;
    let r = DMat3::from_mat4(view.camera.world_to_camera).as_mat3();
    let t = view.camera.world_to_camera.w_axis.truncate().as_vec3();
    for col in [r.x_axis, r.y_axis, r.z_axis] {
        b.vec3(col);
        b.f32(0.0);
    }
    b.vec3(t);
    b.f32(1.0);
    debug_assert_eq!(b.at, DRAW_VIEW_ENV_DECODE);
    let Some(o) = occlusion else {
        return out;
    };
    b.at = 20;
    let decode = env_decode(o.near, o.far);
    b.u32(if folds_decode(decode, o.delta_m) {
        2
    } else {
        1
    });
    b.u32(u32::from(o.soft));
    b.f32(o.delta_m);
    b.at = 48;
    intrinsics(&mut b, &o.camera.k);
    b.f32(o.camera.width as f32);
    b.f32(o.camera.height as f32);
    b.f32(o.near);
    b.f32(o.far);
    for v in env_projection(&view.camera, &o.camera).to_cols_array() {
        b.f32(v as f32);
    }
    debug_assert_eq!(b.at, DRAW_VIEW_WORLD_TO_CAMERA);
    b.at = DRAW_VIEW_ENV_DECODE;
    for v in decode {
        b.f32(v);
    }
    out
}

/// Q-446 (#790): the view's pixels to the depth camera's, for E13's p_f, composed in float64
/// and rounded once: the columns G₀, G₁, G₂ and g (w 0) of G = K_d·M·K_v⁻¹ and g = K_d·t,
/// with M and t the view's camera space to the depth camera's
/// (`depth.world_to_camera · view.world_to_camera⁻¹`) and K_v, K_d each camera's f_x, f_y,
/// c_x, c_y (the parts of K the draw has always read), so that h = z_c·G·(p, 1) + g is
/// K_d applied to the point at depth z_c on pixel p's ray, and h_z its depth.
// Q-446
fn env_projection(view: &Camera, depth: &Camera) -> DMat4 {
    let k = |c: &Camera| {
        DMat3::from_cols(
            DVec3::new(c.k.x_axis.x, 0.0, 0.0),
            DVec3::new(0.0, c.k.y_axis.y, 0.0),
            DVec3::new(c.k.z_axis.x, c.k.z_axis.y, 1.0),
        )
    };
    let m = depth.world_to_camera * view.world_to_camera.inverse();
    let g = k(depth) * DMat3::from_mat4(m) * k(view).inverse();
    let t = k(depth) * m.w_axis.truncate();
    DMat4::from_cols(
        g.x_axis.extend(0.0),
        g.y_axis.extend(0.0),
        g.z_axis.extend(0.0),
        t.extend(0.0),
    )
}

/// Q-446 (#790): whether the draw's fragment stage may fold the decode into E13's weight
/// (`splat.wgsl`'s `texel_weight_folded`): an identity for every texel when A is positive
/// and finite, B positive and finite, C finite and non-negative (so every valid texel has
/// 0 < D = B − d·C ≤ B), A/B a normal float (so A/D never rounds to 0, which the decode
/// calls invalid) and |δ| below 10³⁰ (so 2δ, and 2δ·D, stay finite as the old form's 2δ
/// did). Otherwise the draw decodes each texel as before.
// Q-446
fn folds_decode([a, b, c]: [f32; 3], delta_m: f32) -> bool {
    a > 0.0
        && a.is_finite()
        && b > 0.0
        && b.is_finite()
        && c >= 0.0
        && c.is_finite()
        && a / b >= f32::MIN_POSITIVE
        && delta_m.abs() < 1.0e30
}

/// Q-340's decode terms (A, B, C) of the depth image's planes, Z = A / (B − d·C): f·n, f
/// and f − n, or n, 1 and 1 with the infinite far plane (f < n, or f not finite), in float32
/// as `occlusion.wgsl`'s `decode_terms` computes them, so the draw's decode is the same
/// operations with its view-only terms hoisted (#790): exact, Q-445.
// Q-445
fn env_decode(near: f32, far: f32) -> [f32; 3] {
    // +∞ (and NaN) fail `far <= 3.4e38`, so they take the infinite form.
    if far < near || far.is_nan() || far > 3.4e38 {
        [near, 1.0, 1.0]
    } else {
        [far * near, far, far - near]
    }
}

fn buffer_entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

/// The SH array `sh`'s `SH_BINDINGS` bindings (Q-377): range k holds bytes k·`range`
/// onwards, `range` of them or what is left; the slots past the last range repeat it.
// Q-377
fn sh_range_entries(sh: &wgpu::Buffer, range: u64) -> Vec<wgpu::BindGroupEntry<'_>> {
    let total = sh.size();
    let used = sh_ranges(total, range);
    (0..u64::from(SH_BINDINGS))
        .map(|slot| {
            let offset = slot.min(used - 1) * range;
            wgpu::BindGroupEntry {
                binding: SH_RANGE_BINDING + slot as u32,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: sh,
                    offset,
                    size: std::num::NonZeroU64::new(range.min(total - offset)),
                }),
            }
        })
        .collect()
}

/// The workgroups that cover `rows` rows: x up to 65,535, y the rest (`cull.wgsl`'s
/// `row_of` linearizes them).
fn dispatch_groups(rows: u32) -> (u32, u32) {
    let groups = rows.div_ceil(WORKGROUP);
    if groups == 0 {
        return (0, 0);
    }
    let x = groups.min(MAX_GROUPS_PER_DIMENSION);
    (x, groups.div_ceil(x))
}

/// A camera's center in stage space, −R_wᵀ t_w (E4's eye of a view).
fn camera_center(camera: &Camera) -> Vec3 {
    let r = DMat3::from_mat4(camera.world_to_camera);
    let t = camera.world_to_camera.w_axis.truncate();
    (-(r.transpose() * t)).as_vec3()
}

/// Little-endian words into a byte block.
struct Block<'a> {
    bytes: &'a mut [u8],
    at: usize,
}

impl Block<'_> {
    fn f32(&mut self, v: f32) {
        self.bytes[self.at..self.at + 4].copy_from_slice(&v.to_le_bytes());
        self.at += 4;
    }
    fn u32(&mut self, v: u32) {
        self.bytes[self.at..self.at + 4].copy_from_slice(&v.to_le_bytes());
        self.at += 4;
    }
    /// A WGSL `vec3<f32>` followed by one scalar (16 bytes).
    fn vec3(&mut self, v: Vec3) {
        self.f32(v.x);
        self.f32(v.y);
        self.f32(v.z);
    }
    /// A WGSL `mat3x3<f32>`: three columns of 16 bytes.
    fn mat3(&mut self, m: Mat3) {
        for c in [m.x_axis, m.y_axis, m.z_axis] {
            self.vec3(c);
            self.f32(0.0);
        }
    }
}

/// One instance's uniform block (`cull.wgsl`'s `Instance`, §1.4 stage 1): R(q_m), t_m,
/// s_m, E4's eye in model space o_{v,m} = P_m⁻¹(o_v), τ_m − τ₀ in float32 (computed in
/// float64, then rounded, E2), E14's gains and flags, the dispatch range (E3), the SH
/// degree min(requested, L′), the instance's index and the centers' radius, then E17's
/// trim: its mode (0 off, 1 box, 2 sphere) and its shapes as whole vec4 words (#226).
fn instance_uniform(
    draw: &ModelDraw,
    instance: u32,
    eye: Vec3,
    range: &ftgsxr_core::DispatchRange,
    count_active: bool,
) -> [u8; INSTANCE_BYTES] {
    let pose = draw.pose;
    let rotation = Mat3::from_quat(pose.rotation);
    let eye_model = (pose.rotation.inverse() * (eye - pose.translation)) / pose.scale;
    let transform = draw.transform != ColorTransform::IDENTITY;
    // Q-80: the identity transform leaves the E4 color as it is.
    let flags =
        (u32::from(transform) * FLAG_TRANSFORM) | (u32::from(count_active) * FLAG_COUNT_ACTIVE);
    let pixel_radius = match draw.mode {
        RenderMode::Centers { pixel_radius, .. } | RenderMode::Both { pixel_radius, .. } => {
            pixel_radius
        }
        RenderMode::Splats | RenderMode::Hidden => 0.0,
    };
    let mut out = [0u8; INSTANCE_BYTES];
    let mut b = Block {
        bytes: &mut out,
        at: 0,
    };
    b.mat3(rotation);
    b.vec3(pose.translation);
    b.f32(pose.scale);
    b.vec3(eye_model);
    b.f32((draw.tau - draw.model.tau0) as f32);
    b.vec3(draw.transform.gain);
    b.u32(flags);
    b.u32(range.persistent.end);
    b.u32(range.transient.start);
    b.u32(range.persistent.len() as u32 + range.transient.len() as u32);
    b.u32(u32::from(draw.sh_degree.min(draw.model.sh_degree)));
    b.u32(instance);
    b.f32(pixel_radius);
    // Q-373: the trim after the centers' radius.
    let trim = &draw.trim;
    b.u32(match trim.mode {
        TrimMode::Off => 0,
        TrimMode::Box => 1,
        TrimMode::Sphere => 2,
    });
    b.u32(0);
    b.vec3(trim.box_min);
    b.f32(0.0);
    b.vec3(trim.box_max);
    b.f32(0.0);
    b.vec3(trim.center);
    b.f32(trim.radius);
    debug_assert_eq!(b.at, INSTANCE_BYTES);
    out
}

/// A skinned clip's bones at `tau` as `cull.wgsl`'s `Bone`s, 32 bytes each (§1.4 stage 1):
/// r_b (x, y, z, w), t_b − R(r_b) c_b, which spares the shader the bone centers, and the
/// size factor of the bone's object (E19).
fn bone_block(motion: &Skin, tau0: f64, tau: f64) -> Vec<u8> {
    bones_at(motion, tau0, tau)
        .iter()
        .zip(&motion.center)
        .flat_map(|(bone, center)| {
            let center = Vec3::from_array(*center).as_dvec3();
            let offset = bone.position.as_dvec3() - bone.rotation.as_dquat() * center;
            let [x, y, z] = offset.as_vec3().to_array();
            let [i, j, k, w] = bone.rotation.to_array();
            [i, j, k, w, x, y, z, bone.scale]
        })
        .flat_map(f32::to_le_bytes)
        .collect()
}

/// The far end of E8's `Depth16` range: f = min(`far`, 128 m).
const KEY16_FAR_M: f32 = 128.0;

/// E8's `Depth16` range for one frame (§1.4 stage 1, D-5) as `cull.wgsl` reads it: the
/// bit patterns lo and hi and the shift s of `ftgsxr_core::sort_key16`, for the smallest
/// `near` and the largest `far` of the instances drawing splats (E6's defaults without
/// one). Computed whatever the tier's key; only a `Depth16` cull reads it.
// Q-474
fn key16_range(models: &[ModelDraw]) -> [u32; 3] {
    let defaults = RenderConventions::default();
    let (near, far) = models
        .iter()
        .filter(|d| matches!(d.mode, RenderMode::Splats | RenderMode::Both { .. }))
        .map(|d| (d.model.conventions.near, d.model.conventions.far))
        .reduce(|(n0, f0), (n1, f1)| (n0.min(n1), f0.max(f1)))
        .unwrap_or((defaults.near, defaults.far));
    key16_bits(near, far)
}

/// `ftgsxr_core::sort_key16`'s range for `near` and `far` (E8, Q-474): hi = bits(f) for
/// f = min(`far`, 128 m), lo = bits(`near`) kept at or below hi, and s the least shift that
/// fits hi − lo in 16 bits.
// Q-474
fn key16_bits(near: f32, far: f32) -> [u32; 3] {
    let f = far.min(KEY16_FAR_M);
    let hi = if f > 0.0 { f.to_bits() } else { 0 };
    let lo = if near > 0.0 { near.to_bits() } else { 0 }.min(hi);
    let s = (u32::BITS - (hi - lo).leading_zeros()).saturating_sub(16);
    [lo, hi, s]
}

/// The frame's uniform block (`cull.wgsl`'s `Frame`): up to two cull views as R_w, t_w,
/// W, f, c, H in float32 (E6), their count, C, `Depth16`'s range (lo, hi, s; E8) and the
/// shared sort pose (D-4).
fn frame_uniform(
    views: &[ViewParams],
    capacity: u32,
    sort_pose: &SortPose,
    key16: [u32; 3],
) -> [u8; FRAME_BYTES] {
    let mut out = [0u8; FRAME_BYTES];
    let mut b = Block {
        bytes: &mut out,
        at: 0,
    };
    for i in 0..2 {
        let start = b.at;
        if let Some(view) = views.get(i) {
            let cam = &view.camera;
            let r = DMat3::from_mat4(cam.world_to_camera).as_mat3();
            let t: DVec3 = cam.world_to_camera.w_axis.truncate();
            b.mat3(r);
            b.vec3(t.as_vec3());
            b.f32(cam.width as f32);
            b.f32(cam.k.x_axis.x as f32);
            b.f32(cam.k.y_axis.y as f32);
            b.f32(cam.k.z_axis.x as f32);
            b.f32(cam.k.z_axis.y as f32);
            b.f32(cam.height as f32);
        }
        b.at = start + VIEW_BYTES;
    }
    let [key_lo, key_hi, key_shift] = key16;
    b.u32(views.len() as u32);
    b.u32(capacity);
    b.at += 8;
    b.vec3(sort_pose.origin);
    b.at += 4;
    b.vec3(sort_pose.forward);
    b.at += 4;
    // A whole vec4 word of its own (#226).
    b.u32(key_lo);
    b.u32(key_hi);
    b.u32(key_shift);
    debug_assert_eq!(b.at + 4, FRAME_BYTES);
    out
}

// The model's uniform block is `model.rs`'s; `cull.wgsl` reads it as 64 bytes (Q-377).
const _: () = assert!(MODEL_UNIFORM_BYTES == 64);

#[cfg(test)]
mod tests {
    use super::*;

    /// #736: the times are listed in the order they were made, in seconds to the
    /// millisecond, and their total is their sum.
    #[test]
    fn compile_times_list_each_part_in_order() {
        let mut times = CompileTimes::default();
        let made = times.time("cull.wgsl", || 7);
        assert_eq!(made, 7);
        times.0[0].1 = Duration::from_millis(15);
        times.0.push(("cull_splats", Duration::from_millis(1250)));
        assert_eq!(times.to_string(), "cull.wgsl 0.015, cull_splats 1.250");
        assert_eq!(times.total(), Duration::from_millis(1265));
    }

    /// `cull.wgsl` parses and validates under naga, with every capability wgpu's Vulkan
    /// backend may offer (the device check is `SplatPasses::new`'s).
    #[test]
    fn cull_wgsl_is_valid_wgsl() {
        let source = cull_source();
        let module = naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|e| panic!("cull.wgsl parses: {}", e.emit_to_string(&source)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("cull.wgsl validates");
        for entry in [
            "cull_splats",
            "cull_splats_clip",
            "cull_centers",
            "cull_centers_clip",
            "size",
        ] {
            assert!(
                module.entry_points.iter().any(|e| e.name == *entry),
                "entry point {entry}"
            );
        }
    }

    /// `splat.wgsl` parses and validates under naga, with both entry points.
    #[test]
    fn splat_wgsl_is_valid_wgsl() {
        let source = splat_source();
        let module = naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|e| panic!("splat.wgsl parses: {}", e.emit_to_string(&source)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("splat.wgsl validates");
        for entry in ["vs_splat", "fs_splat"] {
            assert!(
                module.entry_points.iter().any(|e| e.name == *entry),
                "entry point {entry}"
            );
        }
    }

    /// `centers.wgsl` and `resolve.wgsl` parse and validate under naga, with their entry
    /// points.
    #[test]
    fn centers_and_resolve_wgsl_are_valid_wgsl() {
        for (name, source, entries) in [
            (
                "centers.wgsl",
                CENTERS_WGSL,
                &["vs_center", "fs_center"][..],
            ),
            (
                "resolve.wgsl",
                RESOLVE_WGSL,
                &["vs_resolve", "fs_resolve", "fs_resolve_mesh"],
            ),
        ] {
            let module = naga::front::wgsl::parse_str(source)
                .unwrap_or_else(|e| panic!("{name} parses: {}", e.emit_to_string(source)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name} validates: {e:?}"));
            for entry in entries {
                assert!(
                    module.entry_points.iter().any(|e| e.name == *entry),
                    "{name}: entry point {entry}"
                );
            }
        }
    }

    /// Q-340: `occlusion.wgsl`'s `depth_metres` on hand-worked values (row 333's
    /// decode, d = f(Z − n)/((f − n)Z)): with n = 0.25 and f = 10, d = 0 is 0.25 m,
    /// d = 0.5 is 2.5/5.125 m and d = 0.975 is 2.5/0.49375 m; with the infinite far plane
    /// (f < n, or f = +∞) Z = n/(1 − d), so d = 0.5 is 0.5 m and d = 0.875 is 2 m; d = 1
    /// (the far plane), d < 0 and a NaN are invalid.
    #[test]
    #[ignore = "gpu"]
    fn gpu_depth_metres_decodes_hand_worked_values() {
        let dev = SplatDevice::headless().expect("an adapter");
        let inf = f32::INFINITY;
        // (d, near, far, expected metres or None for invalid)
        let cases: [(f32, f32, f32, Option<f64>); 12] = [
            (0.0, 0.25, 10.0, Some(0.25)),
            (0.5, 0.25, 10.0, Some(2.5 / 5.125)),
            (0.975, 0.25, 10.0, Some(2.5 / 0.49375)),
            (1.0, 0.25, 10.0, None),
            (-0.1, 0.25, 10.0, None),
            (f32::NAN, 0.25, 10.0, None),
            (0.5, 0.25, 0.0, Some(0.5)),
            (0.875, 0.25, 0.0, Some(2.0)),
            (1.0, 0.25, 0.0, None),
            (0.5, 0.25, inf, Some(0.5)),
            (0.875, 0.25, inf, Some(2.0)),
            (1.0, 0.25, inf, None),
        ];
        let source = format!(
            "{OCCLUSION_WGSL}
@group(0) @binding(0) var<storage, read> cases: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> out: array<vec2<f32>>;
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    let c = cases[id.x];
    let e = depth_metres(c.x, c.y, c.z);
    out[id.x] = vec2<f32>(e.metres, select(0.0, 1.0, e.valid));
}}"
        );
        let device = dev.device();
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let input: Vec<u8> = cases
            .iter()
            .flat_map(|&(d, n, f, _)| [d, n, f, 0.0])
            .flat_map(f32::to_le_bytes)
            .collect();
        let size = (cases.len() * 8) as u64;
        let make = |usage, mapped| {
            device.create_buffer(&BufferDescriptor {
                label: None,
                size: if mapped { input.len() as u64 } else { size },
                usage,
                mapped_at_creation: mapped,
            })
        };
        let cases_buffer = make(BufferUsages::STORAGE, true);
        cases_buffer
            .slice(..)
            .get_mapped_range_mut()
            .copy_from_slice(&input);
        cases_buffer.unmap();
        let out = make(BufferUsages::STORAGE | BufferUsages::COPY_SRC, false);
        let staging = make(BufferUsages::MAP_READ | BufferUsages::COPY_DST, false);
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[buffer_entry(0, &cases_buffer), buffer_entry(1, &out)],
        });
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(cases.len() as u32, 1, 1);
        }
        enc.copy_buffer_to_buffer(&out, 0, &staging, 0, size);
        dev.queue().submit([enc.finish()]);
        staging.map_async(wgpu::MapMode::Read, .., |r| r.expect("maps"));
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("the device polls");
        let bytes = staging.get_mapped_range(..).to_vec();
        let words: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| f32::from_le_bytes(*w))
            .collect();
        for (i, &(d, n, f, expected)) in cases.iter().enumerate() {
            let (metres, valid) = (words[2 * i], words[2 * i + 1] == 1.0);
            match expected {
                Some(z) => {
                    assert!(valid, "d = {d}, n = {n}, f = {f}: valid");
                    let err = (f64::from(metres) - z).abs() / z;
                    assert!(
                        err <= 1e-6,
                        "d = {d}, n = {n}, f = {f}: {metres} m, not {z}"
                    );
                }
                None => assert!(!valid, "d = {d}, n = {n}, f = {f}: invalid, got {metres} m"),
            }
        }
        let messages = dev.take_validation_messages();
        assert!(messages.is_empty(), "validation messages: {messages:?}");
    }

    #[test]
    fn resolve_uniform_carries_the_background_and_its_switch() {
        let f = |b: &[u8], at: usize| f32::from_le_bytes(b[at..at + 4].try_into().unwrap());
        let b = resolve_uniform(Some([0.1, 0.2, 0.3]));
        assert_eq!([f(&b, 0), f(&b, 4), f(&b, 8)], [0.1, 0.2, 0.3]);
        assert_eq!(&b[12..16], &1u32.to_le_bytes());
        assert_eq!(resolve_uniform(None), [0u8; RESOLVE_BYTES]);
    }

    #[test]
    fn draw_view_uniform_lays_out_the_sizes_and_the_depth_near() {
        let cam = Camera {
            width: 64,
            height: 48,
            k: DMat3::IDENTITY,
            world_to_camera: DMat4::IDENTITY,
        };
        let view = ViewParams {
            camera: cam,
            target_size: ftgsxr_core::UVec2::new(128, 96),
        };
        let f = |b: &[u8], at: usize| f32::from_le_bytes(b[at..at + 4].try_into().unwrap());
        let b = draw_view_uniform(&view, true, None);
        assert_eq!(
            [f(&b, 0), f(&b, 4), f(&b, 8), f(&b, 12), f(&b, 16)],
            [64.0, 48.0, 128.0, 96.0, ENGINE_NEAR]
        );
        // Without an occlusion input E13's flag, mode and δ, and its depth camera's fields
        // are 0.
        assert!(b[20..32].iter().all(|&x| x == 0));
        assert!(b[48..DRAW_VIEW_WORLD_TO_CAMERA].iter().all(|&x| x == 0));
        assert!(b[DRAW_VIEW_ENV_DECODE..].iter().all(|&x| x == 0));
        assert_eq!(f(&draw_view_uniform(&view, false, None), 16), 0.0);
    }

    // Q-400: the view's f_x, f_y, c_x, c_y and its world-to-camera transform, column-major
    // with the translation last, are in every block, for the shared-center vertex stage.
    #[test]
    fn draw_view_uniform_carries_the_views_camera() {
        let mut w2c = DMat4::from_mat3(DMat3::from_cols(
            DVec3::new(1.0, 0.0, 0.0),
            DVec3::new(0.0, 0.0, -1.0),
            DVec3::new(0.0, 1.0, 0.0),
        ));
        w2c.w_axis = DVec3::new(0.25, -0.5, 4.0).extend(1.0);
        let view = ViewParams {
            camera: Camera {
                width: 64,
                height: 48,
                k: DMat3::from_cols(
                    DVec3::new(70.0, 0.0, 0.0),
                    DVec3::new(0.0, 71.0, 0.0),
                    DVec3::new(31.5, 23.5, 1.0),
                ),
                world_to_camera: w2c,
            },
            target_size: ftgsxr_core::UVec2::new(64, 48),
        };
        let b = draw_view_uniform(&view, false, None);
        let f = |at: usize| f32::from_le_bytes(b[at..at + 4].try_into().unwrap());
        assert_eq!([f(32), f(36), f(40), f(44)], [70.0, 71.0, 31.5, 23.5]);
        let m: Vec<f32> = (0..16)
            .map(|i| f(DRAW_VIEW_WORLD_TO_CAMERA + 4 * i))
            .collect();
        assert_eq!(
            m,
            [
                1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.25, -0.5, 4.0, 1.0
            ]
        );
    }

    // E13's part of the block: the flag, the mode and δ, both cameras' f_x, f_y, c_x, c_y,
    // the depth image's W × H and planes, and the view's pixels to the depth camera's
    // (Q-446), with the view's camera space to the depth camera's (a view at t_w = (0, 0, 1)
    // and a depth camera at t_w = (0.5, 0, 0), both unrotated: x_d = x_v + (0.5, 0, −1)),
    // and the planes' decode terms.
    #[test]
    fn draw_view_uniform_lays_out_e13s_block() {
        let cam = |w: u32, f: f64, t: DVec3| {
            let mut w2c = DMat4::IDENTITY;
            w2c.w_axis = t.extend(1.0);
            Camera {
                width: w,
                height: 48,
                k: DMat3::from_cols(
                    DVec3::new(f, 0.0, 0.0),
                    DVec3::new(0.0, f + 1.0, 0.0),
                    DVec3::new(32.0, 24.0, 1.0),
                ),
                world_to_camera: w2c,
            }
        };
        let view = ViewParams {
            camera: cam(64, 60.0, DVec3::new(0.0, 0.0, 1.0)),
            target_size: ftgsxr_core::UVec2::new(64, 48),
        };
        let env = EnvParams {
            camera: cam(96, 80.0, DVec3::new(0.5, 0.0, 0.0)),
            near: 0.1,
            far: 0.05,
            soft: true,
            delta_m: 0.05,
        };
        let b = draw_view_uniform(&view, false, Some(&env));
        let f = |at: usize| f32::from_le_bytes(b[at..at + 4].try_into().unwrap());
        let u = |at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
        // Q-446: the infinite far plane's terms fold into the weight.
        assert_eq!([u(20), u(24)], [2, 1]);
        assert_eq!(f(28), 0.05);
        assert_eq!([f(32), f(36), f(40), f(44)], [60.0, 61.0, 32.0, 24.0]);
        assert_eq!([f(48), f(52), f(56), f(60)], [80.0, 81.0, 32.0, 24.0]);
        assert_eq!([f(64), f(68), f(72), f(76)], [96.0, 48.0, 0.1, 0.05]);
        // Q-446: G = K_d·K_v⁻¹ (M = I) and g = K_d·(0.5, 0, −1), column-major, w 0.
        let g: Vec<f32> = (0..16).map(|i| f(80 + 4 * i)).collect();
        let expected = [
            80.0 / 60.0,
            0.0,
            0.0,
            0.0,
            0.0,
            81.0 / 61.0,
            0.0,
            0.0,
            32.0 - 80.0 * 32.0 / 60.0,
            24.0 - 81.0 * 24.0 / 61.0,
            1.0,
            0.0,
            8.0,
            -24.0,
            -1.0,
            0.0,
        ];
        for (i, (&got, want)) in g.iter().zip(expected).enumerate() {
            assert!(
                (f64::from(got) - want).abs() <= 1e-6 * want.abs().max(1.0),
                "column-major element {i}: {got}, not {want}"
            );
        }
        // Q-340's decode terms of the infinite far plane (far < near): n, 1, 1.
        let at = DRAW_VIEW_ENV_DECODE;
        assert_eq!(
            [f(at), f(at + 4), f(at + 8), f(at + 12)],
            [0.1, 1.0, 1.0, 0.0]
        );
    }

    // Q-446: the fold is taken for a decode whose terms make it an identity on every
    // texel, and left for the rest.
    #[test]
    fn folds_decode_only_where_it_is_an_identity() {
        assert!(folds_decode(env_decode(0.25, 10.0), 0.05));
        assert!(folds_decode(env_decode(0.25, f32::INFINITY), 0.0));
        assert!(folds_decode(env_decode(0.25, 0.1), -1.0));
        // n = f: C = 0, D = B for every texel.
        assert!(folds_decode(env_decode(2.0, 2.0), 0.05));
        assert!(!folds_decode(env_decode(0.0, 10.0), 0.05));
        assert!(!folds_decode(env_decode(-0.25, f32::INFINITY), 0.05));
        assert!(!folds_decode(env_decode(f32::NAN, 10.0), 0.05));
        assert!(!folds_decode(env_decode(0.25, 10.0), f32::INFINITY));
        assert!(!folds_decode(env_decode(0.25, 10.0), f32::NAN));
        // 2δ would overflow (the old form's weight 1, the fold's 0).
        assert!(!folds_decode(env_decode(0.25, 10.0), 1.0e31));
        assert!(folds_decode(env_decode(0.25, 10.0), 1.0e29));
        // f·n overflows: A = +∞.
        assert!(!folds_decode(env_decode(2.0, 3.0e38), 0.05));
        // A/B below the normal floats: A/D could round to 0.
        assert!(!folds_decode(env_decode(1.0e-39, 1.0), 0.05));
    }

    // #790: the decode's plane terms in float32, as `decode_terms` works them out: f·n, f
    // and f − n for a finite far plane, n, 1 and 1 for an infinite one (f < n, f = +∞, or
    // a NaN, which fails `far <= 3.4e38` as in the shader).
    #[test]
    fn env_decode_gives_the_planes_terms() {
        assert_eq!(env_decode(0.25, 10.0), [0.25 * 10.0, 10.0, 10.0 - 0.25]);
        assert_eq!(
            env_decode(0.3, 7.0),
            [7.0f32 * 0.3f32, 7.0, 7.0f32 - 0.3f32]
        );
        assert_eq!(env_decode(0.25, 0.1), [0.25, 1.0, 1.0]);
        assert_eq!(env_decode(0.25, f32::INFINITY), [0.25, 1.0, 1.0]);
        assert_eq!(env_decode(0.25, f32::NAN), [0.25, 1.0, 1.0]);
        assert_eq!(
            env_decode(0.25, 3.4e38),
            [3.4e38f32 * 0.25, 3.4e38, 3.4e38 - 0.25]
        );
    }

    #[test]
    fn dispatch_groups_cover_the_rows() {
        assert_eq!(dispatch_groups(0), (0, 0));
        assert_eq!(dispatch_groups(1), (1, 1));
        assert_eq!(dispatch_groups(256), (1, 1));
        assert_eq!(dispatch_groups(257), (2, 1));
        let rows = 65_535 * 256 + 1;
        let (x, y) = dispatch_groups(rows);
        assert_eq!((x, y), (65_535, 2));
        assert!(u64::from(x) * u64::from(y) * 256 >= u64::from(rows));
    }

    #[test]
    fn camera_center_is_minus_r_transpose_t() {
        // A camera at (1, 2, 3) looking along +z with OpenCV axes: R_w = I, t_w = −p.
        let mut w2c = DMat4::IDENTITY;
        w2c.w_axis = ftgsxr_core::DVec3::new(-1.0, -2.0, -3.0).extend(1.0);
        let cam = Camera {
            width: 4,
            height: 4,
            k: DMat3::IDENTITY,
            world_to_camera: w2c,
        };
        assert_eq!(camera_center(&cam), Vec3::new(1.0, 2.0, 3.0));
    }

    /// The cull's k̄₁₆ from `key16_bits`, as `cull.wgsl`'s `sort_key` computes it, equals
    /// `ftgsxr_core::sort_key16`, the CPU oracle, for E6's defaults, a nearer far plane,
    /// several near planes and the degenerate ranges of Q-474.
    #[test]
    fn key16_bits_give_the_core_key() {
        let shader = |depth: f32, [lo, hi, s]: [u32; 3]| {
            // `cull.wgsl`'s `!(depth > 0.0)`: not positive, or NaN.
            if depth.is_nan() || depth <= 0.0 {
                return (hi - lo) >> s;
            }
            (hi - depth.to_bits().clamp(lo, hi)) >> s
        };
        assert_eq!(key16_bits(0.01, 1e10), [0x3C23_D70A, 0x4300_0000, 11]);
        let depths = [
            1e-6, 0.005, 0.01, 0.3, 1.0, 1.5, 7.25, 64.0, 100.0, 128.0, 500.0, 1e9,
        ];
        for (near, far) in [
            (0.01, 1e10),
            (0.01, 64.0),
            (0.2, 1e10),
            (1.0, 1.0 + 1.0 / 256.0),
            (0.0, 1e10),
            (-1.0, 50.0),
            (200.0, 1e10),
            (0.01, -5.0),
        ] {
            let bits = key16_bits(near, far);
            for d in depths {
                let want = ftgsxr_core::sort_key16(d, near, far).map(u32::from);
                assert_eq!(
                    Some(shader(d, bits)),
                    want,
                    "depth {d}, planes {near}, {far}"
                );
            }
        }
    }

    #[test]
    fn frame_uniform_lays_out_the_views_and_the_sort_pose() {
        let mut w2c = DMat4::IDENTITY;
        w2c.w_axis = ftgsxr_core::DVec3::new(0.5, -1.0, 2.0).extend(1.0);
        let cam = Camera {
            width: 64,
            height: 48,
            k: DMat3::from_cols(
                DVec3::new(60.0, 0.0, 0.0),
                DVec3::new(0.0, 61.0, 0.0),
                DVec3::new(32.0, 24.0, 1.0),
            ),
            world_to_camera: w2c,
        };
        let view = ViewParams {
            camera: cam,
            target_size: ftgsxr_core::UVec2::new(64, 48),
        };
        let pose = SortPose {
            origin: Vec3::new(7.0, 8.0, 9.0),
            forward: Vec3::new(0.0, 0.0, 1.0),
        };
        let bytes = frame_uniform(&[view], 1000, &pose, [0x3C23_D70A, 0x4300_0000, 11]);
        let f = |at: usize| f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        let u = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        // R_w = I as three 16-byte columns.
        assert_eq!([f(0), f(20), f(40)], [1.0, 1.0, 1.0]);
        assert_eq!([f(48), f(52), f(56), f(60)], [0.5, -1.0, 2.0, 64.0]);
        assert_eq!(
            [f(64), f(68), f(72), f(76), f(80)],
            [60.0, 61.0, 32.0, 24.0, 48.0]
        );
        assert_eq!([u(192), u(196)], [1, 1000]);
        assert_eq!([f(208), f(212), f(216)], [7.0, 8.0, 9.0]);
        assert_eq!([f(224), f(228), f(232)], [0.0, 0.0, 1.0]);
        // E8's `Depth16` range (lo, hi, s), a vec4 word after the sort pose.
        assert_eq!([u(240), u(244), u(248)], [0x3C23_D70A, 0x4300_0000, 11]);
    }
}
