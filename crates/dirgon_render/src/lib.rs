//! Dirgon renderer: wgpu forward+ style PBR with reverse-Z, 4x MSAA HDR, cascaded shadow maps,
//! image-based lighting from an HDR environment, height fog, bloom and ACES tonemapping.

mod obscurance;
pub mod culling;
pub mod resources;
pub mod types;
pub mod ui;

use std::sync::Arc;

use anyhow::{Context, Result};
use dirgon_assets::{AlphaMode, EnvironmentData, ModelData, PrimitiveData, TextureData};
use glam::{Mat4, Vec3};
use wgpu::util::DeviceExt;

pub use culling::Frustum;
pub use resources::{GpuModel, KitPiece, MaterialDesc, MaterialId, MeshId, ModelId, ModelPart, TextureId};
// (TrackedResources is defined in this file.)
pub use types::{LineVertex, MAX_POINT_LIGHTS, Particle};
pub use ui::{Align, UiBlend, UiFrame};

use resources::Resources;
use types::*;

const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const SHADOW_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const CAPTURE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
const CASCADES: usize = 4;
const BLOOM_LEVELS: usize = 6;

#[derive(Clone, Debug)]
pub struct RendererSettings {
    /// Studio fill light in camera space for the first-person layer only.
    pub overlay_fill: Vec3,
    /// Zero disables both extra screen-space contact shading passes.
    pub contact_shading: f32,
    pub msaa: u32,
    pub shadow_resolution: u32,
    pub vsync: bool,
    /// View-space far distance of each shadow cascade (metres).
    pub cascade_splits: [f32; 4],
    /// Parts whose bounding radius / distance is below this are skipped (small-detail culling).
    pub detail_cull: f32,
    /// Parts smaller than this radius (m) do not cast shadows into cascades 2 and 3.
    pub far_shadow_min_radius: f32,
    /// Maximum projected LOD error in pixels.
    pub lod_pixel_error: f32,
    /// Maximum LOD error in shadow-map texels.
    pub lod_shadow_texels: f32,
}

impl Default for RendererSettings {
    fn default() -> Self {
        Self {
            overlay_fill: Vec3::ZERO,
            contact_shading: 0.0,
            msaa: 4,
            shadow_resolution: 2048,
            vsync: true,
            cascade_splits: [10.0, 30.0, 85.0, 220.0],
            detail_cull: 0.004,
            far_shadow_min_radius: 0.6,
            lod_pixel_error: 1.0,
            lod_shadow_texels: 1.5,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub position: Vec3,
    /// World → view.
    pub view: Mat4,
    pub fov_y: f32,
    pub near: f32,
}

impl Camera {
    pub fn look_at(eye: Vec3, target: Vec3, fov_y: f32) -> Self {
        Self { position: eye, view: glam::camera::rh::view::look_at_mat4(eye, target, Vec3::Y), fov_y, near: 0.1 }
    }
    pub fn projection(&self, aspect: f32) -> Mat4 {
        glam::camera::rh::proj::directx::perspective_infinite_reverse(self.fov_y, aspect, self.near)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tonemapper {
    /// Filmic, desaturates highlights.
    Aces,
    /// Khronos PBR Neutral: true-to-albedo, bright and saturated.
    PbrNeutral,
    /// AgX with the "punchy" look.
    AgxPunchy,
}

/// Approximate RGB of a black body at `kelvin`, normalised so 6500 K = (1,1,1).
pub fn white_balance_gains(kelvin: f32) -> Vec3 {
    fn bb(k: f32) -> Vec3 {
        let t = k / 100.0;
        let r = if t <= 66.0 { 255.0 } else { 329.698_73 * (t - 60.0).powf(-0.133_204_76) };
        let g = if t <= 66.0 { 99.470_8 * t.ln() - 161.119_57 } else { 288.122_17 * (t - 60.0).powf(-0.075_514_85) };
        let b = if t >= 66.0 {
            255.0
        } else if t <= 19.0 {
            0.0
        } else {
            138.517_73 * (t - 10.0).ln() - 305.044_8
        };
        Vec3::new(r, g, b).clamp(Vec3::ZERO, Vec3::splat(255.0)) / 255.0
    }
    let g = bb(kelvin) / bb(6500.0);
    g / g.dot(Vec3::new(0.2126, 0.7152, 0.0722))
}

/// Artist-facing lighting / post settings for a frame.
#[derive(Clone, Debug)]
pub struct Lighting {
    pub exposure: f32,
    pub ibl_intensity: f32,
    pub sky_intensity: f32,
    pub sun_intensity: f32,
    pub shadow_strength: f32,
    pub fog_density: f32,
    pub fog_height_falloff: f32,
    pub fog_base_height: f32,
    pub fog_max_opacity: f32,
    pub fog_sun_scatter: f32,
    pub bloom_strength: f32,
    pub saturation: f32,
    pub contrast: f32,
    pub vignette: f32,
    pub tonemapper: Tonemapper,
    /// Scene "white light" temperature: < 6500 K warms the image, > 6500 K cools it.
    pub color_temperature: f32,
    /// Extra saturation for muted colours (0 = off).
    pub vibrance: f32,
    /// Multiplier on the automatic (sky-derived) fog colour, e.g. warm smog.
    pub fog_tint: [f32; 3],
}

impl Default for Lighting {
    fn default() -> Self {
        Self {
            exposure: 1.0,
            ibl_intensity: 1.0,
            sky_intensity: 1.0,
            sun_intensity: 1.0,
            shadow_strength: 1.0,
            fog_density: 0.0035,
            fog_height_falloff: 0.02,
            fog_base_height: 0.0,
            fog_max_opacity: 0.85,
            fog_sun_scatter: 0.6,
            bloom_strength: 0.04,
            saturation: 1.08,
            contrast: 1.0,
            vignette: 0.35,
            tonemapper: Tonemapper::Aces,
            color_temperature: 6500.0,
            vibrance: 0.0,
            fog_tint: [1.0, 1.0, 1.0],
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct DrawInstance {
    pub model: ModelId,
    pub transform: Mat4,
    /// Offset into the frame's joint palette for skinned models.
    pub joint_offset: u32,
}

impl DrawInstance {
    pub fn new(model: ModelId, transform: Mat4) -> Self {
        Self { model, transform, joint_offset: 0 }
    }
}

/// Dynamic point light (unshadowed). `color` is linear RGB already multiplied by intensity;
/// the light fades smoothly to zero at `range` metres.
#[derive(Clone, Copy, Debug)]
pub struct PointLight {
    pub position: Vec3,
    pub range: f32,
    pub color: Vec3,
}

pub struct FrameInput<'a> {
    pub camera: Camera,
    pub draws: &'a [DrawInstance],
    /// First-person layer (weapon in hands): drawn after the scene over a cleared depth buffer
    /// with its own field of view, so it never clips into walls and ignores scope zoom.
    pub overlay: &'a [DrawInstance],
    pub overlay_particles: &'a [Particle],
    pub overlay_fov: f32,
    pub lights: &'a [PointLight],
    pub joint_palette: &'a [Mat4],
    pub lines: &'a [LineVertex],
    pub lighting: &'a Lighting,
    pub time: f32,
    pub ui: &'a UiFrame,
    pub particles: &'a [Particle],
}

#[derive(Clone, Copy, Debug, Default)]
pub struct RenderStats {
    pub draw_calls: u32,
    pub instances: u32,
    pub triangles: u64,
    pub shadow_draw_calls: u32,
    pub culled: u32,
    pub cpu_ms: f32,
    pub texture_mb: f32,
    pub geometry_mb: f32,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
struct PipeKey {
    skinned: bool,
    /// 0 opaque, 1 mask, 2 blend
    alpha: u8,
    double_sided: bool,
}

impl PipeKey {
    fn index(&self) -> usize {
        (self.skinned as usize) * 6 + (self.alpha as usize) * 2 + self.double_sided as usize
    }
}

/// Outline hulls: after the opaque batches, before the sky and blended ones.
fn draw_outlines(
    pass: &mut wgpu::RenderPass<'_>,
    list: &[Batch],
    base: u32,
    pipes: &[wgpu::RenderPipeline],
    res: &Resources,
    stats: &mut RenderStats,
) {
    let mut i = 0;
    while i < list.len() {
        let b = &list[i];
        let mut j = i + 1;
        while j < list.len() && list[j].key == b.key {
            j += 1;
        }
        pass.set_pipeline(&pipes[b.pipe]);
        pass.set_bind_group(1, &res.materials[b.material.0 as usize].bind_group, &[]);
        let mesh = &res.meshes[b.mesh.0 as usize];
        pass.set_vertex_buffer(0, mesh.vertices.slice(..));
        if let Some(s) = &mesh.skin {
            pass.set_vertex_buffer(2, s.slice(..));
        }
        pass.set_index_buffer(mesh.indices.slice(..), wgpu::IndexFormat::Uint32);
        let (first, count, _) = mesh.lods[b.lod as usize];
        pass.draw_indexed(first..first + count, 0, base + i as u32..base + j as u32);
        stats.draw_calls += 1;
        i = j;
    }
}

struct Environment {
    env_view: wgpu::TextureView,
    sky_view: wgpu::TextureView,
    env_mips: u32,
    env_height: u32,
    sh: [[f32; 3]; 9],
    sun_dir: Vec3,
    sun_irradiance: Vec3,
}

struct Targets {
    msaa_color: Option<wgpu::TextureView>,
    hdr: wgpu::TextureView,
    depth: wgpu::TextureView,
    bloom: Vec<(wgpu::TextureView, u32, u32)>,
    /// (bind group, params buffer) for: down passes (BLOOM_LEVELS), up passes (BLOOM_LEVELS-1), tonemap.
    bloom_down: Vec<(wgpu::BindGroup, wgpu::Buffer)>,
    bloom_up: Vec<(wgpu::BindGroup, wgpu::Buffer)>,
    tonemap: (wgpu::BindGroup, wgpu::Buffer),
}

struct Batch {
    key: u64,
    pipe: usize,
    material: MaterialId,
    mesh: MeshId,
    lod: u8,
    instance: InstanceRaw,
    depth: f32,
}

/// Meshes and models created while tracking was on (one streaming cell).
#[derive(Default, Debug, Clone)]
pub struct TrackedResources {
    pub meshes: Vec<MeshId>,
    pub models: Vec<ModelId>,
}

pub struct Renderer {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    surface: wgpu::Surface<'static>,
    pub config: wgpu::SurfaceConfiguration,
    pub settings: RendererSettings,
    pub adapter_info: wgpu::AdapterInfo,
    res: Resources,
    tracking: Option<TrackedResources>,

    contacts: obscurance::Obscurance,
    contact_maps: obscurance::Surfaces,
    frame_layout: wgpu::BindGroupLayout,
    shadow_layout: wgpu::BindGroupLayout,
    post_layout: wgpu::BindGroupLayout,
    frame_buffer: wgpu::Buffer,
    frame_bind_group: wgpu::BindGroup,
    overlay_frame_buffer: wgpu::Buffer,
    overlay_frame_bind_group: wgpu::BindGroup,
    shadow_pass_buffer: wgpu::Buffer,
    shadow_bind_group: wgpu::BindGroup,
    joint_buffer: wgpu::Buffer,
    joint_capacity: usize,
    instance_buffer: wgpu::Buffer,
    instance_capacity: usize,
    line_buffer: wgpu::Buffer,
    line_capacity: usize,

    _shadow_texture: wgpu::Texture,
    shadow_layer_views: Vec<wgpu::TextureView>,
    shadow_array_view: wgpu::TextureView,
    shadow_sampler: wgpu::Sampler,
    env_sampler: wgpu::Sampler,
    post_sampler: wgpu::Sampler,
    environment: Environment,

    main_pipelines: Vec<wgpu::RenderPipeline>,
    outline_pipelines: Vec<wgpu::RenderPipeline>, // [static, skinned]
    shadow_pipelines: Vec<wgpu::RenderPipeline>, // [static opaque, static mask, skinned opaque, skinned mask]
    sky_pipeline: wgpu::RenderPipeline,
    line_pipeline: wgpu::RenderPipeline,
    particle_add_pipeline: wgpu::RenderPipeline,
    particle_alpha_pipeline: wgpu::RenderPipeline,
    particle_buffer: wgpu::Buffer,
    particle_capacity: usize,
    particle_scratch: Vec<Particle>,
    bloom_down_pipeline: wgpu::RenderPipeline,
    bloom_up_pipeline: wgpu::RenderPipeline,
    tonemap_pipeline: wgpu::RenderPipeline,
    tonemap_capture_pipeline: wgpu::RenderPipeline,
    targets: Targets,
    ui: ui::UiRenderer,

    pending_screenshot: Option<std::path::PathBuf>,
    pub stats: RenderStats,
    batches: Vec<Batch>,
    outline_batches: Vec<Batch>,
    overlay_batches: Vec<Batch>,
    shadow_batches: Vec<Vec<Batch>>,
    instance_data: Vec<InstanceRaw>,
}

fn shader(device: &wgpu::Device, label: &str, src: &str) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(label), source: wgpu::ShaderSource::Wgsl(src.into()) })
}

fn uniform_entry(binding: u32, vis: wgpu::ShaderStages, dynamic: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: vis,
        ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: dynamic, min_binding_size: None },
        count: None,
    }
}

fn storage_entry(binding: u32, vis: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: vis,
        ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
        count: None,
    }
}

fn texture_entry(binding: u32, dim: wgpu::TextureViewDimension, sample: wgpu::TextureSampleType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture { sample_type: sample, view_dimension: dim, multisampled: false },
        count: None,
    }
}

fn sampler_entry(binding: u32, ty: wgpu::SamplerBindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(ty), count: None }
}

fn m4(m: &Mat4) -> M4 {
    m.to_cols_array_2d()
}

fn create_env_texture(device: &wgpu::Device, queue: &wgpu::Queue, w: u32, h: u32, mips: &[Vec<half::f16>], label: &str) -> wgpu::TextureView {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: mips.len() as u32,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let (mut mw, mut mh) = (w, h);
    for (level, data) in mips.iter().enumerate() {
        queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: level as u32, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            bytemuck::cast_slice(data),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(8 * mw), rows_per_image: Some(mh) },
            wgpu::Extent3d { width: mw, height: mh, depth_or_array_layers: 1 },
        );
        mw = (mw / 2).max(1);
        mh = (mh / 2).max(1);
    }
    tex.create_view(&wgpu::TextureViewDescriptor::default())
}

impl Renderer {
    pub fn new(window: Arc<winit::window::Window>, settings: RendererSettings) -> Result<Self> {
        let mut inst_desc = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
        if std::env::var("WGPU_BACKEND").is_err() {
            inst_desc.backends = wgpu::Backends::PRIMARY;
        }
        let instance = wgpu::Instance::new(inst_desc);
        let surface = instance.create_surface(window.clone()).context("creating surface")?;
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: Some(&surface),
            apply_limit_buckets: false,
        }))
        .context("no suitable GPU adapter")?;
        let adapter_info = adapter.get_info();
        log::info!("GPU: {} ({:?}, driver {} {})", adapter_info.name, adapter_info.backend, adapter_info.driver, adapter_info.driver_info);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("dirgon device"),
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .context("creating device")?;

        let size = window.inner_size();
        let caps = surface.get_capabilities(&adapter);
        let mut config = surface
            .get_default_config(&adapter, size.width.max(1), size.height.max(1))
            .context("surface not supported by adapter")?;
        config.format = caps.formats.iter().copied().find(|f| f.is_srgb()).unwrap_or(caps.formats[0]);
        config.present_mode = if settings.vsync { wgpu::PresentMode::AutoVsync } else { wgpu::PresentMode::AutoNoVsync };
        config.desired_maximum_frame_latency = 2;
        surface.configure(&device, &config);
        log::info!("surface {:?} {}x{} {:?}", config.format, config.width, config.height, config.present_mode);

        let res = Resources::new(&device, &queue);

        // ---- layouts --------------------------------------------------------------------------
        let vf = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let frame_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("frame"),
            entries: &[
                uniform_entry(0, vf, false),
                texture_entry(1, wgpu::TextureViewDimension::D2Array, wgpu::TextureSampleType::Depth),
                sampler_entry(2, wgpu::SamplerBindingType::Comparison),
                texture_entry(3, wgpu::TextureViewDimension::D2, wgpu::TextureSampleType::Float { filterable: true }),
                texture_entry(4, wgpu::TextureViewDimension::D2, wgpu::TextureSampleType::Float { filterable: true }),
                sampler_entry(5, wgpu::SamplerBindingType::Filtering),
                storage_entry(6, wgpu::ShaderStages::VERTEX),
            ],
        });
        let shadow_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shadow pass"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX, true), storage_entry(1, wgpu::ShaderStages::VERTEX)],
        });
        let post_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("post"),
            entries: &[
                texture_entry(0, wgpu::TextureViewDimension::D2, wgpu::TextureSampleType::Float { filterable: true }),
                sampler_entry(1, wgpu::SamplerBindingType::Filtering),
                uniform_entry(2, wgpu::ShaderStages::FRAGMENT, false),
                texture_entry(3, wgpu::TextureViewDimension::D2, wgpu::TextureSampleType::Float { filterable: true }),
            ],
        });

        // ---- static GPU objects ---------------------------------------------------------------
        let frame_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame uniform"),
            size: std::mem::size_of::<FrameUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let overlay_frame_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("overlay frame uniform"),
            size: std::mem::size_of::<FrameUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let shadow_pass_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shadow pass uniforms"),
            size: (std::mem::size_of::<ShadowPassUniform>() * CASCADES) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let joint_capacity = 4096;
        let joint_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("joint palette"),
            size: (joint_capacity * 64) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let instance_capacity = 16384;
        let instance_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("instances"),
            size: (instance_capacity * std::mem::size_of::<InstanceRaw>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let line_capacity = 65536;
        let line_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("debug lines"),
            size: (line_capacity * std::mem::size_of::<LineVertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let shadow_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shadow cascades"),
            size: wgpu::Extent3d { width: settings.shadow_resolution, height: settings.shadow_resolution, depth_or_array_layers: CASCADES as u32 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: SHADOW_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let shadow_layer_views = (0..CASCADES as u32)
            .map(|i| {
                shadow_texture.create_view(&wgpu::TextureViewDescriptor {
                    label: Some("shadow layer"),
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    base_array_layer: i,
                    array_layer_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        let shadow_array_view = shadow_texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("shadow array"),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shadow cmp"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        let env_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("env"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let post_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("post"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let env_data = EnvironmentData::procedural();
        let environment = Self::make_environment(&device, &queue, &env_data);
        let frame_bind_group =
            Self::make_frame_bind_group(&device, &frame_layout, &frame_buffer, &shadow_array_view, &shadow_sampler, &environment, &env_sampler, &joint_buffer);
        let overlay_frame_bind_group = Self::make_frame_bind_group(
            &device,
            &frame_layout,
            &overlay_frame_buffer,
            &shadow_array_view,
            &shadow_sampler,
            &environment,
            &env_sampler,
            &joint_buffer,
        );
        let shadow_bind_group = Self::make_shadow_bind_group(&device, &shadow_layout, &shadow_pass_buffer, &joint_buffer);

        // ---- pipelines ------------------------------------------------------------------------
        let common = include_str!("shaders/common.wgsl");
        let main_src = format!(
            "{common}\n{}\n{}\n{}",
            include_str!("shaders/pbr.wgsl"),
            include_str!("shaders/sky.wgsl"),
            include_str!("shaders/lines.wgsl")
        );
        let main_module = shader(&device, "main", &main_src);
        let particle_module = shader(&device, "particles", &format!("{common}\n{}", include_str!("shaders/particles.wgsl")));
        let shadow_module = shader(&device, "shadow", include_str!("shaders/shadow.wgsl"));
        let post_module = shader(&device, "post", include_str!("shaders/post.wgsl"));

        let main_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("main"),
            bind_group_layouts: &[Some(&frame_layout), Some(&res.material_layout)],
            immediate_size: 0,
        });
        let msaa = settings.msaa;
        let mut main_pipelines = Vec::new();
        for skinned in [false, true] {
            for alpha in 0u8..3 {
                for double_sided in [false, true] {
                    let key = PipeKey { skinned, alpha, double_sided };
                    debug_assert_eq!(key.index(), main_pipelines.len());
                    let buffers_static = [Some(vertex_layout()), Some(instance_layout())];
                    let buffers_skinned = [Some(vertex_layout()), Some(instance_layout()), Some(skin_layout())];
                    main_pipelines.push(device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                        label: Some(&format!("pbr {key:?}")),
                        layout: Some(&main_layout),
                        vertex: wgpu::VertexState {
                            module: &main_module,
                            entry_point: Some(if skinned { "vs_skinned" } else { "vs_static" }),
                            compilation_options: Default::default(),
                            buffers: if skinned { &buffers_skinned } else { &buffers_static },
                        },
                        primitive: wgpu::PrimitiveState {
                            topology: wgpu::PrimitiveTopology::TriangleList,
                            front_face: wgpu::FrontFace::Ccw,
                            cull_mode: if double_sided { None } else { Some(wgpu::Face::Back) },
                            ..Default::default()
                        },
                        depth_stencil: Some(wgpu::DepthStencilState {
                            format: DEPTH_FORMAT,
                            depth_write_enabled: Some(alpha != 2),
                            depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                            stencil: Default::default(),
                            bias: Default::default(),
                        }),
                        multisample: wgpu::MultisampleState { count: msaa, mask: !0, alpha_to_coverage_enabled: alpha == 1 && msaa > 1 },
                        fragment: Some(wgpu::FragmentState {
                            module: &main_module,
                            entry_point: Some("fs_main"),
                            compilation_options: Default::default(),
                            targets: &[Some(wgpu::ColorTargetState {
                                format: HDR_FORMAT,
                                blend: (alpha == 2).then_some(wgpu::BlendState::ALPHA_BLENDING),
                                write_mask: wgpu::ColorWrites::ALL,
                            })],
                        }),
                        multiview_mask: None,
                        cache: None,
                    }));
                }
            }
        }
        // Inverted hull: only the extruded back faces survive front culling.
        let outline_pipelines: Vec<wgpu::RenderPipeline> = [false, true]
            .into_iter()
            .map(|skinned| {
                let buffers_static = [Some(vertex_layout()), Some(instance_layout())];
                let buffers_skinned = [Some(vertex_layout()), Some(instance_layout()), Some(skin_layout())];
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("outline"),
                    layout: Some(&main_layout),
                    vertex: wgpu::VertexState {
                        module: &main_module,
                        entry_point: Some(if skinned { "vs_outline_skinned" } else { "vs_outline_static" }),
                        compilation_options: Default::default(),
                        buffers: if skinned { &buffers_skinned } else { &buffers_static },
                    },
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        front_face: wgpu::FrontFace::Ccw,
                        cull_mode: Some(wgpu::Face::Front),
                        ..Default::default()
                    },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: DEPTH_FORMAT,
                        depth_write_enabled: Some(true),
                        depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                        stencil: Default::default(),
                        bias: Default::default(),
                    }),
                    multisample: wgpu::MultisampleState { count: msaa, mask: !0, alpha_to_coverage_enabled: false },
                    fragment: Some(wgpu::FragmentState {
                        module: &main_module,
                        entry_point: Some("fs_outline"),
                        compilation_options: Default::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: HDR_FORMAT,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    multiview_mask: None,
                    cache: None,
                })
            })
            .collect();

        let shadow_opaque_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shadow opaque"),
            bind_group_layouts: &[Some(&shadow_layout)],
            immediate_size: 0,
        });
        let shadow_mask_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shadow mask"),
            bind_group_layouts: &[Some(&shadow_layout), Some(&res.material_layout)],
            immediate_size: 0,
        });
        let mut shadow_pipelines = Vec::new();
        for skinned in [false, true] {
            for mask in [false, true] {
                let buffers_static = [Some(vertex_layout()), Some(instance_layout())];
                let buffers_skinned = [Some(vertex_layout()), Some(instance_layout()), Some(skin_layout())];
                shadow_pipelines.push(device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("shadow"),
                    layout: Some(if mask { &shadow_mask_layout } else { &shadow_opaque_layout }),
                    vertex: wgpu::VertexState {
                        module: &shadow_module,
                        entry_point: Some(if skinned { "vs_skinned" } else { "vs_static" }),
                        compilation_options: Default::default(),
                        buffers: if skinned { &buffers_skinned } else { &buffers_static },
                    },
                    primitive: wgpu::PrimitiveState { cull_mode: None, unclipped_depth: false, ..Default::default() },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: SHADOW_FORMAT,
                        depth_write_enabled: Some(true),
                        depth_compare: Some(wgpu::CompareFunction::LessEqual),
                        stencil: Default::default(),
                        bias: wgpu::DepthBiasState { constant: 2, slope_scale: 2.0, clamp: 0.0 },
                    }),
                    multisample: Default::default(),
                    fragment: mask.then(|| wgpu::FragmentState {
                        module: &shadow_module,
                        entry_point: Some("fs_mask"),
                        compilation_options: Default::default(),
                        targets: &[],
                    }),
                    multiview_mask: None,
                    cache: None,
                }));
            }
        }

        let frame_only_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("frame only"),
            bind_group_layouts: &[Some(&frame_layout)],
            immediate_size: 0,
        });
        let sky_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sky"),
            layout: Some(&frame_only_layout),
            vertex: wgpu::VertexState { module: &main_module, entry_point: Some("vs_sky"), compilation_options: Default::default(), buffers: &[] },
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState { count: msaa, ..Default::default() },
            fragment: Some(wgpu::FragmentState {
                module: &main_module,
                entry_point: Some("fs_sky"),
                compilation_options: Default::default(),
                targets: &[Some(HDR_FORMAT.into())],
            }),
            multiview_mask: None,
            cache: None,
        });
        let line_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("lines"),
            layout: Some(&frame_only_layout),
            vertex: wgpu::VertexState {
                module: &main_module,
                entry_point: Some("vs_line"),
                compilation_options: Default::default(),
                buffers: &[Some(line_layout())],
            },
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::LineList, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState { count: msaa, ..Default::default() },
            fragment: Some(wgpu::FragmentState {
                module: &main_module,
                entry_point: Some("fs_line"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let particle_pipeline = |additive: bool| {
            let blend = if additive {
                wgpu::BlendState {
                    color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
                    alpha: wgpu::BlendComponent::REPLACE,
                }
            } else {
                wgpu::BlendState::ALPHA_BLENDING
            };
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("particles"),
                layout: Some(&frame_only_layout),
                vertex: wgpu::VertexState {
                    module: &particle_module,
                    entry_point: Some("vs_particle"),
                    compilation_options: Default::default(),
                    buffers: &[Some(particle_layout())],
                },
                primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState { count: msaa, ..Default::default() },
                fragment: Some(wgpu::FragmentState {
                    module: &particle_module,
                    entry_point: Some("fs_particle"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState { format: HDR_FORMAT, blend: Some(blend), write_mask: wgpu::ColorWrites::ALL })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let particle_add_pipeline = particle_pipeline(true);
        let particle_alpha_pipeline = particle_pipeline(false);
        let particle_capacity = 4096;
        let particle_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("particles"),
            size: (particle_capacity * std::mem::size_of::<Particle>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let post_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("post"),
            bind_group_layouts: &[Some(&post_layout)],
            immediate_size: 0,
        });
        let post_pipeline = |label: &str, entry: &str, format: wgpu::TextureFormat, blend: Option<wgpu::BlendState>| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&post_pl),
                vertex: wgpu::VertexState {
                    module: &post_module,
                    entry_point: Some("vs_fullscreen"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &post_module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState { format, blend, write_mask: wgpu::ColorWrites::ALL })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let additive = wgpu::BlendState {
            color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
            alpha: wgpu::BlendComponent::REPLACE,
        };
        let bloom_down_pipeline = post_pipeline("bloom down", "fs_bloom_down", HDR_FORMAT, None);
        let bloom_up_pipeline = post_pipeline("bloom up", "fs_bloom_up", HDR_FORMAT, Some(additive));
        let tonemap_pipeline = post_pipeline("tonemap", "fs_tonemap", config.format, None);
        let tonemap_capture_pipeline = post_pipeline("tonemap capture", "fs_tonemap", CAPTURE_FORMAT, None);

        let targets = Self::make_targets(&device, &post_layout, &post_sampler, config.width, config.height, msaa);
        let contacts = obscurance::Obscurance::new(&device, msaa);
        let contact_maps = contacts.surfaces(&device,&targets.depth,config.width,config.height);
        let ui = ui::UiRenderer::new(&device, config.format, CAPTURE_FORMAT, &res.textures[res.white_srgb.0 as usize].view);

        Ok(Self {
            device,
            queue,
            surface,
            config,
            settings,
            adapter_info,
            res,
            tracking: None,
            contacts,contact_maps,
            frame_layout,
            shadow_layout,
            post_layout,
            frame_buffer,
            frame_bind_group,
            overlay_frame_buffer,
            overlay_frame_bind_group,
            shadow_pass_buffer,
            shadow_bind_group,
            joint_buffer,
            joint_capacity,
            instance_buffer,
            instance_capacity,
            line_buffer,
            line_capacity,
            _shadow_texture: shadow_texture,
            shadow_layer_views,
            shadow_array_view,
            shadow_sampler,
            env_sampler,
            post_sampler,
            environment,
            main_pipelines,
            outline_pipelines,
            shadow_pipelines,
            sky_pipeline,
            line_pipeline,
            particle_add_pipeline,
            particle_alpha_pipeline,
            particle_buffer,
            particle_capacity,
            particle_scratch: Vec::new(),
            bloom_down_pipeline,
            bloom_up_pipeline,
            tonemap_pipeline,
            tonemap_capture_pipeline,
            targets,
            ui,
            pending_screenshot: None,
            stats: RenderStats::default(),
            batches: Vec::new(),
            outline_batches: Vec::new(),
            overlay_batches: Vec::new(),
            shadow_batches: (0..CASCADES).map(|_| Vec::new()).collect(),
            instance_data: Vec::new(),
        })
    }

    fn make_environment(device: &wgpu::Device, queue: &wgpu::Queue, e: &EnvironmentData) -> Environment {
        let env_view = create_env_texture(device, queue, e.env_width, e.env_height, &e.env_mips, "env");
        let sky_view = create_env_texture(device, queue, e.sky_width, e.sky_height, std::slice::from_ref(&e.sky), "sky");
        Environment {
            env_view,
            sky_view,
            env_mips: e.env_mips.len() as u32,
            env_height: e.env_height,
            sh: e.sh,
            sun_dir: e.sun_direction,
            sun_irradiance: e.sun_irradiance,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn make_frame_bind_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        frame_buffer: &wgpu::Buffer,
        shadow_view: &wgpu::TextureView,
        shadow_sampler: &wgpu::Sampler,
        env: &Environment,
        env_sampler: &wgpu::Sampler,
        joints: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("frame"),
            layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: frame_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(shadow_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(shadow_sampler) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&env.env_view) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&env.sky_view) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(env_sampler) },
                wgpu::BindGroupEntry { binding: 6, resource: joints.as_entire_binding() },
            ],
        })
    }

    fn make_shadow_bind_group(device: &wgpu::Device, layout: &wgpu::BindGroupLayout, pass: &wgpu::Buffer, joints: &wgpu::Buffer) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shadow"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: pass,
                        offset: 0,
                        size: std::num::NonZeroU64::new(64),
                    }),
                },
                wgpu::BindGroupEntry { binding: 1, resource: joints.as_entire_binding() },
            ],
        })
    }

    fn make_targets(device: &wgpu::Device, post_layout: &wgpu::BindGroupLayout, sampler: &wgpu::Sampler, width: u32, height: u32, msaa: u32) -> Targets {
        let tex = |label: &str, w: u32, h: u32, format: wgpu::TextureFormat, samples: u32, usage: wgpu::TextureUsages| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d { width: w.max(1), height: h.max(1), depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: samples,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage,
                    view_formats: &[],
                })
                .create_view(&wgpu::TextureViewDescriptor::default())
        };
        let rt = wgpu::TextureUsages::RENDER_ATTACHMENT;
        let rt_tex = rt | wgpu::TextureUsages::TEXTURE_BINDING;
        let msaa_color = (msaa > 1).then(|| tex("msaa hdr", width, height, HDR_FORMAT, msaa, rt));
        let hdr = tex("hdr", width, height, HDR_FORMAT, 1, rt_tex);
        let depth = tex("depth", width, height, DEPTH_FORMAT, msaa, rt_tex);
        let mut bloom = Vec::new();
        let (mut w, mut h) = (width / 2, height / 2);
        for _ in 0..BLOOM_LEVELS {
            w = w.max(1);
            h = h.max(1);
            bloom.push((tex("bloom", w, h, HDR_FORMAT, 1, rt_tex), w, h));
            w /= 2;
            h /= 2;
        }
        let make = |src: &wgpu::TextureView, extra: &wgpu::TextureView, params: PostParams| {
            let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("post params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("post"),
                layout: post_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(src) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(sampler) },
                    wgpu::BindGroupEntry { binding: 2, resource: buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(extra) },
                ],
            });
            (bg, buf)
        };
        let mut bloom_down = Vec::new();
        for i in 0..BLOOM_LEVELS {
            let (src, sw, sh) = if i == 0 { (&hdr, width, height) } else { (&bloom[i - 1].0, bloom[i - 1].1, bloom[i - 1].2) };
            let p = PostParams {
                texel: [1.0 / sw as f32, 1.0 / sh as f32, if i == 0 { 1.0 } else { 0.0 }, 0.0],
                tonemap: [0.0; 4],
                grade: [0.0; 4],
                wb: [1.0, 1.0, 1.0, 0.0],
            };
            bloom_down.push(make(src, &hdr, p));
        }
        let mut bloom_up = Vec::new();
        for i in (1..BLOOM_LEVELS).rev() {
            let (src, sw, sh) = (&bloom[i].0, bloom[i].1, bloom[i].2);
            let p = PostParams { texel: [1.0 / sw as f32, 1.0 / sh as f32, 0.0, 0.0], tonemap: [0.0; 4], grade: [0.0; 4], wb: [1.0, 1.0, 1.0, 0.0] };
            bloom_up.push(make(src, &hdr, p));
        }
        let tonemap = make(&hdr, &bloom[0].0, PostParams { texel: [0.0; 4], tonemap: [1.0, 0.04, 0.3, 0.0], grade: [1.0, 1.0, 0.0, 0.0], wb: [1.0, 1.0, 1.0, 0.0] });
        Targets { msaa_color, hdr, depth, bloom, bloom_down, bloom_up, tonemap }
    }

    // ---- public resource API ------------------------------------------------------------------

    pub fn upload_texture(&mut self, data: &TextureData) -> TextureId {
        self.res.upload_texture(&self.device, &self.queue, data)
    }
    pub fn upload_mesh(&mut self, prim: &PrimitiveData) -> MeshId {
        let id = self.res.upload_mesh(&self.device, prim);
        if let Some(t) = self.tracking.as_mut() {
            t.meshes.push(id);
        }
        id
    }
    /// Start recording meshes/models created through `upload_mesh` / `create_model`
    /// (streaming groups); `end_tracking` returns them for a later `free_group`.
    pub fn begin_tracking(&mut self) {
        self.tracking = Some(TrackedResources::default());
    }
    pub fn end_tracking(&mut self) -> TrackedResources {
        self.tracking.take().unwrap_or_default()
    }
    /// Free everything in a tracked group (models first, then their meshes).
    pub fn free_group(&mut self, g: &TrackedResources) {
        for &m in &g.models {
            self.res.free_model(m);
        }
        for &m in &g.meshes {
            self.res.free_mesh(m);
        }
    }
    pub fn create_material(&mut self, desc: &MaterialDesc) -> MaterialId {
        self.res.create_material(&self.device, desc)
    }
    pub fn upload_model(&mut self, data: &ModelData) -> ModelId {
        self.res.upload_model(&self.device, &self.queue, data)
    }
    /// Import a model (including skins) with an existing shared material set.
    /// Slots correspond to the source glTF material order.
    pub fn upload_with_materials(&mut self, data: &ModelData, materials: &[MaterialId]) -> ModelId {
        self.res.upload_with_materials(&self.device, data, materials)
    }
    /// Build a model from already uploaded meshes/materials.
    pub fn create_model(&mut self, name: &str, parts: Vec<(MeshId, MaterialId, Mat4)>) -> ModelId {
        let mut bounds = dirgon_assets::Aabb::EMPTY;
        let parts = parts
            .into_iter()
            .map(|(mesh, material, local)| {
                let b = self.res.meshes[mesh.0 as usize].bounds;
                bounds = bounds.union(&b.transformed(&local));
                ModelPart { mesh, material, local, bounds: b, skinned: false }
            })
            .collect();
        let id = self.res.add_model(GpuModel { name: name.into(), parts, bounds, skinned: false });
        if let Some(t) = self.tracking.as_mut() {
            t.models.push(id);
        }
        id
    }
    /// Uploads a kit once; returns its pieces and its materials by name (for re-tinting).
    pub fn upload_kit(&mut self, data: &ModelData) -> (Vec<KitPiece>, Vec<(String, MaterialId)>) {
        self.res.upload_kit(&self.device, &self.queue, data)
    }
    pub fn material_desc(&self, id: MaterialId) -> MaterialDesc {
        self.res.descs[id.0 as usize].clone()
    }
    /// Same textures as `id`, base colour factor multiplied by `mul`.
    pub fn create_material_variant(&mut self, id: MaterialId, mul: [f32; 4]) -> MaterialId {
        let mut d = self.material_desc(id);
        for i in 0..4 {
            d.base_color[i] *= mul[i];
        }
        self.create_material(&d)
    }
    /// Rewrite a material's factors (colour, emissive, metal/rough, UV transform, alpha mode).
    /// Textures stay as created. Cheap: one small buffer write; use it to animate UV scroll or glow.
    pub fn update_material(&mut self, id: MaterialId, desc: &MaterialDesc) {
        self.res.update_material(&self.queue, id, desc);
    }
    /// Register a TTF/OTF font for the UI; returns its id for `UiFrame::text`.
    pub fn ui_font_count(&self) -> usize {
        self.ui.font_count()
    }

    pub fn ui_add_font(&mut self, bytes: &[u8]) -> Result<u8> {
        self.ui.add_font(bytes).map_err(|e| anyhow::anyhow!("font: {e}"))
    }
    /// Width in pixels of `text` at `size`.
    pub fn ui_measure(&mut self, font: u8, size: f32, text: &str) -> f32 {
        self.ui.measure(font, size, text)
    }
    pub fn mesh_bounds(&self, mesh: MeshId) -> dirgon_assets::Aabb {
        self.res.meshes[mesh.0 as usize].bounds
    }
    pub fn model(&self, id: ModelId) -> &GpuModel {
        &self.res.models[id.0 as usize]
    }

    pub fn set_environment(&mut self, env: &EnvironmentData) {
        self.environment = Self::make_environment(&self.device, &self.queue, env);
        self.rebuild_frame_groups();
    }

    fn rebuild_frame_groups(&mut self) {
        let make = |buf: &wgpu::Buffer| {
            Self::make_frame_bind_group(
                &self.device,
                &self.frame_layout,
                buf,
                &self.shadow_array_view,
                &self.shadow_sampler,
                &self.environment,
                &self.env_sampler,
                &self.joint_buffer,
            )
        };
        self.frame_bind_group = make(&self.frame_buffer);
        self.overlay_frame_bind_group = make(&self.overlay_frame_buffer);
    }

    /// Direction towards the sun and its irradiance as extracted from the environment.
    pub fn sun(&self) -> (Vec3, Vec3) {
        (self.environment.sun_dir, self.environment.sun_irradiance)
    }

    /// Average irradiance/PI of the environment in a given direction (useful for exposure/fog).
    pub fn sky_irradiance(&self, n: Vec3) -> Vec3 {
        let sh = &self.environment.sh;
        let (x, y, z) = (n.x, n.y, n.z);
        let b = [
            0.282095,
            0.488603 * y,
            0.488603 * z,
            0.488603 * x,
            1.092548 * x * y,
            1.092548 * y * z,
            0.315392 * (3.0 * z * z - 1.0),
            1.092548 * x * z,
            0.546274 * (x * x - y * y),
        ];
        let mut r = Vec3::ZERO;
        for i in 0..9 {
            r += Vec3::from(sh[i]) * b[i];
        }
        r.max(Vec3::ZERO)
    }

    /// Swap present mode without rebuilding the render targets.
    pub fn set_vsync(&mut self, enabled:bool) {
        if self.settings.vsync==enabled {return;}
        self.settings.vsync=enabled;
        self.config.present_mode=if enabled {wgpu::PresentMode::AutoVsync}else{wgpu::PresentMode::AutoNoVsync};
        self.surface.configure(&self.device,&self.config);
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.device, &self.config);
        self.targets = Self::make_targets(&self.device, &self.post_layout, &self.post_sampler, width, height, self.settings.msaa);
        self.contact_maps=self.contacts.surfaces(&self.device,&self.targets.depth,width,height);
    }

    pub fn size(&self) -> (u32, u32) {
        (self.config.width, self.config.height)
    }

    pub fn request_screenshot(&mut self, path: impl Into<std::path::PathBuf>) {
        self.pending_screenshot = Some(path.into());
    }

    fn ensure_capacity(&mut self, instances: usize, joints: usize, lines: usize) {
        if instances > self.instance_capacity {
            self.instance_capacity = instances.next_power_of_two();
            self.instance_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("instances"),
                size: (self.instance_capacity * std::mem::size_of::<InstanceRaw>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        if lines > self.line_capacity {
            self.line_capacity = lines.next_power_of_two();
            self.line_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("debug lines"),
                size: (self.line_capacity * std::mem::size_of::<LineVertex>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        if joints > self.joint_capacity {
            self.joint_capacity = joints.next_power_of_two();
            self.joint_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("joint palette"),
                size: (self.joint_capacity * 64) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.rebuild_frame_groups();
            self.shadow_bind_group = Self::make_shadow_bind_group(&self.device, &self.shadow_layout, &self.shadow_pass_buffer, &self.joint_buffer);
        }
    }

    // ---- frame ------------------------------------------------------------------------------

    pub fn render(&mut self, input: &FrameInput) -> Result<()> {
        let t0 = std::time::Instant::now();
        let surface_tex = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(t) => t,
            wgpu::CurrentSurfaceTexture::Suboptimal(t) => t,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self.surface.configure(&self.device, &self.config);
                return Ok(());
            }
            _ => return Ok(()),
        };
        let surface_view = surface_tex.texture.create_view(&wgpu::TextureViewDescriptor::default());

        let (w, h) = (self.config.width, self.config.height);
        let aspect = w as f32 / h.max(1) as f32;
        let cam = input.camera;
        let proj = cam.projection(aspect);
        let view_proj = proj * cam.view;
        let inv_view = cam.view.inverse();
        let frustum = Frustum::from_matrix(&view_proj);
        let lt = input.lighting;
        let sun_dir = self.environment.sun_dir;
        let cascades = culling::fit_cascades(&inv_view, cam.fov_y, aspect, cam.near, self.settings.cascade_splits, sun_dir, self.settings.shadow_resolution);

        // ---- build batches ----
        let mut stats = RenderStats::default();
        self.batches.clear();
        self.outline_batches.clear();
        for b in &mut self.shadow_batches {
            b.clear();
        }
        let cam_pos = cam.position;
        let px_per_unit = h as f32 / (2.0 * (cam.fov_y * 0.5).tan());
        let pick_lod = |lods: &[(u32, u32, f32)], max_err: f32| -> u8 {
            let mut best = 0;
            for (i, l) in lods.iter().enumerate().skip(1) {
                if l.2 <= max_err {
                    best = i as u8;
                } else {
                    break;
                }
            }
            best
        };
        for draw in input.draws {
            let model = &self.res.models[draw.model.0 as usize];
            let model_bounds = model.bounds.transformed(&draw.transform);
            let in_view = frustum.intersects_aabb(&model_bounds);
            let in_cascade: [bool; CASCADES] = std::array::from_fn(|c| cascades[c].frustum.intersects_aabb(&model_bounds));
            if !in_view && !in_cascade.iter().any(|&b| b) {
                stats.culled += model.parts.len() as u32;
                continue;
            }
            let many = model.parts.len() > 1;
            for part in &model.parts {
                let world = draw.transform * part.local;
                let wb = part.bounds.transformed(&world);
                let mat = &self.res.materials[part.material.0 as usize];
                let alpha = match mat.alpha {
                    AlphaMode::Opaque => 0u8,
                    AlphaMode::Mask(_) => 1,
                    AlphaMode::Blend => 2,
                };
                let instance = InstanceRaw { model: m4(&world), extra: [draw.joint_offset, 0, 0, 0] };
                let mesh_lods = &self.res.meshes[part.mesh.0 as usize].lods;
                let scale = world.x_axis.truncate().length().max(world.y_axis.truncate().length()).max(world.z_axis.truncate().length());
                let mesh_bits = (part.mesh.0 as u64 & 0xF_FFFF) << 4;
                let mat_bits = (part.material.0 as u64 & 0xFF_FFFF) << 24;
                let radius = wb.half_extents().length();
                let depth = (wb.center() - cam_pos).length();
                let detail_ok = radius >= depth * self.settings.detail_cull;
                if in_view && detail_ok && (!many || frustum.intersects_aabb(&wb)) {
                    let key = PipeKey { skinned: part.skinned, alpha, double_sided: mat.double_sided };
                    let pipe = key.index();
                    let near_dist = (depth - radius).max(cam.near);
                    let lod = if mesh_lods.len() > 1 {
                        pick_lod(mesh_lods, self.settings.lod_pixel_error * near_dist / (px_per_unit * scale))
                    } else {
                        0
                    };
                    self.batches.push(Batch {
                        key: ((pipe as u64) << 48) | mat_bits | mesh_bits | lod as u64,
                        pipe,
                        material: part.material,
                        mesh: part.mesh,
                        lod,
                        instance,
                        depth,
                    });
                    if mat.outline && alpha == 0 {
                        let pipe = part.skinned as usize;
                        self.outline_batches.push(Batch {
                            key: ((pipe as u64) << 48) | mat_bits | mesh_bits | lod as u64,
                            pipe,
                            material: part.material,
                            mesh: part.mesh,
                            lod,
                            instance,
                            depth,
                        });
                    }
                } else {
                    stats.culled += 1;
                }
                if alpha != 2 {
                    for (c, cascade) in cascades.iter().enumerate() {
                        if c >= 2 && radius < self.settings.far_shadow_min_radius {
                            continue;
                        }
                        if in_cascade[c] && (!many || cascade.frustum.intersects_aabb(&wb)) {
                            let pipe = (part.skinned as usize) * 2 + (alpha == 1) as usize;
                            let mat_key = if alpha == 1 { mat_bits } else { 0 };
                            let lod = if mesh_lods.len() > 1 {
                                pick_lod(mesh_lods, self.settings.lod_shadow_texels * cascade.texel_world / scale)
                            } else {
                                0
                            };
                            self.shadow_batches[c].push(Batch {
                                key: ((pipe as u64) << 48) | mat_key | mesh_bits | lod as u64,
                                pipe,
                                material: part.material,
                                mesh: part.mesh,
                                lod,
                                instance,
                                depth: 0.0,
                            });
                        }
                    }
                }
            }
        }
        // ---- first-person overlay batches (no shadow casting, no LOD) ----
        self.overlay_batches.clear();
        for draw in input.overlay {
            let model = &self.res.models[draw.model.0 as usize];
            for part in &model.parts {
                let world = draw.transform * part.local;
                let wb = part.bounds.transformed(&world);
                let mat = &self.res.materials[part.material.0 as usize];
                let alpha = match mat.alpha {
                    AlphaMode::Opaque => 0u8,
                    AlphaMode::Mask(_) => 1,
                    AlphaMode::Blend => 2,
                };
                let pipe = PipeKey { skinned: part.skinned, alpha, double_sided: mat.double_sided }.index();
                let mesh_bits = (part.mesh.0 as u64 & 0xF_FFFF) << 4;
                let mat_bits = (part.material.0 as u64 & 0xFF_FFFF) << 24;
                self.overlay_batches.push(Batch {
                    key: ((pipe as u64) << 48) | mat_bits | mesh_bits,
                    pipe,
                    material: part.material,
                    mesh: part.mesh,
                    lod: 0,
                    instance: InstanceRaw { model: m4(&world), extra: [draw.joint_offset, 0, 0, 0] },
                    depth: (wb.center() - cam.position).length(),
                });
            }
        }
        // Opaque/mask: by state; blend: back to front.
        let order = |a: &Batch, b: &Batch| {
            let ab = a.pipe % 6 / 2 == 2;
            let bb = b.pipe % 6 / 2 == 2;
            match (ab, bb) {
                (true, true) => b.depth.partial_cmp(&a.depth).unwrap_or(std::cmp::Ordering::Equal),
                (false, false) => a.key.cmp(&b.key),
                (false, true) => std::cmp::Ordering::Less,
                (true, false) => std::cmp::Ordering::Greater,
            }
        };
        self.overlay_batches.sort_unstable_by(order);
        self.batches.sort_unstable_by(|a, b| {
            let ab = a.pipe % 6 / 2 == 2;
            let bb = b.pipe % 6 / 2 == 2;
            match (ab, bb) {
                (true, true) => b.depth.partial_cmp(&a.depth).unwrap_or(std::cmp::Ordering::Equal),
                (false, false) => a.key.cmp(&b.key),
                (false, true) => std::cmp::Ordering::Less,
                (true, false) => std::cmp::Ordering::Greater,
            }
        });
        for b in &mut self.shadow_batches {
            b.sort_unstable_by_key(|x| x.key);
        }
        self.outline_batches.sort_unstable_by_key(|x| x.key);

        // ---- instance data (main first, then cascades) ----
        self.instance_data.clear();
        self.instance_data.extend(self.batches.iter().map(|b| b.instance));
        let overlay_base = self.instance_data.len() as u32;
        self.instance_data.extend(self.overlay_batches.iter().map(|b| b.instance));
        let outline_base = self.instance_data.len() as u32;
        self.instance_data.extend(self.outline_batches.iter().map(|b| b.instance));
        let mut shadow_base = [0u32; CASCADES];
        for c in 0..CASCADES {
            shadow_base[c] = self.instance_data.len() as u32;
            let sb = &self.shadow_batches[c];
            self.instance_data.extend(sb.iter().map(|b| b.instance));
        }
        self.ensure_capacity(self.instance_data.len(), input.joint_palette.len().max(1), input.lines.len());
        // Particles: alpha-blended ones back-to-front first, additive ones after.
        self.particle_scratch.clear();
        self.particle_scratch.extend(input.particles.iter().filter(|p| p.kind == 1.0 || p.kind == 3.0).copied());
        let cam_p = cam.position;
        self.particle_scratch.sort_by(|a, b| {
            let da = (Vec3::from(a.pos) - cam_p).length_squared();
            let db = (Vec3::from(b.pos) - cam_p).length_squared();
            db.partial_cmp(&da).unwrap_or(std::cmp::Ordering::Equal)
        });
        let n_alpha = self.particle_scratch.len() as u32;
        self.particle_scratch.extend(input.particles.iter().filter(|p| p.kind != 1.0 && p.kind != 3.0).copied());
        let n_world_particles = self.particle_scratch.len() as u32;
        self.particle_scratch.extend(input.overlay_particles.iter().filter(|p| p.kind == 1.0 || p.kind == 3.0).copied());
        let n_overlay_alpha = self.particle_scratch.len() as u32 - n_world_particles;
        self.particle_scratch.extend(input.overlay_particles.iter().filter(|p| p.kind != 1.0 && p.kind != 3.0).copied());
        let n_overlay_particles = self.particle_scratch.len() as u32 - n_world_particles;
        if self.particle_scratch.len() > self.particle_capacity {
            self.particle_capacity = self.particle_scratch.len().next_power_of_two();
            self.particle_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("particles"),
                size: (self.particle_capacity * std::mem::size_of::<Particle>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        if !self.particle_scratch.is_empty() {
            self.queue.write_buffer(&self.particle_buffer, 0, bytemuck::cast_slice(&self.particle_scratch));
        }
        let n_particles = n_world_particles;
        if !self.instance_data.is_empty() {
            self.queue.write_buffer(&self.instance_buffer, 0, bytemuck::cast_slice(&self.instance_data));
        }
        if !input.joint_palette.is_empty() {
            let jp: Vec<M4> = input.joint_palette.iter().map(m4).collect();
            self.queue.write_buffer(&self.joint_buffer, 0, bytemuck::cast_slice(&jp));
        }
        if !input.lines.is_empty() {
            self.queue.write_buffer(&self.line_buffer, 0, bytemuck::cast_slice(input.lines));
        }

        // ---- uniforms ----
        let env = &self.environment;
        let sun_e = env.sun_irradiance * lt.sun_intensity;
        let horizon = self.sky_irradiance(Vec3::new(0.7, 0.15, 0.7).normalize()) * lt.ibl_intensity * Vec3::from(lt.fog_tint);
        let mut cascade_vp = [[[0.0; 4]; 4]; 4];
        let mut cascade_texel = [0.0; 4];
        for (i, c) in cascades.iter().enumerate() {
            cascade_vp[i] = m4(&c.view_proj);
            cascade_texel[i] = c.texel_world;
        }
        let mut sh = [[0.0; 4]; 9];
        for i in 0..9 {
            sh[i] = [env.sh[i][0], env.sh[i][1], env.sh[i][2], 0.0];
        }
        let fu = FrameUniform {
            view: m4(&cam.view),
            proj: m4(&proj),
            view_proj: m4(&view_proj),
            inv_view_proj: m4(&view_proj.inverse()),
            cascade_vp,
            camera_pos: [cam_pos.x, cam_pos.y, cam_pos.z, input.time],
            sun_dir: [sun_dir.x, sun_dir.y, sun_dir.z, lt.shadow_strength],
            sun_color: [sun_e.x, sun_e.y, sun_e.z, lt.ibl_intensity],
            cascade_splits: self.settings.cascade_splits,
            cascade_texel,
            fog_color: [horizon.x, horizon.y, horizon.z, lt.fog_density],
            fog_params: [lt.fog_height_falloff, lt.fog_base_height, lt.fog_max_opacity, lt.fog_sun_scatter],
            env_params: [env.env_mips as f32, std::f32::consts::PI / env.env_height as f32, lt.sky_intensity, lt.exposure],
            screen: [w as f32, h as f32, 1.0 / w as f32, 1.0 / h as f32],
            sh,
            light_info: [0.0; 4],
            lights: [[0.0; 4]; 2 * MAX_POINT_LIGHTS],
        };
        let mut fu = fu;
        {
            // Nearest lights win when more than the shader budget are requested.
            let mut ls: Vec<&PointLight> = input.lights.iter().filter(|l| l.range > 0.0).collect();
            if ls.len() > MAX_POINT_LIGHTS {
                ls.sort_by(|a, b| {
                    let da = (a.position - cam_pos).length() - a.range;
                    let db = (b.position - cam_pos).length() - b.range;
                    da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
                });
                ls.truncate(MAX_POINT_LIGHTS);
            }
            for (i, l) in ls.iter().enumerate() {
                fu.lights[i * 2] = [l.position.x, l.position.y, l.position.z, l.range];
                fu.lights[i * 2 + 1] = [l.color.x, l.color.y, l.color.z, 0.0];
            }
            fu.light_info[0] = ls.len() as f32;
        }
        self.queue.write_buffer(&self.frame_buffer, 0, bytemuck::bytes_of(&fu));
        let has_overlay = !self.overlay_batches.is_empty() || n_overlay_particles > 0;
        if has_overlay {
            let ov_cam = Camera { fov_y: input.overlay_fov.clamp(0.1, 3.0), near: 0.01, ..cam };
            let ov_proj = ov_cam.projection(aspect);
            let ov_vp = ov_proj * cam.view;
            let mut ofu = fu;
            let fill = self.settings.overlay_fill;
            if fill.max_element() > 0.0 {
                let i = (ofu.light_info[0] as usize).min(MAX_POINT_LIGHTS-1);
                let pos = inv_view.transform_point3(Vec3::new(-0.49, 0.48, -0.46));
                ofu.lights[i * 2] = [pos.x, pos.y, pos.z, 2.8];
                ofu.lights[i * 2 + 1] = [fill.x, fill.y, fill.z, 0.0];
                ofu.light_info[0] = (i + 1) as f32;
            }
            ofu.proj = m4(&ov_proj);
            ofu.view_proj = m4(&ov_vp);
            ofu.inv_view_proj = m4(&ov_vp.inverse());
            self.queue.write_buffer(&self.overlay_frame_buffer, 0, bytemuck::bytes_of(&ofu));
        }
        let mut sp = [ShadowPassUniform { light_vp: [[0.0; 4]; 4], _pad: [0.0; 48] }; CASCADES];
        for (i, c) in cascades.iter().enumerate() {
            sp[i].light_vp = m4(&c.view_proj);
        }
        self.queue.write_buffer(&self.shadow_pass_buffer, 0, bytemuck::cast_slice(&sp));
        let tp = PostParams {
            texel: [0.0; 4],
            tonemap: [lt.exposure, lt.bloom_strength, lt.vignette, input.time.fract()],
            grade: [lt.saturation, lt.contrast, lt.vibrance, 0.0],
            wb: {
                let g = white_balance_gains(lt.color_temperature);
                let id = match lt.tonemapper {
                    Tonemapper::Aces => 0.0,
                    Tonemapper::PbrNeutral => 1.0,
                    Tonemapper::AgxPunchy => 2.0,
                };
                [g.x, g.y, g.z, id]
            },
        };
        self.queue.write_buffer(&self.targets.tonemap.1, 0, bytemuck::bytes_of(&tp));

        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("frame") });

        // ---- shadow cascades ----
        for c in 0..CASCADES {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadow cascade"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_layer_views[c],
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, &self.shadow_bind_group, &[(c * std::mem::size_of::<ShadowPassUniform>()) as u32]);
            pass.set_vertex_buffer(1, self.instance_buffer.slice(..));
            let list = &self.shadow_batches[c];
            let mut i = 0;
            let mut cur_pipe = usize::MAX;
            while i < list.len() {
                let b = &list[i];
                let mut j = i + 1;
                while j < list.len() && list[j].key == b.key {
                    j += 1;
                }
                if b.pipe != cur_pipe {
                    pass.set_pipeline(&self.shadow_pipelines[b.pipe]);
                    cur_pipe = b.pipe;
                }
                if b.pipe % 2 == 1 {
                    pass.set_bind_group(1, &self.res.materials[b.material.0 as usize].bind_group, &[]);
                }
                let mesh = &self.res.meshes[b.mesh.0 as usize];
                pass.set_vertex_buffer(0, mesh.vertices.slice(..));
                if let Some(s) = &mesh.skin {
                    pass.set_vertex_buffer(2, s.slice(..));
                }
                pass.set_index_buffer(mesh.indices.slice(..), wgpu::IndexFormat::Uint32);
                let base = shadow_base[c] + i as u32;
                let (first, count, _) = mesh.lods[b.lod as usize];
                pass.draw_indexed(first..first + count, 0, base..base + (j - i) as u32);
                stats.shadow_draw_calls += 1;
                i = j;
            }
        }

        let contacts=self.settings.contact_shading>0.0;
        // ---- main HDR pass ----
        {
            let t = &self.targets;
            let (view, resolve) = match &t.msaa_color {
                Some(m) => (m, if has_overlay || contacts { None } else { Some(&t.hdr) }),
                None => (&t.hdr, None),
            };
            // With an overlay the multisampled image is kept and resolved by the overlay pass.
            let color_store = if has_overlay || contacts || t.msaa_color.is_none() { wgpu::StoreOp::Store } else { wgpu::StoreOp::Discard };
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("main"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: resolve,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: color_store },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &t.depth,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: if contacts {wgpu::StoreOp::Store} else {wgpu::StoreOp::Discard} }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, &self.frame_bind_group, &[]);
            pass.set_vertex_buffer(1, self.instance_buffer.slice(..));
            let list = &self.batches;
            let mut i = 0;
            let mut cur_pipe = usize::MAX;
            let mut cur_mat = u32::MAX;
            let mut sky_drawn = false;
            while i < list.len() {
                let b = &list[i];
                let is_blend = b.pipe % 6 / 2 == 2;
                if is_blend && !sky_drawn {
                    draw_outlines(&mut pass, &self.outline_batches, outline_base, &self.outline_pipelines, &self.res, &mut stats);
                    cur_mat = u32::MAX;
                    pass.set_pipeline(&self.sky_pipeline);
                    pass.draw(0..3, 0..1);
                    sky_drawn = true;
                    cur_pipe = usize::MAX;
                }
                let mut j = i + 1;
                if !is_blend {
                    while j < list.len() && list[j].key == b.key {
                        j += 1;
                    }
                }
                if b.pipe != cur_pipe {
                    pass.set_pipeline(&self.main_pipelines[b.pipe]);
                    cur_pipe = b.pipe;
                }
                if b.material.0 != cur_mat {
                    pass.set_bind_group(1, &self.res.materials[b.material.0 as usize].bind_group, &[]);
                    cur_mat = b.material.0;
                }
                let mesh = &self.res.meshes[b.mesh.0 as usize];
                pass.set_vertex_buffer(0, mesh.vertices.slice(..));
                if let Some(s) = &mesh.skin {
                    pass.set_vertex_buffer(2, s.slice(..));
                }
                pass.set_index_buffer(mesh.indices.slice(..), wgpu::IndexFormat::Uint32);
                let (first, count, _) = mesh.lods[b.lod as usize];
                pass.draw_indexed(first..first + count, 0, i as u32..j as u32);
                stats.draw_calls += 1;
                stats.instances += (j - i) as u32;
                stats.triangles += (count as u64 / 3) * (j - i) as u64;
                i = j;
            }
            if !sky_drawn {
                draw_outlines(&mut pass, &self.outline_batches, outline_base, &self.outline_pipelines, &self.res, &mut stats);
                pass.set_pipeline(&self.sky_pipeline);
                pass.draw(0..3, 0..1);
            }
            if !input.lines.is_empty() {
                pass.set_pipeline(&self.line_pipeline);
                pass.set_vertex_buffer(0, self.line_buffer.slice(..));
                pass.draw(0..input.lines.len() as u32, 0..1);
            }
            if n_particles > 0 {
                pass.set_vertex_buffer(0, self.particle_buffer.slice(..));
                if n_alpha > 0 {
                    pass.set_pipeline(&self.particle_alpha_pipeline);
                    pass.draw(0..6, 0..n_alpha);
                }
                if n_particles > n_alpha {
                    pass.set_pipeline(&self.particle_add_pipeline);
                    pass.draw(0..6, n_alpha..n_particles);
                }
            }
        }

        if contacts {
            let t=&self.targets;
            let target=t.msaa_color.as_ref().unwrap_or(&t.hdr);
            let resolve=(t.msaa_color.is_some() && !has_overlay).then_some(&t.hdr);
            self.contacts.render(&mut encoder,&self.queue,&self.contact_maps,&cam,aspect,
                self.settings.contact_shading,target,resolve);
            stats.draw_calls+=2;
        }
        // ---- first-person overlay: cleared depth, own projection ----
        if has_overlay {
            let t = &self.targets;
            let (view, resolve) = match &t.msaa_color {
                Some(m) => (m, Some(&t.hdr)),
                None => (&t.hdr, None),
            };
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("overlay"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: resolve,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: if t.msaa_color.is_some() { wgpu::StoreOp::Discard } else { wgpu::StoreOp::Store },
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &t.depth,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Discard }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, &self.overlay_frame_bind_group, &[]);
            pass.set_vertex_buffer(1, self.instance_buffer.slice(..));
            let list = &self.overlay_batches;
            let mut i = 0;
            let mut cur_pipe = usize::MAX;
            while i < list.len() {
                let b = &list[i];
                let is_blend = b.pipe % 6 / 2 == 2;
                let mut j = i + 1;
                if !is_blend {
                    while j < list.len() && list[j].key == b.key {
                        j += 1;
                    }
                }
                if b.pipe != cur_pipe {
                    pass.set_pipeline(&self.main_pipelines[b.pipe]);
                    cur_pipe = b.pipe;
                }
                pass.set_bind_group(1, &self.res.materials[b.material.0 as usize].bind_group, &[]);
                let mesh = &self.res.meshes[b.mesh.0 as usize];
                pass.set_vertex_buffer(0, mesh.vertices.slice(..));
                if let Some(s) = &mesh.skin {
                    pass.set_vertex_buffer(2, s.slice(..));
                }
                pass.set_index_buffer(mesh.indices.slice(..), wgpu::IndexFormat::Uint32);
                let (first, count, _) = mesh.lods[0];
                let base = overlay_base + i as u32;
                pass.draw_indexed(first..first + count, 0, base..base + (j - i) as u32);
                stats.draw_calls += 1;
                stats.instances += (j - i) as u32;
                stats.triangles += (count as u64 / 3) * (j - i) as u64;
                i = j;
            }
            if n_overlay_particles > 0 {
                pass.set_vertex_buffer(0, self.particle_buffer.slice(..));
                let start = n_world_particles;
                if n_overlay_alpha > 0 {
                    pass.set_pipeline(&self.particle_alpha_pipeline);
                    pass.draw(0..6, start..start + n_overlay_alpha);
                }
                if n_overlay_particles > n_overlay_alpha {
                    pass.set_pipeline(&self.particle_add_pipeline);
                    pass.draw(0..6, start + n_overlay_alpha..start + n_overlay_particles);
                }
            }
        }

        // ---- bloom ----
        {
            let t = &self.targets;
            for i in 0..BLOOM_LEVELS {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("bloom down"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &t.bloom[i].0,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&self.bloom_down_pipeline);
                pass.set_bind_group(0, &t.bloom_down[i].0, &[]);
                pass.draw(0..3, 0..1);
            }
            for (k, i) in (1..BLOOM_LEVELS).rev().enumerate() {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("bloom up"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &t.bloom[i - 1].0,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&self.bloom_up_pipeline);
                pass.set_bind_group(0, &t.bloom_up[k].0, &[]);
                pass.draw(0..3, 0..1);
            }
        }

        // ---- tonemap to swapchain (and optional capture) ----
        let capture = self.pending_screenshot.take().map(|path| {
            let tex = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("capture"),
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: CAPTURE_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            (path, tex)
        });
        {
            let mut targets: Vec<(&wgpu::TextureView, &wgpu::RenderPipeline)> = vec![(&surface_view, &self.tonemap_pipeline)];
            let cap_view = capture.as_ref().map(|(_, t)| t.create_view(&wgpu::TextureViewDescriptor::default()));
            if let Some(v) = &cap_view {
                targets.push((v, &self.tonemap_capture_pipeline));
            }
            for (view, pipe) in targets.iter().copied() {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("tonemap"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, &self.targets.tonemap.0, &[]);
                pass.draw(0..3, 0..1);
            }
            let views: Vec<(&wgpu::TextureView, bool)> = targets.iter().enumerate().map(|(i, (v, _))| (*v, i > 0)).collect();
            let res = &self.res;
            let lookup = |t: TextureId| res.textures.get(t.0 as usize).map(|g| g.view.clone());
            self.ui.render(&self.device, &self.queue, &mut encoder, input.ui, &views, (w, h), &lookup);
        }
        let readback = capture.as_ref().map(|(_, tex)| {
            let bpr = (w * 4).div_ceil(256) * 256;
            let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("capture readback"),
                size: (bpr * h) as u64,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo { texture: tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                wgpu::TexelCopyBufferInfo {
                    buffer: &buf,
                    layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(bpr), rows_per_image: Some(h) },
                },
                wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            );
            (buf, bpr)
        });

        self.queue.submit(Some(encoder.finish()));
        self.queue.present(surface_tex);

        if let (Some((path, _)), Some((buf, bpr))) = (capture, readback) {
            let slice = buf.slice(..);
            slice.map_async(wgpu::MapMode::Read, |_| {});
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
            let data = slice.get_mapped_range().expect("mapping capture buffer");
            let mut rgba = Vec::with_capacity((w * h * 4) as usize);
            for row in 0..h {
                let s = (row * bpr) as usize;
                rgba.extend_from_slice(&data[s..s + (w * 4) as usize]);
            }
            drop(data);
            buf.unmap();
            match image::RgbaImage::from_raw(w, h, rgba).map(|img| {
                if matches!(path.extension().and_then(|e|e.to_str()),Some("jpg"|"jpeg")){
                    let mut out=std::io::BufWriter::new(std::fs::File::create(&path)?);
                    let image=image::DynamicImage::ImageRgba8(img).into_rgb8();
                    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out,93).encode_image(&image)
                }else{img.save(&path)}
            }) {
                Some(Ok(())) => log::info!("screenshot saved to {}", path.display()),
                Some(Err(e)) => log::error!("screenshot failed: {e}"),
                None => log::error!("screenshot buffer size mismatch"),
            }
        }

        stats.cpu_ms = t0.elapsed().as_secs_f32() * 1000.0;
        stats.texture_mb = self.res.texture_bytes as f32 / 1e6;
        stats.geometry_mb = self.res.geometry_bytes as f32 / 1e6;
        self.stats = stats;
        Ok(())
    }
}
