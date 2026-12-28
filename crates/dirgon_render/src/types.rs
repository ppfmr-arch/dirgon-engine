//! GPU-facing plain data (must match the WGSL structs byte for byte).

use bytemuck::{Pod, Zeroable};

pub type M4 = [[f32; 4]; 4];

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct FrameUniform {
    pub view: M4,
    pub proj: M4,
    pub view_proj: M4,
    pub inv_view_proj: M4,
    pub cascade_vp: [M4; 4],
    pub camera_pos: [f32; 4],
    pub sun_dir: [f32; 4],
    pub sun_color: [f32; 4],
    pub cascade_splits: [f32; 4],
    pub cascade_texel: [f32; 4],
    pub fog_color: [f32; 4],
    pub fog_params: [f32; 4],
    pub env_params: [f32; 4],
    pub screen: [f32; 4],
    pub sh: [[f32; 4]; 9],
    /// x: active point light count.
    pub light_info: [f32; 4],
    /// Per light: [position, range], [linear colour * intensity, unused].
    pub lights: [[f32; 4]; 2 * MAX_POINT_LIGHTS],
    pub wake: [[f32; 4]; 12],
    pub vessels: [[f32; 4]; 2],
    pub follow: [f32; 4],
    pub weather: [f32; 4],
    pub surge: [f32; 4],
    pub lightning: [f32; 4],
    /// Pairs of world bounds for local reflections. Min.w is the distance fade.
    pub facades: [[f32; 4]; 32],
    /// Four searchlights: origin/range, unit direction/spread, linear colour.
    pub beams: [[f32; 4]; 12],
}

/// Point lights shaded per frame (forward, unshadowed). Extra lights are dropped by distance.
pub const MAX_POINT_LIGHTS: usize = 16;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct MaterialUniform {
    pub base_color: [f32; 4],
    pub emissive: [f32; 4],
    pub params: [f32; 4],
    pub uv_transform: [f32; 4],
    pub flags: [u32; 4],
    /// Toon shade rgb, band threshold.
    pub toon: [f32; 4],
    /// Band softness, rim strength, toon enabled (1/0), room depth.
    pub toon_params: [f32; 4],
    /// Outline colour rgb, width in pixels at 1080p.
    pub outline: [f32; 4],
    pub motion: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct InstanceRaw {
    pub model: M4,
    pub extra: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub uv1: [f32; 2],
    pub tint_ao: [u8; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct SkinVertex {
    pub joints: [u16; 4],
    pub weights: [u16; 4],
}

impl SkinVertex {
    pub fn new(joints: [u16; 4], weights:[f32; 4]) -> Self {
        // Round the cumulative weights so a normalized vertex always sums to 65535.
        let mut total=0.;
        let mut used=0;
        let weights=weights.map(|w|{
            total+=w;
            let end=(total*65535.0+0.5) as u16;
            let value=end.saturating_sub(used);
            used=end;
            value
        });
        Self{joints,weights}
    }
}
#[test]
fn normalized_packed_skin() {
    assert_eq!(std::mem::size_of::<SkinVertex>(),16);
    for w in [[1.,0.,0.,0.],[0.123,0.876,0.001,0.],[0.25;4],[0.1,0.3,0.,0.6]] {
        let v=SkinVertex::new([0,1,2,3],w);
        assert_eq!(v.weights.map(u32::from).iter().sum::<u32>(),65535);
        assert!(v.weights.into_iter().zip(w).all(|(a,b)|(a as f32/65535.-b).abs()<=1./65535.));
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Debug)]
pub struct LineVertex {
    pub position: [f32; 3],
    pub color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct PostParams {
    pub texel: [f32; 4],
    pub tonemap: [f32; 4],
    pub grade: [f32; 4],
    /// xyz white-balance gains, w tonemapper id
    pub wb: [f32; 4],
}

/// One cascade's light matrix, padded to the 256-byte dynamic-offset alignment.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct ShadowPassUniform {
    pub light_vp: M4,
    pub wind: [f32; 4],
    pub weather: [f32; 4],
    pub _pad: [[f32; 4]; 10],
}

/// One particle instance. `kind`: 0 glow (additive), 1 smoke (alpha), 2 streak (additive,
/// along `dir`, length `stretch`), 3 decal (alpha, lying on a surface with normal `dir`).
/// 4 beacon and 5 glint (additive), 6 droplet, 7 crack, 8 turbulent fire/smoke (alpha).
/// 9 streetlamp halo (additive), 10 searchlight (unit dir, size = radius per metre,
/// params.xy = shaft length and surface cutoff, alpha = scattering strength).
/// 11 sustained beam (unit direction, params.x = length, params.w = time).
/// Colours are linear HDR (values > 1 glow through bloom).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Debug, Default)]
pub struct Particle {
    pub pos: [f32; 3],
    pub size: f32,
    pub color: [f32; 4],
    pub dir: [f32; 3],
    pub kind: f32,
    /// x: stretch, y: rotation, z: seed, w: sector width or plume age
    pub params: [f32; 4],
}

impl Particle {
    pub(crate) fn alpha(&self) -> bool {
        matches!(self.kind, 1.0 | 3.0 | 6.0 | 7.0 | 8.0)
    }
}

pub const PARTICLE_ATTRS: [wgpu::VertexAttribute; 6] =
    wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32, 2 => Float32x4, 3 => Float32x3, 4 => Float32, 5 => Float32x4];

pub fn particle_layout() -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Particle>() as u64,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &PARTICLE_ATTRS,
    }
}

pub const VERTEX_ATTRS: [wgpu::VertexAttribute; 5] =
    wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x2, 10 => Float32x2, 11 => Unorm8x4];
pub const INSTANCE_ATTRS: [wgpu::VertexAttribute; 5] =
    wgpu::vertex_attr_array![3 => Float32x4, 4 => Float32x4, 5 => Float32x4, 6 => Float32x4, 7 => Uint32x4];
pub const SKIN_ATTRS: [wgpu::VertexAttribute; 2] = wgpu::vertex_attr_array![8 => Uint16x4, 9 => Unorm16x4];
pub const LINE_ATTRS: [wgpu::VertexAttribute; 2] = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x4];

pub fn vertex_layout() -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Vertex>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &VERTEX_ATTRS,
    }
}
pub fn instance_layout() -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<InstanceRaw>() as u64,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &INSTANCE_ATTRS,
    }
}
pub fn skin_layout() -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<SkinVertex>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &SKIN_ATTRS,
    }
}
pub fn line_layout() -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<LineVertex>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &LINE_ATTRS,
    }
}
