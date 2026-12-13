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
    pub weights: [f32; 4],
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
    pub _pad: [f32; 48],
}

/// One particle instance. `kind`: 0 glow (additive), 1 smoke (alpha), 2 streak (additive,
/// along `dir`, length `stretch`), 3 decal (alpha, lying on a surface with normal `dir`).
/// Colours are linear HDR (values > 1 glow through bloom).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Debug, Default)]
pub struct Particle {
    pub pos: [f32; 3],
    pub size: f32,
    pub color: [f32; 4],
    pub dir: [f32; 3],
    pub kind: f32,
    /// x: stretch, y: rotation, z: seed, w: unused
    pub params: [f32; 4],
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
pub const SKIN_ATTRS: [wgpu::VertexAttribute; 2] = wgpu::vertex_attr_array![8 => Uint16x4, 9 => Float32x4];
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
