//! The engine signature. Built on demand and owned only for the duration of
//! the shot. The mesh, camera path and lighting are independent of game data.
mod metal;
use super::{DEPTH_FORMAT, HDR_FORMAT, Renderer, UiFrame, types::PostParams};
use glam::{Mat4, Quat, Vec3, vec3};
use wgpu::util::DeviceExt;

const PARTS: usize = 12;
const LOCK: f32 = 1.92;
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct Shot {
    vp: Mat4,
    view: [f32; 4],
    cues: [f32; 4],
    parts: [Mat4; PARTS],
}

fn ease(from: f32, to: f32, t: f32) -> f32 {
    let x = ((t - from) / (to - from)).clamp(0., 1.);
    x * x * (3. - 2. * x)
}

fn shot(t: f32, aspect: f32) -> Shot {
    let pull = ease(0.26, 2.34, t);
    let settle = ease(1.86, 4.68, t);
    let turn = 1. - ease(0., 2.46, t);
    let hit = (t - LOCK).max(0.);
    let shock = (hit * 52.).sin() * (-hit * 13.).exp();
    let orientation = Quat::from_rotation_y(-1.04 * turn + 0.055 * (1. - settle))
        * Quat::from_rotation_x(0.235 * turn + shock * 0.009)
        * Quat::from_rotation_z(-0.22 * turn + 0.008 * shock);
    let target = vec3(-1.47 + 1.61 * ease(0., 1.82, t), 0.36 + 0.18 * pull, 0.) * (1. - pull);
    let distance = 1.08 + 7.12 * pull + 0.61 * settle - 0.095 * shock;
    let eye = target + orientation * Vec3::Z * distance;
    let view = Mat4::from_rotation_translation(orientation, eye).inverse();
    let fovy = 2. * (0.332 * (1.60 / aspect).max(1.)).atan();
    let vp =
        glam::camera::rh::proj::directx::perspective_infinite_reverse(fovy, aspect, 0.035) * view;
    let parts = std::array::from_fn(|i| {
        let j = i as f32;
        let sub = i >= 6;
        let pos = if sub { j - 6. } else { j };
        let side = pos - 2.5;
        let center = vec3(
            side * if sub { 0.61 } else { 1.035 },
            if sub { -0.735 } else { 0.34 },
            -0.08,
        );
        let (loose, offset) = if sub {
            (
                1. - ease(2.03 + pos * 0.045, 2.79 + pos * 0.045, t),
                vec3(side * 0.48, -0.52, -2.15),
            )
        } else {
            let dir = if i % 2 == 0 { 1. } else { -1. };
            (
                1. - ease(0.65 + pos * 0.085, 1.68 + pos * 0.055, t),
                vec3(side * 0.11, dir * 0.173, -(pos - 1.).abs() * 0.25),
            )
        };
        let rot = Quat::from_rotation_x(-loose * if sub { 1.24 } else { 0.22 * side })
            * Quat::from_rotation_y(side * 0.15 * loose);
        Mat4::from_rotation_translation(rot, center + offset * loose - rot * center)
    });
    Shot {
        vp,
        view: eye.extend(t).to_array(),
        cues: [
            aspect,
            ease(0., 0.45, t) * (1. - ease(4.56, 5.2, t)),
            (-hit * 5.).exp() * ease(1.82, LOCK, t),
            pull,
        ],
        parts,
    }
}

/// A self-contained, seekable 3D version of the opening. Drop it when the shot ends.
pub struct Ident {
    backdrop: wgpu::RenderPipeline,
    metal: wgpu::RenderPipeline,
    sparks: wgpu::RenderPipeline,
    group: wgpu::BindGroup,
    params: wgpu::Buffer,
    mesh: wgpu::Buffer,
    count: u32,
}

impl Ident {
    pub const DURATION: f32 = 5.2;
    pub fn new(r: &Renderer) -> Self {
        let device = &r.device;
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Dirgon / opening"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/ident.wgsl").into()),
        });
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("opening camera"),
            size: size_of::<Shot>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("opening layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("opening uniforms"),
            layout: &layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: params.as_entire_binding(),
            }],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("opening layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let vertex = wgpu::VertexBufferLayout {
            array_stride: size_of::<metal::Vertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![0=>Float32x3,1=>Float32x3,2=>Uint32x2],
        };
        let vertex = Some(vertex);
        let pipe = |vs, fs, solid, blend| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(vs),
                layout: Some(&pl),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some(vs),
                    compilation_options: Default::default(),
                    buffers: if solid {
                        std::slice::from_ref(&vertex)
                    } else {
                        &[]
                    },
                },
                primitive: Default::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(solid),
                    depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: r.settings.msaa,
                    ..Default::default()
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(fs),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: HDR_FORMAT,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let add = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent::OVER,
        };
        let vertices = metal::build();
        let mesh = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("forged plates"),
            contents: bytemuck::cast_slice(&vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        Self {
            group,
            params,
            mesh,
            count: vertices.len() as u32,
            backdrop: pipe("backdrop", "haze", false, None),
            metal: pipe("plates", "steel", true, None),
            sparks: pipe("embers", "spark", false, Some(add)),
        }
    }

    /// Present at the given time in seconds. The scene is deterministic even when seeking.
    pub fn draw(&self, r: &mut Renderer, t: f32) -> anyhow::Result<()> {
        let Some(frame) = r.acquire() else {
            return Ok(());
        };
        let (w, h) = r.size();
        let pose = shot(t.clamp(0., Self::DURATION), w as f32 / h.max(1) as f32);
        r.queue
            .write_buffer(&self.params, 0, bytemuck::bytes_of(&pose));
        let post = PostParams {
            texel: [0.18, f32::from(r.settings.msaa == 1), 0., 0.],
            tonemap: [pose.cues[1], 0.049, 0.58, t.fract()],
            grade: [1.05, 1.01, 0., 0.],
            wb: [1., 1., 1., 0.],
        };
        let surfaces = &r.targets;
        r.queue
            .write_buffer(&surfaces.tonemap.1, 0, bytemuck::bytes_of(&post));
        let mut encoder = r
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("opening"),
            });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("opening plates"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: surfaces.msaa_color.as_ref().unwrap_or(&surfaces.hdr),
                    depth_slice: None,
                    resolve_target: surfaces.msaa_color.as_ref().map(|_| &surfaces.hdr),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: if surfaces.msaa_color.is_some() {
                            wgpu::StoreOp::Discard
                        } else {
                            wgpu::StoreOp::Store
                        },
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &surfaces.depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, &self.group, &[]);
            pass.set_pipeline(&self.backdrop);
            pass.draw(0..3, 0..1);
            pass.set_pipeline(&self.metal);
            pass.set_vertex_buffer(0, self.mesh.slice(..));
            pass.draw(0..self.count, 0..1);
            pass.set_pipeline(&self.sparks);
            pass.draw(0..6, 0..640);
        }
        r.present_hdr(encoder, frame, &UiFrame::default(), true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lockup_fits_phone_desktop_and_portrait() {
        for aspect in [0.55, 1., 1.33, 1.6, 1.78, 2.22, 3.55] {
            for t in [3.3, 4.5, 5.2] {
                let f = shot(t, aspect);
                for (x, y) in [(3.3, 0.87), (-3.3, -0.19), (1.75, -0.87), (-1.75, -0.87)] {
                    let p = f.vp.project_point3(vec3(x, y, 0.));
                    assert!(p.x.abs().max(p.y.abs()) < 0.95);
                }
                for x in f.parts {
                    assert!(x.abs_diff_eq(Mat4::IDENTITY, 0.0001));
                }
            }
        }
    }
}
