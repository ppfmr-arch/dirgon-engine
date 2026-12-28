//! A second frustum for a live optical sight. Only the overlay samples its HDR texture.
use super::*;

const SIDE: u32 = 640;

pub(super) struct Scope {
    texture: TextureId,
    msaa: Option<wgpu::TextureView>,
    depth: wgpu::TextureView,
    pub(super) buffer: wgpu::Buffer,
    pub(super) group: wgpu::BindGroup,
    pub(super) camera: Option<Camera>,
    pub(super) batches: Vec<Batch>,
}

impl Renderer {
    pub fn scope_texture(&mut self) -> TextureId {
        if let Some(s) = &self.scope {
            return s.texture;
        }
        let create = |format, samples, usage| {
            self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("optic"),
                size: wgpu::Extent3d {
                    width: SIDE,
                    height: SIDE,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: samples,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };
        let rt = wgpu::TextureUsages::RENDER_ATTACHMENT;
        let samples = self.settings.msaa;
        let msaa =
            (samples > 1).then(|| create(HDR_FORMAT, samples, rt).create_view(&Default::default()));
        let depth = create(DEPTH_FORMAT, samples, rt).create_view(&Default::default());
        let target = create(HDR_FORMAT, 1, rt | wgpu::TextureUsages::TEXTURE_BINDING);
        let texture = TextureId(self.res.textures.len() as u32);
        let bytes = 8 * SIDE.pow(2) as usize;
        self.res.texture_bytes += bytes;
        self.res.textures.push(resources::GpuTexture {
            view: target.create_view(&Default::default()),
            texture: target,
            bytes,
        });
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("optic frame"),
            size: std::mem::size_of::<FrameUniform>() as _,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let group = Self::make_frame_bind_group(
            &self.device,
            &self.frame_layout,
            &buffer,
            &self.shadow_array_view,
            &self.shadow_sampler,
            &self.environment,
            &self.env_sampler,
            &self.joint_buffer,
            None,
        );
        self.scope = Some(Scope {
            texture,
            msaa,
            depth,
            buffer,
            group,
            camera: None,
            batches: vec![],
        });
        texture
    }

    pub fn scope_view(&mut self, camera: Camera) {
        if let Some(s) = &mut self.scope {
            s.camera = Some(camera);
        }
    }

    pub(super) fn render_scope(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        camera: Camera,
        mut frame: FrameUniform,
        base: u32,
        stats: &mut RenderStats,
    ) {
        let s = self.scope.as_ref().unwrap();
        let proj = camera.projection(1.);
        let vp = proj * camera.view;
        let width = SIDE as f32;
        frame.light_info[3] = 0.;
        frame.proj = m4(&proj);
        frame.view = m4(&camera.view);
        frame.view_proj = m4(&vp);
        frame.inv_view_proj = m4(&vp.inverse());
        frame.camera_pos[..3].copy_from_slice(&camera.position.to_array());
        frame.screen = [width, width, 1. / width, 1. / width];
        self.queue
            .write_buffer(&s.buffer, 0, bytemuck::bytes_of(&frame));
        let hdr = &self.res.textures[s.texture.0 as usize].view;
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("optic"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: s.msaa.as_ref().unwrap_or(hdr),
                resolve_target: s.msaa.as_ref().map(|_| hdr),
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: if s.msaa.is_some() {
                        wgpu::StoreOp::Discard
                    } else {
                        wgpu::StoreOp::Store
                    },
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &s.depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0.),
                    store: wgpu::StoreOp::Discard,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        pass.set_bind_group(0, &s.group, &[]);
        pass.set_vertex_buffer(1, self.instance_buffer.slice(..));
        let n = s.batches.partition_point(|b| !PipeKey::blends(b.pipe));
        self.draw_batches(&mut pass, &s.batches[..n], base, stats);
        pass.set_pipeline(&self.sky_pipeline);
        pass.draw(0..3, 0..1);
        self.draw_batches(&mut pass, &s.batches[n..], base + n as u32, stats);
    }
}
