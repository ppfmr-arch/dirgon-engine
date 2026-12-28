//! Render-resolution controls. Presentation, cursor coordinates, captures and all
//! HUD text stay in physical display pixels. The final HDR pass also upscales.
use super::*;

pub(super) fn extent(w: u32, h: u32, percent: u8) -> (u32, u32) {
    let scaled = |n: u32| ((n * u32::from(percent.clamp(40, 100)) + 50) / 100).max(1);
    (scaled(w), scaled(h))
}

impl Renderer {
    pub fn world_size(&self) -> (u32, u32) {
        let hdr = self.targets.hdr.texture();
        (hdr.width(), hdr.height())
    }

    /// Changes only the sampled image. Recreate all dependent bindings together,
    /// including the opaque image behind the waves and the cached scope.
    pub fn world_resolution(&mut self, percent: u8, shadows: u32, sharpen: f32) {
        self.settings.world_scale = percent.clamp(40, 100);
        self.settings.sharpen = sharpen.clamp(0., 1.);
        let shadows = shadows.clamp(256, 4096);
        let changed = shadows != self.settings.shadow_resolution;
        if changed {
            self.settings.shadow_resolution = shadows;
            (
                self._shadow_texture,
                self.shadow_layer_views,
                self.shadow_array_view,
            ) = Self::shadow_maps(&self.device, shadows);
            self.last_shadows.fill(None);
            self.shadow_phase = 0;
        }
        self.sync_world_targets(changed);
    }

    pub(super) fn sync_world_targets(&mut self, shadow_change: bool) {
        let (w, h) = extent(
            self.config.width,
            self.config.height,
            self.settings.world_scale,
        );
        if self.world_size() != (w, h) {
            self.ui.forget_scene();
            self.targets = Self::make_targets(
                &self.device,
                &self.post_layout,
                &self.post_sampler,
                w,
                h,
                self.settings.msaa,
            );
        } else if !shadow_change {
            return;
        }
        self.rebuild_frame_groups();
        self.contact_maps = self.contacts.surfaces(
            &self.device,
            &self.targets.depth,
            &self.frame_buffer,
            &self.shadow_array_view,
            &self.shadow_sampler,
        );
    }

    pub(super) fn shadow_maps(
        device: &wgpu::Device,
        edge: u32,
    ) -> (wgpu::Texture, Vec<wgpu::TextureView>, wgpu::TextureView) {
        let shadow_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shadow cascades"),
            size: wgpu::Extent3d {
                width: edge,
                height: edge,
                depth_or_array_layers: CASCADES as u32,
            },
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

        (shadow_texture, shadow_layer_views, shadow_array_view)
    }
}

#[test]
fn world_scale_survives_retina_fullscreen_and_tiny_windows() {
    assert_eq!(extent(2408, 1506, 65), (1565, 979));
    assert_eq!(extent(511, 317, 100), (511, 317));
    assert_eq!(extent(0, 1, 50), (1, 1));
    for p in 40..=100 {
        let (x, y) = extent(1671, 987, p);
        assert!((x as f32 / y as f32 - 1671. / 987.).abs() < 0.005);
    }
}
