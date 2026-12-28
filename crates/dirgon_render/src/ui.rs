//! Immediate-mode 2D UI: the game records commands into a `UiFrame` every frame; the renderer
//! tessellates them (glyphs from a lazily rasterised font atlas) and draws them over the image.

use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};
use glam::Vec2;
use wgpu::util::DeviceExt;

use crate::resources::TextureId;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Align {
    Left,
    Center,
    Right,
}

/// How UI draws combine with what is already on screen. Set with [`UiFrame::set_blend`]; every
/// frame starts in [`UiBlend::Alpha`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum UiBlend {
    /// Normal "over" compositing.
    #[default]
    Alpha = 0,
    /// Light adds up: sparks, flares, energy effects.
    Additive = 1,
    /// Per-channel maximum: overlapping glows merge without hot spots (neon, halos).
    Lighten = 2,
}

#[derive(Clone, Debug)]
pub enum UiCmd {
    Glass { min:Vec2, size:Vec2, radius:f32, tint:[f32;4], frost:f32 },
    Silhouette { tex:TextureId, min:Vec2, size:Vec2, color:[f32;4] },
    Rect { min: Vec2, size: Vec2, radius: f32, color: [f32; 4], border: f32 },
    Text { pos: Vec2, size: f32, font: u8, text: String, color: [f32; 4], align: Align, shadow: bool, tracking: f32 },
    /// Rect with per-corner colours (TL, TR, BR, BL) — gradients.
    Gradient { min: Vec2, size: Vec2, radius: f32, colors: [[f32; 4]; 4] },
    /// Soft-edged rect (shadows, glows): `feather` px of falloff outside the shape.
    Soft { min: Vec2, size: Vec2, radius: f32, color: [f32; 4], feather: f32 },
    /// Ring segment from angle `a0` to `a1` (radians, 0 = up, clockwise), round caps.
    Arc { center: Vec2, radius: f32, thickness: f32, a0: f32, a1: f32, color: [f32; 4] },
    Image { tex: TextureId, corners: [Vec2; 4], uvs: [Vec2; 4], color: [f32; 4], clip: Option<(Vec2, Vec2, f32)> },
    ImageTriangle { tex: TextureId, points: [Vec2; 3], uvs: [Vec2; 3], colors: [[f32; 4]; 3], repeat: bool },
    Star { center: Vec2, radius: f32, color: [f32; 4], border: f32 },
    Tri { pts: [Vec2; 3], color: [f32; 4] },
    /// Anti-aliased segment with round caps.
    Line { a: Vec2, b: Vec2, thickness: f32, color: [f32; 4] },
    /// Blend mode for the commands that follow.
    Blend(UiBlend),
}

/// Commands recorded by the game for one frame (colours are sRGB, 0..1).
#[derive(Default, Clone, Debug)]
pub struct UiFrame {
    pub cmds: Vec<UiCmd>,
}

impl UiFrame {
    pub fn clear(&mut self) {
        self.cmds.clear();
    }
    /// Locally refracted glass using the resolved HDR scene. No full-size UI copy.
    pub fn glass(&mut self, min:Vec2, size:Vec2, radius:f32, tint:[f32;4], frost:f32) {
        self.cmds.push(UiCmd::Glass {min,size,radius,tint,frost});
    }
    pub fn silhouette(&mut self,tex:TextureId,min:Vec2,size:Vec2,color:[f32;4]){
        self.cmds.push(UiCmd::Silhouette{tex,min,size,color});
    }
    pub fn rect(&mut self, min: Vec2, size: Vec2, radius: f32, color: [f32; 4]) {
        self.cmds.push(UiCmd::Rect { min, size, radius, color, border: 0.0 });
    }
    pub fn rect_outline(&mut self, min: Vec2, size: Vec2, radius: f32, color: [f32; 4], border: f32) {
        self.cmds.push(UiCmd::Rect { min, size, radius, color, border });
    }
    pub fn circle(&mut self, center: Vec2, r: f32, color: [f32; 4]) {
        self.rect(center - Vec2::splat(r), Vec2::splat(2.0 * r), r, color);
    }
    pub fn text(&mut self, pos: Vec2, size: f32, font: u8, text: impl Into<String>, color: [f32; 4], align: Align) {
        self.cmds.push(UiCmd::Text { pos, size, font, text: text.into(), color, align, shadow: false, tracking: 0.0 });
    }
    /// Text with letter spacing (`tracking` in ems) and an optional soft shadow.
    #[allow(clippy::too_many_arguments)]
    pub fn text_ex(&mut self, pos: Vec2, size: f32, font: u8, text: impl Into<String>, color: [f32; 4], align: Align, shadow: bool, tracking: f32) {
        self.cmds.push(UiCmd::Text { pos, size, font, text: text.into(), color, align, shadow, tracking });
    }
    /// Vertical gradient rect.
    pub fn gradient_v(&mut self, min: Vec2, size: Vec2, radius: f32, top: [f32; 4], bottom: [f32; 4]) {
        self.cmds.push(UiCmd::Gradient { min, size, radius, colors: [top, top, bottom, bottom] });
    }
    /// Horizontal gradient rect.
    pub fn gradient_h(&mut self, min: Vec2, size: Vec2, radius: f32, left: [f32; 4], right: [f32; 4]) {
        self.cmds.push(UiCmd::Gradient { min, size, radius, colors: [left, right, right, left] });
    }
    pub fn soft_rect(&mut self, min: Vec2, size: Vec2, radius: f32, color: [f32; 4], feather: f32) {
        self.cmds.push(UiCmd::Soft { min, size, radius, color, feather });
    }
    pub fn arc(&mut self, center: Vec2, radius: f32, thickness: f32, a0: f32, a1: f32, color: [f32; 4]) {
        if a1 > a0 {
            self.cmds.push(UiCmd::Arc { center, radius, thickness, a0, a1, color });
        }
    }
    /// Text with a soft drop shadow (readable over bright scenes).
    pub fn text_shadow(&mut self, pos: Vec2, size: f32, font: u8, text: impl Into<String>, color: [f32; 4], align: Align) {
        self.cmds.push(UiCmd::Text { pos, size, font, text: text.into(), color, align, shadow: true, tracking: 0.0 });
    }
    pub fn image(&mut self, tex: TextureId, corners: [Vec2; 4], uvs: [Vec2; 4], color: [f32; 4], clip: Option<(Vec2, Vec2, f32)>) {
        self.cmds.push(UiCmd::Image { tex, corners, uvs, color, clip });
    }
    /// Textured mesh triangle. Interpolates tint and opacity per vertex.
    /// Set repeat for wrapping UVs on both axes, otherwise the sampler clamps.
    pub fn image_triangle(&mut self, tex: TextureId, points: [Vec2; 3], uvs: [Vec2; 3], colors: [[f32; 4]; 3], repeat: bool) {
        self.cmds.push(UiCmd::ImageTriangle { tex, points, uvs, colors, repeat });
    }
    pub fn star(&mut self, center: Vec2, radius: f32, color: [f32; 4], border: f32) {
        self.cmds.push(UiCmd::Star { center, radius, color, border });
    }
    pub fn tri(&mut self, pts: [Vec2; 3], color: [f32; 4]) {
        self.cmds.push(UiCmd::Tri { pts, color });
    }
    /// Anti-aliased line segment (radar walls, crosshair arms, graphs).
    pub fn line(&mut self, a: Vec2, b: Vec2, thickness: f32, color: [f32; 4]) {
        self.cmds.push(UiCmd::Line { a, b, thickness, color });
    }
    /// Blend mode for everything recorded after this call (until the next `set_blend`).
    pub fn set_blend(&mut self, blend: UiBlend) {
        self.cmds.push(UiCmd::Blend(blend));
    }
    /// Closed or open polyline.
    pub fn polyline(&mut self, pts: &[Vec2], thickness: f32, color: [f32; 4], closed: bool) {
        for w in pts.windows(2) {
            self.line(w[0], w[1], thickness, color);
        }
        if closed && pts.len() > 2 {
            self.line(pts[pts.len() - 1], pts[0], thickness, color);
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct UiVertex {
    pos: [f32; 2],
    uv: [f32; 2],
    local: [f32; 2],
    color: [f32; 4],
    params: [f32; 4],
    mode: f32,
    _pad: f32,
}

const UI_ATTRS: [wgpu::VertexAttribute; 6] =
    wgpu::vertex_attr_array![0 => Float32x2, 1 => Float32x2, 2 => Float32x2, 3 => Float32x4, 4 => Float32x4, 5 => Float32];

const BLENDS: [UiBlend; 3] = [UiBlend::Alpha, UiBlend::Additive, UiBlend::Lighten];

/// The shader outputs premultiplied colour, so every mode is a plain fixed-function blend.
fn blend_state(blend: UiBlend) -> wgpu::BlendState {
    use wgpu::{BlendComponent, BlendFactor, BlendOperation};
    let comp = |src_factor, dst_factor, operation| BlendComponent { src_factor, dst_factor, operation };
    match blend {
        UiBlend::Alpha => wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING,
        UiBlend::Additive => wgpu::BlendState {
            color: comp(BlendFactor::One, BlendFactor::One, BlendOperation::Add),
            alpha: comp(BlendFactor::Zero, BlendFactor::One, BlendOperation::Add),
        },
        UiBlend::Lighten => wgpu::BlendState {
            color: comp(BlendFactor::One, BlendFactor::One, BlendOperation::Max),
            alpha: comp(BlendFactor::One, BlendFactor::One, BlendOperation::Max),
        },
    }
}

#[derive(Clone, Copy)]
struct Glyph {
    uv0: Vec2,
    uv1: Vec2,
    size: Vec2,
    offset: Vec2, // from pen position on the baseline to the bitmap's top-left (y down)
    advance: f32,
}

const ATLAS: u32 = 4096;
const BUCKETS: [f32; 13] = [12.,14.,16.,18.,20.,24.,28.,36.,48.,64.,96.,144.,192.];

// Exclusive right and bottom. R8 source rows keep the full, aligned atlas stride.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AtlasRect {
    x: u32,
    y: u32,
    right: u32,
    bottom: u32,
}

impl AtlasRect {
    const FULL: Self = Self { x: 0, y: 0, right: ATLAS, bottom: ATLAS };

    fn byte_range(self) -> std::ops::Range<usize> {
        let start = self.y * ATLAS + self.x;
        let end = (self.bottom - 1) * ATLAS + self.right;
        start as usize..end as usize
    }
}

struct FontAtlas {
    fonts: Vec<(fontdue::Font, f32)>,
    glyphs: HashMap<(u8, u8, char), Glyph>,
    pixels: Vec<u8>,
    pen: (u32, u32, u32), // x, y, row height
    dirty: Option<AtlasRect>,
    generation: u64,
}

impl FontAtlas {
    fn new() -> Self {
        // wgpu zero-initialises new texture regions on first use.
        Self { fonts: Vec::new(), glyphs: HashMap::new(), pixels: vec![0; (ATLAS * ATLAS) as usize], pen: (1, 1, 0), dirty: None, generation: 0 }
    }

    fn bucket(size: f32) -> u8 {
        BUCKETS.iter().position(|&b| b >= size * 0.95).unwrap_or(BUCKETS.len() - 1) as u8
    }

    fn pack(&mut self, w: u32, h: u32, bmp: &[u8]) -> (u32, u32) {
        if self.pen.0 + w + 2 >= ATLAS {
            self.pen = (1, self.pen.1 + self.pen.2 + 2, 0);
        }
        if self.pen.1 + h + 2 >= ATLAS {
            // Atlas full: start over (rare; glyphs are re-rasterised on demand).
            self.pixels.fill(0);
            self.glyphs.clear();
            self.pen = (1, 1, 0);
            self.dirty = Some(AtlasRect::FULL);
            self.generation += 1;
        }
        let (x0, y0) = (self.pen.0, self.pen.1);
        for y in 0..h {
            let dst = ((y0 + y) * ATLAS + x0) as usize;
            self.pixels[dst..dst + w as usize].copy_from_slice(&bmp[(y * w) as usize..((y + 1) * w) as usize]);
        }
        self.pen.0 += w + 2;
        self.pen.2 = self.pen.2.max(h);
        if w > 0 && h > 0 {
            let r = self.dirty.get_or_insert(AtlasRect { x: x0, y: y0, right: x0 + w, bottom: y0 + h });
            r.x = r.x.min(x0);
            r.y = r.y.min(y0);
            r.right = r.right.max(x0 + w);
            r.bottom = r.bottom.max(y0 + h);
        }
        (x0, y0)
    }

    fn glyph(&mut self, font: u8, bucket: u8, c: char) -> Glyph {
        if let Some(g) = self.glyphs.get(&(font, bucket, c)) {
            return *g;
        }
        let px = BUCKETS[bucket as usize];
        let (f, width) = &self.fonts[(font as usize).min(self.fonts.len().saturating_sub(1))];
        let width = *width;
        let (m, bmp) = f.rasterize(c, px);
        let (w, h) = (m.width as u32, m.height as u32);
        let (x0, y0) = self.pack(w, h, &bmp);
        let g = Glyph {
            uv0: Vec2::new(x0 as f32, y0 as f32) / ATLAS as f32,
            uv1: Vec2::new((x0 + w) as f32, (y0 + h) as f32) / ATLAS as f32,
            size: Vec2::new(w as f32 * width, h as f32),
            offset: Vec2::new(m.xmin as f32 * width, -(m.ymin as f32 + h as f32)),
            advance: m.advance_width * width,
        };
        self.glyphs.insert((font, bucket, c), g);
        g
    }

    fn ascent(&self, font: u8, size: f32) -> f32 {
        self.fonts
            .get(font as usize)
            .and_then(|(f, _)| f.horizontal_line_metrics(size))
            .map(|m| m.ascent)
            .unwrap_or(size * 0.8)
    }

    fn measure(&mut self, font: u8, size: f32, text: &str) -> f32 {
        self.measure_tracked(font, size, text, 0.0)
    }

    fn measure_tracked(&mut self, font: u8, size: f32, text: &str, tracking: f32) -> f32 {
        let b = Self::bucket(size);
        let scale = size / BUCKETS[b as usize];
        let n = text.chars().count();
        let w: f32 = text.chars().map(|c| self.glyph(font, b, c).advance * scale).sum();
        w + tracking * size * n.saturating_sub(1) as f32
    }
}

// All UI primitives use the same two triangles. Share the corner indices across
// frames and upload just four vertices per quad, including gradients and text.
fn quad_indices(vertices: usize) -> Vec<u32> {
    debug_assert!(vertices.is_multiple_of(4));
    let mut indices = Vec::with_capacity(vertices / 4 * 6);
    for v in (0..vertices as u32).step_by(4) {
        indices.extend_from_slice(&[v, v + 1, v + 2, v, v + 2, v + 3]);
    }
    indices
}

fn ui_buffers(device: &wgpu::Device, capacity: usize) -> (wgpu::Buffer, wgpu::Buffer) {
    let vertices = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ui vertices"),
        size: (capacity * std::mem::size_of::<UiVertex>()) as u64,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let indices = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ui quad indices"),
        contents: bytemuck::cast_slice(&quad_indices(capacity)),
        usage: wgpu::BufferUsages::INDEX,
    });
    (vertices, indices)
}

pub struct UiRenderer {
    atlas: FontAtlas,
    atlas_tex: wgpu::Texture,
    glyph_run: Vec<Glyph>,
    globals: wgpu::Buffer,
    screen_size: Option<(u32, u32)>,
    group0: [wgpu::BindGroup; 2],
    image_layout: wgpu::BindGroupLayout,
    image_groups: HashMap<u32, wgpu::BindGroup>,
    white_group: wgpu::BindGroup,
    /// Indexed by `UiBlend`.
    pipelines_surface: [wgpu::RenderPipeline; 3],
    pipelines_capture: [wgpu::RenderPipeline; 3],
    vbuf: wgpu::Buffer,
    ibuf: wgpu::Buffer,
    vcap: usize,
    verts: Vec<UiVertex>,
    draws: Vec<(Option<TextureId>, UiBlend, bool, u32, u32)>,
    blend: UiBlend,
}

impl UiRenderer {
    pub fn new(device: &wgpu::Device, surface_format: wgpu::TextureFormat, capture_format: wgpu::TextureFormat, white: &wgpu::TextureView) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("ui"), source: wgpu::ShaderSource::Wgsl(include_str!("shaders/ui.wgsl").into()) });
        let tex_entry = |binding, vis| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: vis,
            ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
            count: None,
        };
        let layout0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ui globals"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                tex_entry(1, wgpu::ShaderStages::FRAGMENT),
                wgpu::BindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
            ],
        });
        let image_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("ui image"), entries: &[tex_entry(0, wgpu::ShaderStages::FRAGMENT)] });
        let atlas_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ui font atlas"),
            size: wgpu::Extent3d { width: ATLAS, height: ATLAS, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let atlas_view = atlas_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let globals = device.create_buffer(&wgpu::BufferDescriptor { label: Some("ui globals"), size: 16, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let group0 = [wgpu::AddressMode::ClampToEdge, wgpu::AddressMode::Repeat].map(|mode| {
            let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("ui"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::MipmapFilterMode::Linear,
                address_mode_u: mode,
                address_mode_v: mode,
                ..Default::default()
            });
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ui globals"),
                layout: &layout0,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: globals.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&atlas_view) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&sampler) },
                ],
            })
        });
        let white_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ui white"),
            layout: &image_layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(white) }],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("ui"), bind_group_layouts: &[Some(&layout0), Some(&image_layout)], immediate_size: 0 });
        let pipeline = |format, blend| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("ui"),
                layout: Some(&pl),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_ui"),
                    compilation_options: Default::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout { array_stride: std::mem::size_of::<UiVertex>() as u64, step_mode: wgpu::VertexStepMode::Vertex, attributes: &UI_ATTRS })],
                },
                primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs_ui"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState { format, blend: Some(blend_state(blend)), write_mask: wgpu::ColorWrites::ALL })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let vcap = 16384;
        let (vbuf, ibuf) = ui_buffers(device, vcap);
        Self {
            atlas: FontAtlas::new(),
            atlas_tex,
            glyph_run: Vec::new(),
            globals,
            screen_size: None,
            group0,
            image_layout,
            image_groups: HashMap::new(),
            white_group,
            pipelines_surface: BLENDS.map(|b| pipeline(surface_format, b)),
            pipelines_capture: BLENDS.map(|b| pipeline(capture_format, b)),
            vbuf,
            ibuf,
            vcap,
            verts: Vec::new(),
            draws: Vec::new(),
            blend: UiBlend::Alpha,
        }
    }

    pub fn forget_scene(&mut self) {self.image_groups.remove(&u32::MAX);}
    pub(super) fn forget_texture(&mut self, id: TextureId) {self.image_groups.remove(&id.0);}
    pub fn font_count(&self) -> usize {
        self.atlas.fonts.len()
    }

    pub fn add_font(&mut self, bytes: &[u8], width: f32) -> Result<u8, String> {
        let f = fontdue::Font::from_bytes(bytes, fontdue::FontSettings::default()).map_err(|e| e.to_string())?;
        self.atlas.fonts.push((f, width));
        Ok(self.atlas.fonts.len() as u8 - 1)
    }

    pub fn measure(&mut self, font: u8, size: f32, text: &str) -> f32 {
        if self.atlas.fonts.is_empty() {
            return 0.0;
        }
        self.atlas.measure(font, size, text)
    }

    pub fn measure_tracked(&mut self, font: u8, size: f32, text: &str, tracking: f32) -> f32 {
        if self.atlas.fonts.is_empty() {
            return 0.0;
        }
        self.atlas.measure_tracked(font, size, text, tracking)
    }

    fn push_quad(&mut self, image: Option<TextureId>, corners: [Vec2; 4], uvs: [Vec2; 4], locals: [Vec2; 4], color: [f32; 4], params: [f32; 4], mode: f32) {
        self.push_quad_colors(image, corners, uvs, locals, [color; 4], params, mode, false);
    }

    #[allow(clippy::too_many_arguments)]
    fn push_quad_colors(&mut self, image: Option<TextureId>, corners: [Vec2; 4], uvs: [Vec2; 4], locals: [Vec2; 4], colors: [[f32; 4]; 4], params: [f32; 4], mode: f32, repeat: bool) {
        let v = |i: usize| UiVertex { pos: corners[i].to_array(), uv: uvs[i].to_array(), local: locals[i].to_array(), color: colors[i], params, mode, _pad: 0.0 };
        let start = self.verts.len() as u32 / 4 * 6;
        self.verts.extend_from_slice(&[v(0), v(1), v(2), v(3)]);
        let blend = self.blend;
        match self.draws.last_mut() {
            Some((img, b, r, _, count)) if *img == image && *b == blend && *r == repeat => *count += 6,
            _ => self.draws.push((image, blend, repeat, start, 6)),
        }
    }

    fn tessellate(&mut self, frame: &UiFrame) {
        self.verts.clear();
        self.draws.clear();
        self.blend = UiBlend::Alpha;
        for cmd in &frame.cmds {
            match cmd {
                UiCmd::Glass{min,size,radius,tint,frost}=>{
                    let half=*size*0.5;
                    let a=*min-Vec2::ONE;
                    let b=*min+*size+Vec2::ONE;
                    let corners=[a,Vec2::new(b.x,a.y),b,Vec2::new(a.x,b.y)];
                    let locals=corners.map(|p|p-*min-half);
                    self.push_quad(Some(TextureId(u32::MAX)),corners,[Vec2::ZERO;4],locals,*tint,[half.x,half.y,radius.min(half.x.min(half.y)),*frost],5.0);
                }
                UiCmd::Silhouette{tex,min,size,color}=>{
                    let a=*min;
                    let b=a+*size;
                    self.push_quad(Some(*tex),[a,Vec2::new(b.x,a.y),b,Vec2::new(a.x,b.y)],[Vec2::ZERO,Vec2::X,Vec2::ONE,Vec2::Y],[Vec2::ZERO;4],*color,[0.0;4],6.0);
                }
                UiCmd::Blend(b) => self.blend = *b,
                UiCmd::Rect { min, size, radius, color, border } => {
                    let pad = 1.0;
                    let a = *min - Vec2::splat(pad);
                    let b = *min + *size + Vec2::splat(pad);
                    let half = *size * 0.5;
                    let c = *min + half;
                    let corners = [a, Vec2::new(b.x, a.y), b, Vec2::new(a.x, b.y)];
                    let locals = corners.map(|p| p - c);
                    self.push_quad(None, corners, [Vec2::ZERO; 4], locals, *color, [half.x, half.y, radius.min(half.x.min(half.y)), *border], 0.0);
                }
                UiCmd::Gradient { min, size, radius, colors } => {
                    let a = *min;
                    let b = *min + *size;
                    let half = *size * 0.5;
                    let c = *min + half;
                    let corners = [a, Vec2::new(b.x, a.y), b, Vec2::new(a.x, b.y)];
                    let locals = corners.map(|p| p - c);
                    self.push_quad_colors(None, corners, [Vec2::ZERO; 4], locals, *colors, [half.x, half.y, radius.min(half.x.min(half.y)), 0.0], 0.0, false);
                }
                UiCmd::Soft { min, size, radius, color, feather } => {
                    let pad = *feather + 1.0;
                    let a = *min - Vec2::splat(pad);
                    let b = *min + *size + Vec2::splat(pad);
                    let half = *size * 0.5;
                    let c = *min + half;
                    let corners = [a, Vec2::new(b.x, a.y), b, Vec2::new(a.x, b.y)];
                    let locals = corners.map(|p| p - c);
                    self.push_quad(None, corners, [Vec2::ZERO; 4], locals, *color, [half.x, half.y, radius.min(half.x.min(half.y)), -feather.max(0.5)], 0.0);
                }
                UiCmd::Arc { center, radius, thickness, a0, a1, color } => {
                    let r = radius + thickness;
                    let corners = [*center + Vec2::new(-r, -r), *center + Vec2::new(r, -r), *center + Vec2::new(r, r), *center + Vec2::new(-r, r)];
                    let locals = corners.map(|p| p - *center);
                    let mid = (a0 + a1) * 0.5;
                    let half = ((a1 - a0) * 0.5).min(std::f32::consts::PI);
                    self.push_quad(None, corners, [Vec2::ZERO; 4], locals, *color, [*radius, thickness * 0.5, mid, half], 4.0);
                }
                UiCmd::Star { center, radius, color, border } => {
                    let r = radius * 1.1;
                    let corners = [*center + Vec2::new(-r, -r), *center + Vec2::new(r, -r), *center + Vec2::new(r, r), *center + Vec2::new(-r, r)];
                    let locals = corners.map(|p| p - *center);
                    self.push_quad(None, corners, [Vec2::ZERO; 4], locals, *color, [*radius, 0.0, 0.0, *border], 3.0);
                }
                UiCmd::Tri { pts, color } => {
                    // Degenerate quad (pts[2] twice) with a fully covering SDF: solid fill.
                    let corners = [pts[0], pts[1], pts[2], pts[2]];
                    self.push_quad(None, corners, [Vec2::ZERO; 4], [Vec2::ZERO; 4], *color, [1e6, 1e6, 0.0, 0.0], 0.0);
                }
                UiCmd::Line { a, b, thickness, color } => {
                    let d = *b - *a;
                    let len = d.length();
                    let dir = if len > 1e-4 { d / len } else { Vec2::X };
                    let nrm = Vec2::new(-dir.y, dir.x);
                    let r = thickness * 0.5;
                    // Capsule SDF in the segment's own frame; 1 px padding for anti-aliasing.
                    let hx = len * 0.5 + r + 1.0;
                    let hy = r + 1.0;
                    let c = (*a + *b) * 0.5;
                    let locals = [Vec2::new(-hx, -hy), Vec2::new(hx, -hy), Vec2::new(hx, hy), Vec2::new(-hx, hy)];
                    let corners = locals.map(|l| c + dir * l.x + nrm * l.y);
                    self.push_quad(None, corners, [Vec2::ZERO; 4], locals, *color, [len * 0.5 + r, r, r, 0.0], 0.0);
                }
                UiCmd::ImageTriangle { tex, points, uvs, colors, repeat } => {
                    let ids = [0, 1, 2, 2];
                    self.push_quad_colors(Some(*tex), ids.map(|i| points[i]), ids.map(|i| uvs[i]),
                        [Vec2::ZERO; 4], ids.map(|i| colors[i]), [0.; 4], 2., *repeat);
                }
                UiCmd::Image { tex, corners, uvs, color, clip } => {
                    let (locals, params) = match clip {
                        Some((c, half, r)) => (corners.map(|p| p - *c), [half.x, half.y, *r, 0.0]),
                        None => ([Vec2::ZERO; 4], [0.0; 4]),
                    };
                    self.push_quad(Some(*tex), *corners, *uvs, locals, *color, params, 2.0);
                }
                UiCmd::Text { pos, size, font, text, color, align, shadow, tracking } => {
                    if self.atlas.fonts.is_empty() {
                        continue;
                    }
                    // A glyph's atlas lookup is shared by alignment, shadow and foreground.
                    let b = FontAtlas::bucket(*size);
                    let scale = size / BUCKETS[b as usize];
                    self.glyph_run.clear();
                    self.glyph_run.extend(text.chars().map(|ch| self.atlas.glyph(*font, b, ch)));
                    let width = || {
                        let w: f32 = self.glyph_run.iter().map(|g| g.advance * scale).sum();
                        w + tracking * size * self.glyph_run.len().saturating_sub(1) as f32
                    };
                    let x0 = match align {
                        Align::Left => pos.x,
                        Align::Center => pos.x - width() * 0.5,
                        Align::Right => pos.x - width(),
                    };
                    let baseline = (pos.y + self.atlas.ascent(*font, *size)).round();
                    let passes: &[(Vec2, [f32; 4])] = if *shadow {
                        &[(Vec2::new(0.0, size * 0.05 + 1.0), [0.0, 0.0, 0.0, color[3] * 0.45]), (Vec2::ZERO, *color)]
                    } else {
                        &[(Vec2::ZERO, *color)]
                    };
                    for &(off, col) in passes {
                        let mut x = x0;
                        for i in 0..self.glyph_run.len() {
                            let g = self.glyph_run[i];
                            if g.size.x > 0.0 && g.size.y > 0.0 {
                                let p0 = Vec2::new(x, baseline) + g.offset * scale + off;
                                let p1 = p0 + g.size * scale;
                                let corners = [p0, Vec2::new(p1.x, p0.y), p1, Vec2::new(p0.x, p1.y)];
                                // Second face is used for slanted headings and the logotype.
                                let corners = if *font == 1 { corners.map(|p| {
                                    Vec2::new(p.x + (baseline - p.y) * 0.16, p.y)
                                }) } else {corners};
                                let uvs = [g.uv0, Vec2::new(g.uv1.x, g.uv0.y), g.uv1, Vec2::new(g.uv0.x, g.uv1.y)];
                                self.push_quad(None, corners, uvs, [Vec2::ZERO; 4], col, [0.0; 4], 1.0);
                            }
                            x += g.advance * scale + tracking * size;
                        }
                    }
                }
            }
        }
    }

    /// Upload atlas/vertices and record the draw into `view` (load existing contents).
    #[allow(clippy::too_many_arguments)]
    pub fn render(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        frame: &UiFrame,
        views: &[(&wgpu::TextureView, bool)],
        size: (u32, u32),
        textures: &dyn Fn(TextureId) -> Option<wgpu::TextureView>,
    ) {
        if frame.cmds.is_empty() {
            return;
        }
        let generation = self.atlas.generation;
        self.tessellate(frame);
        // A rollover invalidates UVs emitted earlier this frame. Rebuild once,
        // bounded even if an unusually large frame cannot fit into one atlas.
        if generation != self.atlas.generation {
            self.tessellate(frame);
        }
        if self.verts.is_empty() {
            return;
        }
        if let Some(r) = self.atlas.dirty.take() {
            let origin = wgpu::Origin3d { x: r.x, y: r.y, z: 0 };
            queue.write_texture(
                wgpu::TexelCopyTextureInfo { texture: &self.atlas_tex, mip_level: 0, origin, aspect: wgpu::TextureAspect::All },
                &self.atlas.pixels[r.byte_range()],
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(ATLAS), rows_per_image: None },
                wgpu::Extent3d { width: r.right - r.x, height: r.bottom - r.y, depth_or_array_layers: 1 },
            );
        }
        if self.verts.len() > self.vcap {
            self.vcap = self.verts.len().next_power_of_two();
            (self.vbuf, self.ibuf) = ui_buffers(device, self.vcap);
        }
        queue.write_buffer(&self.vbuf, 0, bytemuck::cast_slice(&self.verts));
        if self.screen_size != Some(size) {
            let g = [size.0 as f32, size.1 as f32, 1.0 / size.0 as f32, 1.0 / size.1 as f32];
            queue.write_buffer(&self.globals, 0, bytemuck::cast_slice(&g));
            self.screen_size = Some(size);
        }
        for t in self.draws.iter().filter_map(|d| d.0) {
            if !self.image_groups.contains_key(&t.0)
                && let Some(view) = textures(t)
            {
                let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("ui image"),
                    layout: &self.image_layout,
                    entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) }],
                });
                self.image_groups.insert(t.0, bg);
            }
        }
        for (view, capture) in views {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ui"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            let pipelines = if *capture { &self.pipelines_capture } else { &self.pipelines_surface };
            pass.set_vertex_buffer(0, self.vbuf.slice(..));
            pass.set_index_buffer(self.ibuf.slice(..), wgpu::IndexFormat::Uint32);
            let mut bound = None;
            let mut wrapping = None;
            for (img, blend, repeat, start, count) in &self.draws {
                if wrapping != Some(*repeat) {
                    pass.set_bind_group(0, &self.group0[*repeat as usize], &[]);
                    wrapping = Some(*repeat);
                }
                if bound != Some(*blend) {
                    pass.set_pipeline(&pipelines[*blend as usize]);
                    bound = Some(*blend);
                }
                let group = img.and_then(|t| self.image_groups.get(&t.0));
                if group.is_none() && img.and_then(crate::FrameSlot::from_id).is_some() {
                    continue;
                }
                let group = group.unwrap_or(&self.white_group);
                pass.set_bind_group(1, group, &[]);
                pass.draw_indexed(*start..start + count, 0, 0..1);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atlas_changes_coalesce_and_keep_the_original_pitch() {
        let mut atlas = FontAtlas::new();
        atlas.pack(0, 0, &[]);
        assert_eq!(atlas.dirty, None);
        assert_eq!(atlas.pack(3, 2, &[1, 2, 3, 4, 5, 6]), (3, 1));
        assert_eq!(atlas.pack(1, 1, &[7]), (8, 1));
        let rect = atlas.dirty.take().unwrap();
        assert_eq!(rect, AtlasRect { x: 3, y: 1, right: 9, bottom: 3 });
        let data = &atlas.pixels[rect.byte_range()];
        assert_eq!(&data[..6], &[1, 2, 3, 0, 0, 7]);
        assert_eq!(&data[ATLAS as usize..], &[4, 5, 6, 0, 0, 0]);
        assert_eq!(ATLAS % wgpu::COPY_BYTES_PER_ROW_ALIGNMENT, 0);
        atlas.pen.0 = ATLAS - 2;
        assert_eq!(atlas.pack(1, 1, &[8]), (1, 5));
        assert_eq!(atlas.dirty.unwrap().byte_range().len(), 1);
        atlas.pen.1 = ATLAS - 2;
        assert_eq!(atlas.pack(1, 1, &[9]), (1, 1));
        assert_eq!(atlas.generation, 1);
        assert_eq!(atlas.dirty.unwrap().byte_range(), 0..atlas.pixels.len());
        assert_eq!(atlas.pixels[(ATLAS + 3) as usize], 0);
    }

    #[test]
    fn shared_quad_indices_preserve_triangle_order_for_large_batches() {
        let indices = quad_indices(131072);
        assert_eq!(indices.len(), 131072 / 4 * 6);
        for (quad, face) in indices.chunks_exact(6).enumerate() {
            let i = quad as u32 * 4;
            assert_eq!(face, [i, i + 1, i + 2, i, i + 2, i + 3]);
        }
    }
}
