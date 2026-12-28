//! GPU resource stores: textures, meshes, materials and models.

use dirgon_assets::{Aabb, AlphaMode, MaterialData, ModelData, PrimitiveData, TexKind, TextureData, Toon};
use glam::Mat4;
use wgpu::util::DeviceExt;

use crate::types::{MaterialUniform, SkinVertex, Vertex};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TextureId(pub u32);
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct MeshId(pub u32);
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct MaterialId(pub u32);
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ModelId(pub u32);

#[derive(Clone)]
pub struct GpuTexture {
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub bytes: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Surface { Mixed, Solid, Grass, Land }

// UV1.x >= 19.5 rounds to a block label which may discard individual fragments.
fn surface(tags: &[[f32; 2]], vertex_count: usize) -> Surface {
    if !tags.is_empty() && tags.len() == vertex_count {
        if tags.iter().all(|v| v[0] == 3.) { return Surface::Grass; }
        if tags.iter().all(|v| v[0] == 13.) { return Surface::Land; }
    }
    if tags.iter().all(|v| v[0] < 19.5) { Surface::Solid } else { Surface::Mixed }
}

#[test]
fn surface_specialization_requires_consistent_vertex_tags() {
    assert_eq!(surface(&[], 3), Surface::Solid);
    assert_eq!(surface(&[[3., 0.]; 3], 3), Surface::Grass);
    assert_eq!(surface(&[[13., 1.]; 3], 3), Surface::Land);
    assert_eq!(surface(&[[3., 0.]; 2], 3), Surface::Solid);
    assert_eq!(surface(&[[3., 0.], [13., 0.], [64., 1.]], 3), Surface::Mixed);
}

// One format per mesh, including all LODs. Keep offsets in indices, not bytes.
fn compact_indices(indices: &[u32]) -> Option<Vec<u16>> {
    indices.iter().all(|&i| i <= u16::MAX as u32)
        .then(|| indices.iter().map(|&i| i as u16).collect())
}

#[test]
fn short_indices_keep_the_full_triangle_list_range() {
    assert_eq!(compact_indices(&[65_535, 3, 1]).unwrap(), [65_535, 3, 1]);
    assert!(compact_indices(&[3, 0, 1, 65_536, 1, 2]).is_none());
}

pub struct GpuMesh {
    pub(crate) surface: Surface,
    /// Maximum absolute flex attribute used by wind.wgsl, or None on rigid meshes.
    pub(crate) wind: Option<f32>,
    pub vertices: wgpu::Buffer,
    pub skin: Option<wgpu::Buffer>,
    pub indices: wgpu::Buffer,
    pub index_format: wgpu::IndexFormat,
    pub index_count: u32,
    pub bounds: Aabb,
    /// (first index, index count, model-space error) per LOD; [0] is the full mesh.
    pub lods: Vec<(u32, u32, f32)>,
    // Position-only indices appended to the shared GPU buffer, never used
    // for alpha masks, skinned actors, wind or the main colour pass.
    pub(crate) opaque_depth: Vec<(u32, u32, f32)>,
}

#[derive(Clone)]
pub struct GpuMaterial {
    pub bind_group: wgpu::BindGroup,
    pub buffer: wgpu::Buffer,
    pub alpha: AlphaMode,
    pub double_sided: bool,
    pub foliage: bool,
    pub(crate) rigid_paint: bool,
    /// Drawn again as an inverted hull (outline width > 0, opaque).
    pub outline: bool,
}

#[derive(Clone, Debug)]
pub struct ModelPart {
    pub mesh: MeshId,
    pub material: MaterialId,
    /// Model-space transform of the part (identity for skinned parts).
    pub local: Mat4,
    /// Bounds in part space.
    pub bounds: Aabb,
    pub skinned: bool,
}

#[derive(Clone, Debug)]
pub struct GpuModel {
    pub name: String,
    pub parts: Vec<ModelPart>,
    pub bounds: Aabb,
    pub skinned: bool,
}

/// Material description that references already-uploaded textures.
#[derive(Clone, Debug)]
pub struct MaterialDesc {
    pub base_color: [f32; 4],
    pub base_color_tex: Option<TextureId>,
    pub metallic: f32,
    pub roughness: f32,
    pub metallic_roughness_tex: Option<TextureId>,
    pub normal_tex: Option<TextureId>,
    pub normal_scale: f32,
    pub occlusion_tex: Option<TextureId>,
    pub occlusion_strength: f32,
    pub emissive: [f32; 3],
    pub emissive_tex: Option<TextureId>,
    pub alpha_mode: AlphaMode,
    pub double_sided: bool,
    /// Static two-sided leaf masks with wind weights in UV1.
    pub foliage: bool,
    pub uv_scale: [f32; 2],
    pub uv_offset: [f32; 2],
    /// See `MaterialData::toon` and the outline fields there.
    pub toon: Option<Toon>,
    pub outline_width: f32,
    pub outline_color: [f32; 3],
    pub outline_tex: Option<TextureId>,
    /// See `MaterialData::bake_mul_tex`.
    pub bake_mul_tex: Option<TextureId>,
    pub bake_add_tex: Option<TextureId>,
    /// Positive values enable parallax interiors on vertical pane geometry.
    /// UV1 provides aspect and a style seed.
    pub interior_depth: f32,
    /// Optional scrolling wave slopes, in UV cycles per second. A zero
    /// value leaves the regular static metallic/roughness model in use.
    pub wave_speed: f32,
    /// Optional terrain snow line in world units. The layer accumulates
    /// on shallow slopes with a noisy transition to clear rock.
    pub snow_line: Option<f32>,
    /// Radius-dependent slope for a curved reflective plate. UV1 spans
    /// [-1,1] across the face. A negative value selects a live sight with that magnification.
    pub lens_curvature:f32,
}

impl MaterialDesc {
    // Painted scenery still samples its world-space detail layer. Exclude
    // any custom shading, optical effects or UV-bound material maps.
    fn rigid_paint(&self) -> bool {
        self.base_color_tex.is_none() && self.metallic_roughness_tex.is_none()
            && self.normal_tex.is_none() && self.occlusion_tex.is_none()
            && self.emissive_tex.is_none() && self.bake_mul_tex.is_none()
            && self.toon.is_none() && self.interior_depth == 0.0
            && self.lens_curvature == 0.0 && self.snow_line.is_none()
            && self.wave_speed == 0.0
    }
}

#[test]
fn painted_world_keeps_detail_maps_but_not_custom_shaders() {
    let surface = MaterialDesc {
        bake_add_tex: Some(TextureId(1)),
        double_sided: true,
        ..Default::default()
    };
    assert!(surface.rigid_paint());
    for change in [
        MaterialDesc { normal_tex: Some(TextureId(2)), ..surface.clone() },
        MaterialDesc { base_color_tex: Some(TextureId(3)), ..surface.clone() },
        MaterialDesc { bake_mul_tex: Some(TextureId(4)), ..surface.clone() },
        MaterialDesc { snow_line: Some(0.), ..surface.clone() },
        MaterialDesc { interior_depth: 0.5, ..surface.clone() },
        MaterialDesc { toon: Some(Toon::default()), ..surface.clone() },
        MaterialDesc { wave_speed: 1., ..surface.clone() },
        MaterialDesc { lens_curvature: -1., ..surface.clone() },
    ] {
        assert!(!change.rigid_paint());
    }
}

impl Default for MaterialDesc {
    fn default() -> Self {
        Self {
            base_color: [1.0; 4],
            base_color_tex: None,
            metallic: 0.0,
            roughness: 0.8,
            metallic_roughness_tex: None,
            normal_tex: None,
            normal_scale: 1.0,
            occlusion_tex: None,
            occlusion_strength: 1.0,
            emissive: [0.0; 3],
            emissive_tex: None,
            alpha_mode: AlphaMode::Opaque,
            double_sided: false,
            foliage: false,
            uv_scale: [1.0; 2],
            uv_offset: [0.0; 2],
            toon: None,
            outline_width: 0.0,
            outline_color: [1.0; 3],
            outline_tex: None,
            bake_mul_tex: None,
            bake_add_tex: None,
            interior_depth: 0.0,
            wave_speed: 0.0,
            snow_line: None,
        lens_curvature:0.,
        }
    }
}

pub struct Resources {
    pub textures: Vec<GpuTexture>,
    pub meshes: Vec<GpuMesh>,
    pub materials: Vec<GpuMaterial>,
    pub models: Vec<GpuModel>,
    /// Description of every material (same index as `materials`), for variants.
    pub descs: Vec<MaterialDesc>,
    pub material_layout: wgpu::BindGroupLayout,
    pub material_sampler: wgpu::Sampler,
    pub white_srgb: TextureId,
    pub white_linear: TextureId,
    pub flat_normal: TextureId,
    pub default_material: MaterialId,
    pub texture_bytes: usize,
    pub geometry_bytes: usize,
    /// Freed slots, reused by the next upload (streaming).
    pub free_meshes: Vec<u32>,
    pub free_models: Vec<u32>,
    pub(super) free_textures: Vec<u32>,
    pub(super) free_materials: Vec<u32>,
    pub(super) group: Option<crate::UploadGroup>,
    /// Larger textures drop their top mip levels on upload (VRAM budget).
    pub max_texture_size: u32,
    /// Bytes written through the queue since the last flush (staging memory in flight).
    pending_upload: usize,
}

pub fn material_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let tex = |binding| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    };
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("material"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            tex(1),
            tex(2),
            tex(3),
            tex(4),
            tex(5),
            wgpu::BindGroupLayoutEntry {
                binding: 6,
                // The outline vertex shader reads its width mask too.
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            wgpu::BindGroupLayoutEntry { visibility: wgpu::ShaderStages::VERTEX_FRAGMENT, ..tex(7) },
            tex(8),
            tex(9),
        ],
    })
}

fn insert_slot<T>(store: &mut Vec<T>, free: &mut Vec<u32>, value: T) -> u32 {
    if let Some(i) = free.pop() {
        store[i as usize] = value;
        i
    } else {
        let i = store.len() as u32;
        store.push(value);
        i
    }
}

#[test]
fn retiring_one_slot_does_not_renumber_its_neighbours() {
    let mut slots = vec![0, 1, 2];
    let mut free = vec![1];
    assert_eq!(insert_slot(&mut slots, &mut free, 4), 1);
    assert_eq!(insert_slot(&mut slots, &mut free, 5), 3);
    assert_eq!(slots, [0, 4, 2, 5]);
}

impl Resources {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let material_layout = material_layout(device);
        let material_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("material sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 16,
            ..Default::default()
        });
        let mut r = Self {
            textures: Vec::new(),
            meshes: Vec::new(),
            materials: Vec::new(),
            models: Vec::new(),
            descs: Vec::new(),
            material_layout,
            material_sampler,
            white_srgb: TextureId(0),
            white_linear: TextureId(0),
            flat_normal: TextureId(0),
            default_material: MaterialId(0),
            texture_bytes: 0,
            geometry_bytes: 0,
            free_meshes: Vec::new(),
            free_models: Vec::new(),
            free_textures: Vec::new(),
            free_materials: Vec::new(),
            group: None,
            max_texture_size: 2048,
            pending_upload: 0,
        };
        r.white_srgb = r.upload_texture(device, queue, &TextureData::solid("white", [255; 4], TexKind::Srgb));
        r.white_linear = r.upload_texture(device, queue, &TextureData::solid("white_lin", [255; 4], TexKind::Linear));
        r.flat_normal = r.upload_texture(device, queue, &TextureData::solid("flat_normal", [128, 128, 255, 255], TexKind::Normal));
        r.default_material = r.create_material(device, &MaterialDesc { base_color: [0.7, 0.7, 0.7, 1.0], ..Default::default() });
        r
    }

    pub fn upload_texture(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, data: &TextureData) -> TextureId {
        let format = match data.kind {
            TexKind::Srgb => wgpu::TextureFormat::Rgba8UnormSrgb,
            TexKind::Linear | TexKind::Normal => wgpu::TextureFormat::Rgba8Unorm,
        };
        // Skip mips above the size budget (only when the chain has them).
        let mut skip = 0usize;
        let (mut w0, mut h0) = (data.width, data.height);
        while w0.max(h0) > self.max_texture_size && skip + 1 < data.mips.len() {
            w0 = (w0 / 2).max(1);
            h0 = (h0 / 2).max(1);
            skip += 1;
        }
        let size = wgpu::Extent3d { width: w0, height: h0, depth_or_array_layers: 1 };
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(&data.name),
            size,
            mip_level_count: (data.mips.len() - skip) as u32,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let (mut w, mut h) = (w0, h0);
        for (level, mip) in data.mips.iter().skip(skip).enumerate() {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo { texture: &texture, mip_level: level as u32, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                mip,
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4 * w), rows_per_image: Some(h) },
                wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            );
            w = (w / 2).max(1);
            h = (h / 2).max(1);
        }
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let bytes = data.mips.iter().skip(skip).map(|m| m.len()).sum::<usize>();
        self.texture_bytes += bytes;
        // Big batches of uploads keep all their staging copies alive until the next submit;
        // flush regularly so loading gigabytes of textures never exhausts host-visible memory.
        self.pending_upload += bytes;
        if self.pending_upload > 192 << 20 {
            self.pending_upload = 0;
            queue.submit(std::iter::empty());
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
        }
        let id = TextureId(insert_slot(&mut self.textures, &mut self.free_textures, GpuTexture { texture, view, bytes }));
        if let Some(g) = &mut self.group { g.textures.push(id); }
        id
    }

    pub fn upload_mesh(&mut self, device: &wgpu::Device, prim: &PrimitiveData) -> MeshId {
        self.upload_with_depth(device, prim, &[])
    }

    pub(crate) fn upload_with_depth(&mut self, device: &wgpu::Device, prim: &PrimitiveData, levels:&[dirgon_assets::lod::LodLevel]) -> MeshId {
        let verts: Vec<Vertex> = (0..prim.positions.len())
            .map(|i| Vertex {
                position: prim.positions[i],
                normal: prim.normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]),
                uv: prim.uvs.get(i).copied().unwrap_or([0.0; 2]),
                uv1: prim.uvs1.get(i).copied().unwrap_or([0.0; 2]),
                tint_ao: prim.tint_ao.get(i).copied().unwrap_or([255; 4]),
            })
            .collect();
        let vertices = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vertices"),
            contents: bytemuck::cast_slice(&verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let skin = prim.is_skinned().then(|| {
            let sk: Vec<SkinVertex> =
                prim.joints.iter().zip(&prim.weights).map(|(j, w)| SkinVertex::new(*j, *w)).collect();
            self.geometry_bytes += sk.len() * std::mem::size_of::<SkinVertex>();
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("skin"),
                contents: bytemuck::cast_slice(&sk),
                usage: wgpu::BufferUsages::VERTEX,
            })
        });
        let mut all = std::borrow::Cow::Borrowed(prim.indices.as_slice());
        let mut lods = vec![(0u32, prim.indices.len() as u32, 0.0f32)];
        for l in &prim.lods {
            lods.push((all.len() as u32, l.indices.len() as u32, l.error));
            all.to_mut().extend_from_slice(&l.indices);
        }
        let mut opaque_depth=Vec::new();
        if !levels.is_empty(){
            opaque_depth.push(lods[0]);
            for l in levels{
                opaque_depth.push((all.len() as u32,l.indices.len() as u32,l.error));
                all.to_mut().extend_from_slice(&l.indices);
            }
        }
        let short = compact_indices(&all);
        let (index_format, contents) = match short.as_deref() {
            Some(data) => (wgpu::IndexFormat::Uint16, bytemuck::cast_slice(data)),
            None => (wgpu::IndexFormat::Uint32, bytemuck::cast_slice(&all)),
        };
        let indices = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("indices"),
            contents,
            usage: wgpu::BufferUsages::INDEX,
        });
        self.geometry_bytes += (vertices.size() + indices.size()) as usize;
        let surface = surface(&prim.uvs1, prim.positions.len());
        let wind = prim.uvs1.iter()
            .filter(|v| matches!(v[0], 1. | 2. | 3.))
            .map(|v| v[1].abs())
            .reduce(f32::max);
        let mesh = GpuMesh { wind, surface, vertices, skin, indices, index_format, index_count: prim.indices.len() as u32, bounds: prim.aabb(), lods, opaque_depth };
        let id = MeshId(insert_slot(&mut self.meshes, &mut self.free_meshes, mesh));
        if let Some(g) = &mut self.group { g.geometry.meshes.push(id); }
        id
    }

    /// Release a mesh's GPU buffers; the slot is reused by a later upload.
    pub fn free_mesh(&mut self, id: MeshId) {
        let Some(m) = self.meshes.get_mut(id.0 as usize) else { return };
        if m.index_count == 0 && m.lods.is_empty() {
            return; // already freed
        }
        self.geometry_bytes = self.geometry_bytes.saturating_sub((m.vertices.size() + m.indices.size() + m.skin.as_ref().map(|b| b.size()).unwrap_or(0)) as usize);
        m.vertices.destroy();
        m.indices.destroy();
        if let Some(sk) = &m.skin {
            sk.destroy();
        }
        m.index_count = 0;
        m.lods.clear();
        m.opaque_depth.clear();
        self.free_meshes.push(id.0);
    }

    /// Forget a model (its parts); the slot is reused by a later `add_model`.
    pub fn free_model(&mut self, id: ModelId) {
        if let Some(m) = self.models.get_mut(id.0 as usize) {
            if m.parts.is_empty() && self.free_models.contains(&id.0) {
                return;
            }
            m.parts.clear();
            m.bounds = Aabb::EMPTY;
            self.free_models.push(id.0);
        }
    }

    pub fn create_material(&mut self, device: &wgpu::Device, d: &MaterialDesc) -> MaterialId {
        let u = material_uniform(d);
        let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("material"),
            contents: bytemuck::bytes_of(&u),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let view = |t: Option<TextureId>, fallback: TextureId| &self.textures[t.unwrap_or(fallback).0 as usize].view;
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("material"),
            layout: &self.material_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(view(d.base_color_tex, self.white_srgb)) },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(view(d.metallic_roughness_tex, self.white_linear)),
                },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(view(d.normal_tex, self.flat_normal)) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(view(d.occlusion_tex, self.white_linear)) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(view(d.emissive_tex, self.white_srgb)) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Sampler(&self.material_sampler) },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(view(d.outline_tex, self.white_srgb)) },
                wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(view(d.bake_mul_tex, self.white_srgb)) },
                wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::TextureView(view(d.bake_add_tex, self.white_srgb)) },
            ],
        });
        let material = GpuMaterial {
            bind_group,
            buffer: buf,
            alpha: d.alpha_mode,
            double_sided: d.double_sided,
            foliage: d.foliage,
            outline: has_outline(d),
            rigid_paint: d.rigid_paint(),
        };
        let id = MaterialId(insert_slot(&mut self.materials, &mut self.free_materials, material));
        if id.0 as usize == self.descs.len() {
            self.descs.push(d.clone());
        } else {
            self.descs[id.0 as usize] = d.clone();
        }
        if let Some(g) = &mut self.group { g.materials.push(id); }
        id
    }

    /// Rewrite the uniform factors of an existing material (its textures are kept).
    pub fn update_material(&mut self, queue: &wgpu::Queue, id: MaterialId, d: &MaterialDesc) {
        let Some(m) = self.materials.get_mut(id.0 as usize) else { return };
        m.alpha = d.alpha_mode;
        m.double_sided = d.double_sided;
        m.foliage = d.foliage;
        m.outline = has_outline(d);
        let keep = &self.descs[id.0 as usize];
        let mut nd = d.clone();
        nd.base_color_tex = keep.base_color_tex;
        nd.metallic_roughness_tex = keep.metallic_roughness_tex;
        nd.normal_tex = keep.normal_tex;
        nd.occlusion_tex = keep.occlusion_tex;
        nd.emissive_tex = keep.emissive_tex;
        nd.outline_tex = keep.outline_tex;
        nd.bake_mul_tex = keep.bake_mul_tex;
        nd.bake_add_tex = keep.bake_add_tex;
        m.rigid_paint = nd.rigid_paint();
        queue.write_buffer(&m.buffer, 0, bytemuck::bytes_of(&material_uniform(&nd)));
        self.descs[id.0 as usize] = nd;
    }

    pub fn add_model(&mut self, model: GpuModel) -> ModelId {
        let id = ModelId(insert_slot(&mut self.models, &mut self.free_models, model));
        if let Some(g) = &mut self.group { g.geometry.models.push(id); }
        id
    }

    /// Uploads every texture, material and primitive of a glTF model and flattens its node tree.
    pub fn upload_model(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, data: &ModelData) -> ModelId {
        let tex_ids: Vec<TextureId> = data.textures.iter().map(|t| self.upload_texture(device, queue, t)).collect();
        let mat_ids: Vec<MaterialId> = data
            .materials
            .iter()
            .map(|m| {
                let desc = material_desc_from_data(m, &tex_ids);
                self.create_material(device, &desc)
            })
            .collect();
        self.upload_with_materials(device, data, &mat_ids)
    }

    pub fn upload_with_materials(&mut self, device: &wgpu::Device, data: &ModelData, mat_ids: &[MaterialId]) -> ModelId {
        assert_eq!(mat_ids.len(),data.materials.len());
        let mesh_ids: Vec<Vec<(MeshId, Option<usize>, bool)>> = data
            .meshes
            .iter()
            .map(|m| m.primitives.iter().map(|p| (self.upload_mesh(device, p), p.material, p.is_skinned())).collect())
            .collect();
        let globals = data.node_globals();
        let mut parts = Vec::new();
        let mut bounds = Aabb::EMPTY;
        let mut any_skinned = false;
        for (ni, node) in data.nodes.iter().enumerate() {
            let Some(mi) = node.mesh else { continue };
            for &(mesh, mat, skinned) in &mesh_ids[mi] {
                let skinned = skinned && node.skin.is_some();
                any_skinned |= skinned;
                let local = if skinned { Mat4::IDENTITY } else { globals[ni] };
                let mut b = self.meshes[mesh.0 as usize].bounds;
                if skinned {
                    // Animated vertices leave the bind-pose box; pad generously.
                    let pad = b.size().max_element() * 0.25;
                    b.min -= glam::Vec3::splat(pad);
                    b.max += glam::Vec3::splat(pad);
                }
                bounds = bounds.union(&b.transformed(&local));
                parts.push(ModelPart {
                    mesh,
                    material: mat.map(|m| mat_ids[m]).unwrap_or(self.default_material),
                    local,
                    bounds: b,
                    skinned,
                });
            }
        }
        self.add_model(GpuModel { name: data.name.clone(), parts, bounds, skinned: any_skinned })
    }
}

/// One root node of a modular kit: its parts can be re-composed into new models.
#[derive(Clone, Debug)]
pub struct KitPiece {
    pub name: String,
    /// Node transform inside the kit file (artist layout).
    pub transform: Mat4,
    pub parts: Vec<(MeshId, MaterialId)>,
    pub bounds: Aabb,
}

impl Resources {
    /// Uploads a kit file once (shared textures/materials) and returns each root node as a piece.
    pub fn upload_kit(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, data: &ModelData) -> (Vec<KitPiece>, Vec<(String, MaterialId)>) {
        let tex_ids: Vec<TextureId> = data.textures.iter().map(|t| self.upload_texture(device, queue, t)).collect();
        let mat_ids: Vec<MaterialId> =
            data.materials.iter().map(|m| self.create_material(device, &material_desc_from_data(m, &tex_ids))).collect();
        let globals = data.node_globals();
        let mut out = Vec::new();
        for (ni, node) in data.nodes.iter().enumerate() {
            let Some(mi) = node.mesh else { continue };
            let mut parts = Vec::new();
            let mut bounds = Aabb::EMPTY;
            for p in &data.meshes[mi].primitives {
                let mesh = self.upload_mesh(device, p);
                bounds = bounds.union(&self.meshes[mesh.0 as usize].bounds);
                parts.push((mesh, p.material.map(|m| mat_ids[m]).unwrap_or(self.default_material)));
            }
            out.push(KitPiece { name: node.name.clone(), transform: globals[ni], parts, bounds });
        }
        let names = data.materials.iter().map(|m| m.name.clone()).zip(mat_ids.iter().copied()).collect();
        (out, names)
    }
}

pub fn material_desc_from_data(m: &MaterialData, tex_ids: &[TextureId]) -> MaterialDesc {
    let t = |r: &Option<dirgon_assets::TexRef>| r.as_ref().map(|r| tex_ids[r.texture]);
    let (uv_scale, uv_offset) = m.base_color_tex.as_ref().map(|r| (r.uv_scale, r.uv_offset)).unwrap_or(([1.0; 2], [0.0; 2]));
    MaterialDesc {
        interior_depth: 0.0,
        wave_speed: 0.0,
        snow_line: None,
        lens_curvature:0.,
        base_color: m.base_color,
        base_color_tex: t(&m.base_color_tex),
        metallic: m.metallic,
        roughness: m.roughness,
        metallic_roughness_tex: t(&m.metallic_roughness_tex),
        normal_tex: t(&m.normal_tex),
        normal_scale: m.normal_scale,
        occlusion_tex: t(&m.occlusion_tex),
        occlusion_strength: m.occlusion_strength,
        emissive: m.emissive,
        emissive_tex: t(&m.emissive_tex),
        alpha_mode: m.alpha_mode,
        double_sided: m.double_sided,
        foliage: false,
        uv_scale,
        uv_offset,
        toon: m.toon,
        outline_width: m.outline_width,
        outline_color: m.outline_color,
        outline_tex: t(&m.outline_tex),
        bake_mul_tex: t(&m.bake_mul_tex),
        bake_add_tex: t(&m.bake_add_tex),
    }
}

fn has_outline(d: &MaterialDesc) -> bool {
    d.outline_width > 0.0 && matches!(d.alpha_mode, AlphaMode::Opaque)
}

#[test]
fn pbr_layers_distinguish_missing_textures_from_bound_maps() {
    let mut d = MaterialDesc::default();
    assert_eq!(material_uniform(&d).flags[1], 0);
    d.double_sided = true;
    d.base_color_tex = Some(TextureId(0));
    d.occlusion_tex = Some(TextureId(7));
    assert_eq!(material_uniform(&d).flags[1], 1 | 2 | 16);
    d.double_sided = false;
    d.normal_tex = Some(TextureId(3));
    d.emissive_tex = Some(TextureId(4));
    d.metallic_roughness_tex = Some(TextureId(5));
    assert_eq!(material_uniform(&d).flags[1], 2 | 4 | 8 | 16 | 32);
}

fn material_uniform(d: &MaterialDesc) -> MaterialUniform {
    let (mode, cutoff) = match d.alpha_mode {
        AlphaMode::Opaque => (0u32, 0.5),
        AlphaMode::Mask(c) => (1, c),
        AlphaMode::Blend => (2, 0.0),
    };
    let toon = d.toon.unwrap_or_default();
    // Match pbr.wgsl: use constants for absent textures instead of sampling the fallback tiles.
    let layers = d.double_sided as u32
        | (d.base_color_tex.is_some() as u32) << 1
        | (d.metallic_roughness_tex.is_some() as u32) << 2
        | (d.normal_tex.is_some() as u32) << 3
        | (d.occlusion_tex.is_some() as u32) << 4
        | (d.emissive_tex.is_some() as u32) << 5;
    MaterialUniform {
        base_color: d.base_color,
        emissive: [d.emissive[0], d.emissive[1], d.emissive[2], d.normal_scale],
        params: [d.metallic, d.roughness, d.occlusion_strength, cutoff],
        uv_transform: [d.uv_scale[0], d.uv_scale[1], d.uv_offset[0], d.uv_offset[1]],
        // z: baked light on UV1, w: the bake has an add layer.
        flags: [mode, layers, d.bake_mul_tex.is_some() as u32, d.bake_add_tex.is_some() as u32],
        toon: [toon.shade[0], toon.shade[1], toon.shade[2], toon.threshold],
        toon_params: [toon.softness, toon.rim, d.toon.is_some() as u32 as f32, d.interior_depth],
        motion: [d.wave_speed, d.snow_line.unwrap_or_default(), d.snow_line.is_some() as u32 as f32, d.lens_curvature],
        outline: [d.outline_color[0], d.outline_color[1], d.outline_color[2], d.outline_width],
    }
}
