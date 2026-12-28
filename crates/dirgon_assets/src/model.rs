//! glTF 2.0 / GLB import into engine-neutral CPU data.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, bail};
use glam::{Mat4, Quat, Vec3};
use rayon::prelude::*;

use crate::animation::{AnimationClip, Channel, ChannelValues, Interpolation};
use crate::texture::{TexKind, TextureData};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb {
    pub const EMPTY: Self = Self { min: Vec3::splat(f32::MAX), max: Vec3::splat(f32::MIN) };

    pub fn from_points(points: impl IntoIterator<Item = Vec3>) -> Self {
        let mut a = Self::EMPTY;
        for p in points {
            a.min = a.min.min(p);
            a.max = a.max.max(p);
        }
        a
    }
    pub fn is_empty(&self) -> bool {
        self.min.x > self.max.x
    }
    pub fn union(&self, o: &Self) -> Self {
        Self { min: self.min.min(o.min), max: self.max.max(o.max) }
    }
    pub fn center(&self) -> Vec3 {
        (self.min + self.max) * 0.5
    }
    pub fn half_extents(&self) -> Vec3 {
        (self.max - self.min) * 0.5
    }
    pub fn size(&self) -> Vec3 {
        self.max - self.min
    }
    /// Conservative world AABB of this box under an affine transform.
    pub fn transformed(&self, m: &Mat4) -> Self {
        if self.is_empty() {
            return *self;
        }
        let c = m.transform_point3(self.center());
        let e = self.half_extents();
        let ax = m.x_axis.truncate().abs() * e.x;
        let ay = m.y_axis.truncate().abs() * e.y;
        let az = m.z_axis.truncate().abs() * e.z;
        let r = ax + ay + az;
        Self { min: c - r, max: c + r }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AlphaMode {
    Opaque,
    Mask(f32),
    Blend,
}

#[derive(Debug, Clone, Copy)]
pub struct TexRef {
    pub texture: usize,
    /// KHR_texture_transform: offset.xy, scale.xy, rotation
    pub uv_offset: [f32; 2],
    pub uv_scale: [f32; 2],
    pub uv_rotation: f32,
}

impl TexRef {
    pub fn new(texture: usize) -> Self {
        Self { texture, uv_offset: [0.0; 2], uv_scale: [1.0; 2], uv_rotation: 0.0 }
    }
}

#[derive(Debug, Clone)]
pub struct MaterialData {
    pub name: String,
    pub base_color: [f32; 4],
    pub base_color_tex: Option<TexRef>,
    pub metallic: f32,
    pub roughness: f32,
    /// glTF convention: G = roughness, B = metallic.
    pub metallic_roughness_tex: Option<TexRef>,
    pub normal_tex: Option<TexRef>,
    pub normal_scale: f32,
    /// R channel.
    pub occlusion_tex: Option<TexRef>,
    pub occlusion_strength: f32,
    pub emissive: [f32; 3],
    pub emissive_tex: Option<TexRef>,
    pub alpha_mode: AlphaMode,
    pub double_sided: bool,
    /// Cel shading instead of PBR lighting.
    pub toon: Option<Toon>,
    /// Inverted-hull outline width in pixels at 1080p (0 = none, opaque materials only).
    pub outline_width: f32,
    pub outline_color: [f32; 3],
    /// rgb multiplies `outline_color`, alpha scales the width; sampled with the base UVs.
    pub outline_tex: Option<TexRef>,
    /// Baked lighting on the second UV set: colour = base × (mul + add) in gamma space,
    /// no dynamic light. Upload these as linear textures (raw gamma values).
    pub bake_mul_tex: Option<TexRef>,
    pub bake_add_tex: Option<TexRef>,
}

/// Cel shading: a lit band with a soft edge over a tinted shade, no specular.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Toon {
    /// Multiplier for the ambient-only side.
    pub shade: [f32; 3],
    /// N·L where the lit band is half on, and the half width of its edge.
    pub threshold: f32,
    pub softness: f32,
    /// Fresnel rim strength.
    pub rim: f32,
}

impl Default for Toon {
    fn default() -> Self {
        Self { shade: [0.75; 3], threshold: 0.0, softness: 0.05, rim: 0.0 }
    }
}

impl Default for MaterialData {
    fn default() -> Self {
        Self {
            name: "default".into(),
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
            toon: None,
            outline_width: 0.0,
            outline_color: [1.0; 3],
            outline_tex: None,
            bake_mul_tex: None,
            bake_add_tex: None,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct PrimitiveData {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    /// Second UV set (baked light maps); empty reads as zeros.
    pub uvs1: Vec<[f32; 2]>,
    /// Optional vertex paint in sRGB. Alpha stores ambient visibility. Missing
    /// entries default to white with full ambient light, preserving legacy meshes.
    pub tint_ao: Vec<[u8; 4]>,
    /// Empty when the primitive is not skinned.
    pub joints: Vec<[u16; 4]>,
    pub weights: Vec<[f32; 4]>,
    pub indices: Vec<u32>,
    pub material: Option<usize>,
    /// Simplified index lists (LOD1..n) over the same vertices; filled by `lod::generate_lods`.
    pub lods: Vec<crate::lod::LodLevel>,
}

impl PrimitiveData {
    pub fn aabb(&self) -> Aabb {
        Aabb::from_points(self.positions.iter().map(|p| Vec3::from(*p)))
    }
    pub fn is_skinned(&self) -> bool {
        !self.joints.is_empty() && self.joints.len() == self.positions.len()
    }

    /// Smooth vertex normals from triangle areas (used when a file has none).
    pub fn compute_normals(&mut self) {
        let mut n = vec![Vec3::ZERO; self.positions.len()];
        for t in self.indices.as_chunks::<3>().0 {
            let (a, b, c) = (t[0] as usize, t[1] as usize, t[2] as usize);
            let pa = Vec3::from(self.positions[a]);
            let fn_ = (Vec3::from(self.positions[b]) - pa).cross(Vec3::from(self.positions[c]) - pa);
            n[a] += fn_;
            n[b] += fn_;
            n[c] += fn_;
        }
        self.normals = n.into_iter().map(|v| v.normalize_or(Vec3::Y).to_array()).collect();
    }
}

#[derive(Debug, Clone, Default)]
pub struct MeshData {
    pub name: String,
    pub primitives: Vec<PrimitiveData>,
}

#[derive(Debug, Clone)]
pub struct NodeData {
    pub name: String,
    pub translation: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
    pub parent: Option<usize>,
    pub children: Vec<usize>,
    pub mesh: Option<usize>,
    pub skin: Option<usize>,
}

impl NodeData {
    pub fn local_matrix(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale, self.rotation, self.translation)
    }
}

#[derive(Debug, Clone)]
pub struct SkinData {
    pub name: String,
    pub joints: Vec<usize>,
    pub inverse_bind: Vec<Mat4>,
}

#[derive(Debug, Clone, Default)]
pub struct ModelData {
    pub name: String,
    pub meshes: Vec<MeshData>,
    pub materials: Vec<MaterialData>,
    pub textures: Vec<TextureData>,
    pub nodes: Vec<NodeData>,
    pub roots: Vec<usize>,
    pub skins: Vec<SkinData>,
    pub animations: Vec<AnimationClip>,
}

impl ModelData {
    /// Global (model-space) matrix of every node in the bind/rest pose.
    pub fn node_globals(&self) -> Vec<Mat4> {
        let mut out = vec![Mat4::IDENTITY; self.nodes.len()];
        let mut stack: Vec<(usize, Mat4)> = self.roots.iter().map(|&r| (r, Mat4::IDENTITY)).collect();
        while let Some((n, parent)) = stack.pop() {
            let g = parent * self.nodes[n].local_matrix();
            out[n] = g;
            for &c in &self.nodes[n].children {
                stack.push((c, g));
            }
        }
        out
    }

    /// Bounding box of all static geometry in model space (rest pose).
    pub fn bounds(&self) -> Aabb {
        let globals = self.node_globals();
        let mut b = Aabb::EMPTY;
        for (i, node) in self.nodes.iter().enumerate() {
            if let Some(m) = node.mesh {
                for p in &self.meshes[m].primitives {
                    // Skinned meshes are expressed in model space by their joints, not the node.
                    let mat = if node.skin.is_some() { Mat4::IDENTITY } else { globals[i] };
                    b = b.union(&p.aabb().transformed(&mat));
                }
            }
        }
        b
    }

    pub fn animation(&self, name: &str) -> Option<&AnimationClip> {
        self.animations.iter().find(|a| a.name == name)
    }

    pub fn triangle_count(&self) -> usize {
        self.meshes.iter().flat_map(|m| &m.primitives).map(|p| p.indices.len() / 3).sum()
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        Self::from_gltf_bytes(path, &bytes)
    }

    pub fn from_gltf_bytes(path: impl AsRef<Path>, bytes: &[u8]) -> Result<Self> {
        load_gltf(path.as_ref(), bytes)
    }
}

fn texref(info: &gltf::texture::Info, map: &HashMap<(usize, TexKind), usize>, kind: TexKind) -> Option<TexRef> {
    let img = info.texture().source().index();
    let texture = *map.get(&(img, kind))?;
    let mut r = TexRef::new(texture);
    if let Some(t) = info.texture_transform() {
        r.uv_offset = t.offset();
        r.uv_scale = t.scale();
        r.uv_rotation = t.rotation();
    }
    Some(r)
}

fn load_gltf(path: &Path, bytes: &[u8]) -> Result<ModelData> {
    let t0 = std::time::Instant::now();
    let gltf = gltf::Gltf::from_slice(bytes).with_context(|| format!("parsing {}", path.display()))?;
    let base = path.parent().unwrap_or(Path::new("."));
    let document = gltf.document;
    let buffers = gltf::import_buffers(&document, Some(base), gltf.blob).context("loading glTF buffers")?;

    // --- which images are needed in which colour space -----------------------------------
    let mut wanted: Vec<(usize, TexKind)> = Vec::new();
    let mut push = |img: usize, kind: TexKind| {
        if !wanted.contains(&(img, kind)) {
            wanted.push((img, kind));
        }
    };
    for m in document.materials() {
        let pbr = m.pbr_metallic_roughness();
        if let Some(t) = pbr.base_color_texture() {
            push(t.texture().source().index(), TexKind::Srgb);
        }
        if let Some(t) = pbr.metallic_roughness_texture() {
            push(t.texture().source().index(), TexKind::Linear);
        }
        if let Some(t) = m.normal_texture() {
            push(t.texture().source().index(), TexKind::Normal);
        }
        if let Some(t) = m.occlusion_texture() {
            push(t.texture().source().index(), TexKind::Linear);
        }
        if let Some(t) = m.emissive_texture() {
            push(t.texture().source().index(), TexKind::Srgb);
        }
    }

    // --- read raw image bytes, then decode + build mips in parallel ---------------------
    let images: Vec<gltf::Image> = document.images().collect();
    let raw: Vec<Result<(usize, TexKind, String, Vec<u8>)>> = wanted
        .iter()
        .map(|&(img, kind)| {
            let image = &images[img];
            let name = image.name().map(str::to_owned).unwrap_or_else(|| format!("image{img}"));
            let data = match image.source() {
                gltf::image::Source::View { view, .. } => {
                    let buf = &buffers[view.buffer().index()];
                    buf[view.offset()..view.offset() + view.length()].to_vec()
                }
                gltf::image::Source::Uri { uri, .. } => {
                    if uri.starts_with("data:") {
                        bail!("data: URIs for images are not supported ({name})");
                    }
                    let decoded = percent_decode(uri);
                    let p = base.join(&decoded);
                    std::fs::read(&p).with_context(|| format!("reading texture {}", p.display()))?
                }
            };
            Ok((img, kind, name, data))
        })
        .collect();
    let raw: Vec<_> = raw.into_iter().collect::<Result<_>>()?;
    let decoded: Vec<Result<((usize, TexKind), TextureData)>> = raw
        .into_par_iter()
        .map(|(img, kind, name, data)| Ok(((img, kind), TextureData::decode(&name, &data, kind)?)))
        .collect();
    let mut textures = Vec::new();
    let mut tex_map = HashMap::new();
    for r in decoded {
        let (key, tex) = r?;
        tex_map.insert(key, textures.len());
        textures.push(tex);
    }

    // --- materials ------------------------------------------------------------------------
    let materials = document
        .materials()
        .map(|m| {
            let pbr = m.pbr_metallic_roughness();
            let em_strength = m.emissive_strength().unwrap_or(1.0);
            let e = m.emissive_factor();
            MaterialData {
                name: m.name().unwrap_or("material").to_owned(),
                base_color: pbr.base_color_factor(),
                base_color_tex: pbr.base_color_texture().and_then(|t| texref(&t, &tex_map, TexKind::Srgb)),
                metallic: pbr.metallic_factor(),
                roughness: pbr.roughness_factor(),
                metallic_roughness_tex: pbr.metallic_roughness_texture().and_then(|t| texref(&t, &tex_map, TexKind::Linear)),
                normal_tex: m.normal_texture().and_then(|t| {
                    tex_map.get(&(t.texture().source().index(), TexKind::Normal)).map(|&i| TexRef::new(i))
                }),
                normal_scale: m.normal_texture().map(|t| t.scale()).unwrap_or(1.0),
                occlusion_tex: m.occlusion_texture().and_then(|t| {
                    tex_map.get(&(t.texture().source().index(), TexKind::Linear)).map(|&i| TexRef::new(i))
                }),
                occlusion_strength: m.occlusion_texture().map(|t| t.strength()).unwrap_or(1.0),
                emissive: [e[0] * em_strength, e[1] * em_strength, e[2] * em_strength],
                emissive_tex: m.emissive_texture().and_then(|t| texref(&t, &tex_map, TexKind::Srgb)),
                alpha_mode: match m.alpha_mode() {
                    gltf::material::AlphaMode::Opaque => AlphaMode::Opaque,
                    gltf::material::AlphaMode::Mask => AlphaMode::Mask(m.alpha_cutoff().unwrap_or(0.5)),
                    gltf::material::AlphaMode::Blend => AlphaMode::Blend,
                },
                double_sided: m.double_sided(),
                ..Default::default()
            }
        })
        .collect();

    // --- meshes ---------------------------------------------------------------------------
    let mut meshes = Vec::new();
    for mesh in document.meshes() {
        let mut out = MeshData { name: mesh.name().unwrap_or("mesh").to_owned(), primitives: Vec::new() };
        for prim in mesh.primitives() {
            if prim.mode() != gltf::mesh::Mode::Triangles {
                log::warn!("{}: skipping non-triangle primitive {:?}", path.display(), prim.mode());
                continue;
            }
            let reader = prim.reader(|b| Some(&buffers[b.index()]));
            let Some(pos) = reader.read_positions() else { continue };
            let mut p = PrimitiveData { positions: pos.collect(), material: prim.material().index(), ..Default::default() };
            let n = p.positions.len();
            p.indices = match reader.read_indices() {
                Some(i) => i.into_u32().collect(),
                None => (0..n as u32).collect(),
            };
            p.uvs = reader.read_tex_coords(0).map(|t| t.into_f32().collect()).unwrap_or_else(|| vec![[0.0; 2]; n]);
            p.uvs1 = reader.read_tex_coords(1).map(|t| t.into_f32().collect()).unwrap_or_default();
            match reader.read_normals() {
                Some(nr) => p.normals = nr.collect(),
                None => p.compute_normals(),
            }
            if let (Some(j), Some(w)) = (reader.read_joints(0), reader.read_weights(0)) {
                p.joints = j.into_u16().collect();
                p.weights = w
                    .into_f32()
                    .map(|w| {
                        let s = w[0] + w[1] + w[2] + w[3];
                        if s > 0.0 { [w[0] / s, w[1] / s, w[2] / s, w[3] / s] } else { [1.0, 0.0, 0.0, 0.0] }
                    })
                    .collect();
            }
            out.primitives.push(p);
        }
        meshes.push(out);
    }

    // --- node hierarchy -----------------------------------------------------------------
    let mut nodes: Vec<NodeData> = document
        .nodes()
        .map(|n| {
            let (t, r, s) = n.transform().decomposed();
            NodeData {
                name: n.name().unwrap_or("").to_owned(),
                translation: Vec3::from(t),
                rotation: Quat::from_array(r).normalize(),
                scale: Vec3::from(s),
                parent: None,
                children: n.children().map(|c| c.index()).collect(),
                mesh: n.mesh().map(|m| m.index()),
                skin: n.skin().map(|s| s.index()),
            }
        })
        .collect();
    for i in 0..nodes.len() {
        for c in nodes[i].children.clone() {
            nodes[c].parent = Some(i);
        }
    }
    let roots: Vec<usize> = match document.default_scene().or_else(|| document.scenes().next()) {
        Some(s) => s.nodes().map(|n| n.index()).collect(),
        None => (0..nodes.len()).filter(|&i| nodes[i].parent.is_none()).collect(),
    };

    let skins = document
        .skins()
        .map(|s| {
            let reader = s.reader(|b| Some(&buffers[b.index()]));
            let joints: Vec<usize> = s.joints().map(|j| j.index()).collect();
            let inverse_bind = match reader.read_inverse_bind_matrices() {
                Some(m) => m.map(|m| Mat4::from_cols_array_2d(&m)).collect(),
                None => vec![Mat4::IDENTITY; joints.len()],
            };
            SkinData { name: s.name().unwrap_or("skin").to_owned(), joints, inverse_bind }
        })
        .collect();

    let animations = document
        .animations()
        .enumerate()
        .map(|(ai, a)| {
            let mut channels = Vec::new();
            let mut duration = 0.0f32;
            for ch in a.channels() {
                let reader = ch.reader(|b| Some(&buffers[b.index()]));
                let Some(inputs) = reader.read_inputs() else { continue };
                let times: Vec<f32> = inputs.collect();
                let interp = match ch.sampler().interpolation() {
                    gltf::animation::Interpolation::Step => Interpolation::Step,
                    gltf::animation::Interpolation::Linear => Interpolation::Linear,
                    gltf::animation::Interpolation::CubicSpline => Interpolation::CubicSpline,
                };
                use gltf::animation::util::ReadOutputs;
                let values = match reader.read_outputs() {
                    Some(ReadOutputs::Translations(t)) => ChannelValues::Translation(t.map(Vec3::from).collect()),
                    Some(ReadOutputs::Rotations(r)) => {
                        ChannelValues::Rotation(r.into_f32().map(|q| Quat::from_array(q).normalize()).collect())
                    }
                    Some(ReadOutputs::Scales(s)) => ChannelValues::Scale(s.map(Vec3::from).collect()),
                    _ => continue,
                };
                if let Some(&last) = times.last() {
                    duration = duration.max(last);
                }
                let values = if interp == Interpolation::CubicSpline { values.cubic_keep_values() } else { values };
                channels.push(Channel { node: ch.target().node().index(), times, values, interpolation: interp });
            }
            AnimationClip { name: a.name().map(str::to_owned).unwrap_or_else(|| format!("anim{ai}")), duration, channels }
        })
        .collect();

    // Automatic LODs for dense static meshes (photogrammetry trees can exceed 3M triangles).
    let t_lod = std::time::Instant::now();
    meshes.par_iter_mut().for_each(|m| m.primitives.par_iter_mut().for_each(crate::lod::generate_lods));
    let lod_levels: usize = meshes.iter().flat_map(|m| &m.primitives).map(|p| p.lods.len()).sum();
    if lod_levels > 0 {
        log::debug!("{}: {} LOD levels in {:.0} ms", path.display(), lod_levels, t_lod.elapsed().as_secs_f64() * 1000.0);
    }

    let model = ModelData {
        name: path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(),
        meshes,
        materials,
        textures,
        nodes,
        roots,
        skins,
        animations,
    };
    log::info!(
        "loaded {} in {:.0} ms: {} meshes, {} tris, {} materials, {} textures ({:.1} MB), {} skins, {} anims",
        path.display(),
        t0.elapsed().as_secs_f64() * 1000.0,
        model.meshes.len(),
        model.triangle_count(),
        model.materials.len(),
        model.textures.len(),
        model.textures.iter().map(|t| t.byte_size()).sum::<usize>() as f64 / 1e6,
        model.skins.len(),
        model.animations.len()
    );
    Ok(model)
}

fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len()
            && let Ok(v) = u8::from_str_radix(&s[i + 1..i + 3], 16) {
                out.push(v);
                i += 3;
                continue;
            }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}
