//! Scene-local uploads. Material and model references are checked before any slot is returned.
use super::{MaterialDesc, MaterialId, Renderer, TextureId, TrackedResources};
use anyhow::{Result, ensure};
use std::collections::HashSet;

/// The owner of one group of uploads. Remove draws and UI commands using its ids
/// before calling [`Renderer::release_uploads`]. Ids may be reused after release.
#[derive(Debug)]
#[must_use]
pub struct UploadGroup {
    device: wgpu::Device,
    pub(super) geometry: TrackedResources,
    pub(super) textures: Vec<TextureId>,
    pub(super) materials: Vec<MaterialId>,
}

fn references(d: &MaterialDesc, textures: &HashSet<TextureId>) -> bool {
    [
        d.base_color_tex,
        d.metallic_roughness_tex,
        d.normal_tex,
        d.occlusion_tex,
        d.emissive_tex,
        d.outline_tex,
        d.bake_mul_tex,
        d.bake_add_tex,
    ]
    .into_iter()
    .flatten()
    .any(|id| textures.contains(&id))
}

impl Renderer {
    /// Track all texture, material, mesh and model allocations made by the closure,
    /// including implicit ones in model imports. Rolls back if the upload fails.
    pub fn upload_group<T>(
        &mut self,
        upload: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<(T, UploadGroup)> {
        ensure!(
            self.tracking.is_none() && self.res.group.is_none(),
            "nested resource tracking"
        );
        self.res.group = Some(UploadGroup {
            device: self.device.clone(),
            geometry: TrackedResources::default(),
            textures: Vec::new(),
            materials: Vec::new(),
        });
        let result = upload(self);
        let mut group = self.res.group.take().expect("active upload group");
        match result {
            Ok(value) => Ok((value, group)),
            Err(e) => {
                self.release_uploads(&mut group)?;
                Err(e)
            }
        }
    }

    /// Release the whole group or keep it intact if other models or materials
    /// still reference it. The handle is emptied on success and can be released again.
    pub fn release_uploads(&mut self, group: &mut UploadGroup) -> Result<()> {
        ensure!(group.device == self.device, "different renderer");
        let models: HashSet<_> = group.geometry.models.iter().copied().collect();
        let meshes: HashSet<_> = group.geometry.meshes.iter().copied().collect();
        let materials: HashSet<_> = group.materials.iter().copied().collect();
        let textures: HashSet<_> = group.textures.iter().copied().collect();
        if !meshes.is_empty() || !materials.is_empty() {
            for (i, m) in self.res.models.iter().enumerate() {
                if !models.contains(&super::ModelId(i as u32)) {
                    ensure!(
                        !m.parts
                            .iter()
                            .any(|p| meshes.contains(&p.mesh) || materials.contains(&p.material)),
                        "model {i} still uses an uploaded mesh or material"
                    );
                }
            }
        }
        if !textures.is_empty() {
            for (i, d) in self.res.descs.iter().enumerate() {
                ensure!(
                    materials.contains(&MaterialId(i as u32)) || !references(d, &textures),
                    "material {i} still uses an uploaded texture"
                );
            }
        }
        self.free_group(&std::mem::take(&mut group.geometry));
        let r = &mut self.res;
        for id in group.materials.drain(..) {
            r.materials[id.0 as usize] = r.materials[r.default_material.0 as usize].clone();
            r.descs[id.0 as usize] = r.descs[r.default_material.0 as usize].clone();
            r.free_materials.push(id.0);
        }
        for id in group.textures.drain(..) {
            self.ui.forget_texture(id);
            let slot = id.0 as usize;
            r.texture_bytes -= r.textures[slot].bytes;
            let mut empty = r.textures[r.white_srgb.0 as usize].clone();
            empty.bytes = 0;
            r.textures[slot] = empty;
            r.free_textures.push(id.0);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auxiliary_maps_keep_shared_textures_alive() {
        let t = TextureId(13);
        let textures = HashSet::from([t]);
        let mut d = MaterialDesc::default();
        assert!(!references(&d, &textures));
        d.outline_tex = Some(t);
        assert!(references(&d, &textures));
        d.outline_tex = None;
        d.bake_add_tex = Some(t);
        assert!(references(&d, &textures));
    }
}
