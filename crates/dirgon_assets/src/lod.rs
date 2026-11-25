//! Automatic level-of-detail generation (meshoptimizer). LOD levels share the vertex buffer
//! of LOD0 and only differ in their index lists; each carries its geometric error in model
//! units so the renderer can pick a level by projected screen-space error.

use meshopt::{SimplifyOptions, VertexDataAdapter};

use crate::model::PrimitiveData;

#[derive(Clone, Debug)]
pub struct LodLevel {
    pub indices: Vec<u32>,
    /// Maximum deviation from LOD0 in model-space units.
    pub error: f32,
}

/// Primitives below this triangle count keep only LOD0.
pub const MIN_TRIANGLES_FOR_LOD: usize = 1500;

pub fn generate_lods(p: &mut PrimitiveData) {
    let tris = p.indices.len() / 3;
    if tris < MIN_TRIANGLES_FOR_LOD || p.is_skinned() || !p.lods.is_empty() {
        return;
    }
    let bytes: &[u8] = bytemuck::cast_slice(&p.positions);
    let Ok(adapter) = VertexDataAdapter::new(bytes, 12, 0) else { return };
    let scale = meshopt::simplify_scale(&adapter);
    let mut src = p.indices.clone();
    let mut acc_error = 0.0f32;
    for _ in 0..6 {
        let target = (src.len() / 3 * 2 / 5 * 3).max(36); // keep ~40% per step
        let mut err = 0.0f32;
        let mut out = meshopt::simplify(&src, &adapter, target, 1.0, SimplifyOptions::Prune, Some(&mut err));
        if out.len() as f32 > src.len() as f32 * 0.7 {
            // Disconnected geometry (leaf cards, cables): fall back to the sloppy clusterer.
            let mut e2 = 0.0f32;
            let sloppy = meshopt::simplify_sloppy(&src, &adapter, target, 1.0, Some(&mut e2));
            if !sloppy.is_empty() && sloppy.len() < out.len() {
                out = sloppy;
                err = e2;
            }
        }
        if out.len() < 3 || out.len() as f32 > src.len() as f32 * 0.8 {
            break;
        }
        acc_error += err * scale;
        let out = meshopt::optimize_vertex_cache(&out, p.positions.len());
        p.lods.push(LodLevel { indices: out.clone(), error: acc_error });
        src = out;
        if src.len() / 3 < 300 {
            break;
        }
    }
}
