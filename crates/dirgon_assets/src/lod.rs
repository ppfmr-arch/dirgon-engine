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

/// Reorder opaque faces for the post-transform cache without changing vertex IDs or topology.
pub fn cache_order(p: &mut PrimitiveData) {
    p.indices = meshopt::optimize_vertex_cache(&p.indices, p.positions.len());
}

pub fn generate_lods(p: &mut PrimitiveData) {
    if p.indices.len() / 3 >= MIN_TRIANGLES_FOR_LOD {
        generate_instance_lods(p);
    }
}

/// Frequently instanced geometry warrants LODs even for a small source mesh.
pub fn generate_instance_lods(p: &mut PrimitiveData) {
    if p.indices.len() <= 36 || p.is_skinned() || !p.lods.is_empty() {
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


/// A rigid opaque depth pass only reads position. UV/normal/paint seams in
/// buildings otherwise force the GPU to transform the same corner up to six
/// times per cascade. Preserve the source mesh and lock all open borders,
/// including shared edges of neighbouring terrain chunks.
pub fn rigid_depth_levels(p: &PrimitiveData) -> Vec<LodLevel> {
    if p.indices.len() < 1536 || p.is_skinned() || !p.lods.is_empty()
        || p.uvs1.iter().any(|v| matches!(v[0], 1. | 2. | 3.)) {
        return Vec::new();
    }
    let Ok(adapter)=VertexDataAdapter::new(bytemuck::cast_slice(&p.positions),12,0)
        else{return Vec::new()};
    let mut src=meshopt::generate_shadow_indices(&p.indices,&adapter);
    let mut out=Vec::with_capacity(4);
    let mut cumulative=0.;
    let count=p.positions.len();
    for _ in 0..4 {
        let target=src.len()/9*3;
        let mut err=0.;
        let next=meshopt::simplify(&src,&adapter,target,0.85,
            SimplifyOptions::LockBorder | SimplifyOptions::ErrorAbsolute, Some(&mut err));
        if next.len()<12 || next.len()*5 >= src.len()*4 || !err.is_finite(){break;}
        cumulative+=err;
        let indices=meshopt::optimize_vertex_cache(&next,count);
        out.push(LodLevel{indices,error:cumulative});
        src=next;
        if src.len()<512 {break;}
    }
    out
}

#[test]
fn depth_indices_preserve_tile_edges_and_exclude_sway_and_skin(){
    let mut p=PrimitiveData::default();
    const N:u32=24;
    for z in 0..N {
        for x in 0..N {
            let i=p.positions.len() as u32;
            p.positions.push([x as f32,0.,z as f32]);
            if x>0 && z>0{p.indices.extend([i-N-1,i-1,i-N,i-N,i-1,i]);}
        }
    }
    let levels=rigid_depth_levels(&p);
    assert!(!levels.is_empty() && levels[0].indices.len()<p.indices.len()/2);
    for l in levels{
        for i in 0..N*N{
            if i/N==0||i/N==N-1||i%N==0||i%N==N-1{assert!(l.indices.contains(&i));}
        }
    }
    p.uvs1.push([1.,0.]);
    assert!(rigid_depth_levels(&p).is_empty());
    p.uvs1.clear();
    p.joints.resize(p.positions.len(),[0;4]);
    assert!(rigid_depth_levels(&p).is_empty());
}
