//! Frustum culling and cascaded-shadow-map fitting.

use dirgon_assets::Aabb;
use glam::{Mat4, Vec3, Vec4};

#[derive(Clone, Copy, Debug)]
pub struct Frustum {
    planes: [Vec4; 6],
}

impl Frustum {
    /// Works for both standard and reverse-Z (incl. infinite) projections.
    pub fn from_matrix(m: &Mat4) -> Self {
        let r0 = m.row(0);
        let r1 = m.row(1);
        let r2 = m.row(2);
        let r3 = m.row(3);
        let mut planes = [r3 + r0, r3 - r0, r3 + r1, r3 - r1, r2, r3 - r2];
        for p in &mut planes {
            let l = p.truncate().length();
            if l > 1e-8 {
                *p /= l;
            }
        }
        Self { planes }
    }

    pub fn intersects_aabb(&self, b: &Aabb) -> bool {
        for p in &self.planes {
            let n = p.truncate();
            if n.length_squared() < 1e-12 {
                continue;
            }
            let v = Vec3::new(
                if n.x >= 0.0 { b.max.x } else { b.min.x },
                if n.y >= 0.0 { b.max.y } else { b.min.y },
                if n.z >= 0.0 { b.max.z } else { b.min.z },
            );
            if n.dot(v) + p.w < 0.0 {
                return false;
            }
        }
        true
    }
}

pub struct Cascade {
    pub view_proj: Mat4,
    pub texel_world: f32,
    pub frustum: Frustum,
}

/// Fit stable (rotation-invariant, texel-snapped) orthographic cascades to camera frustum slices.
pub fn fit_cascades(
    inv_view: &Mat4,
    fov_y: f32,
    aspect: f32,
    near: f32,
    splits: [f32; 4],
    to_sun: Vec3,
    resolution: u32,
) -> Vec<Cascade> {
    let ty = (fov_y * 0.5).tan();
    let tx = ty * aspect;
    let mut out = Vec::with_capacity(4);
    let mut prev = near;
    for &far in &splits {
        // Bounding sphere of the slice in view space (centre on the view axis).
        let n = prev;
        let f = far;
        let k2 = tx * tx + ty * ty;
        // Optimal centre depth along -Z for a symmetric frustum slice.
        let zc = ((n + f) * 0.5 * (1.0 + k2)).min(f);
        let corner_f = Vec3::new(tx * f, ty * f, -f);
        let corner_n = Vec3::new(tx * n, ty * n, -n);
        let c_view = Vec3::new(0.0, 0.0, -zc);
        let radius = (corner_f - c_view).length().max((corner_n - c_view).length());
        let radius = (radius * 16.0).ceil() / 16.0;
        let center = inv_view.transform_point3(c_view);

        let up = if to_sun.y.abs() > 0.99 { Vec3::Z } else { Vec3::Y };
        let back = radius + 600.0;
        let light_view = glam::camera::rh::view::look_at_mat4(center + to_sun * back, center, up);
        let mut proj = glam::camera::rh::proj::directx::orthographic(-radius, radius, -radius, radius, 0.0, back + radius);
        // Snap to texels so the shadow does not shimmer as the camera moves.
        let vp = proj * light_view;
        let origin = vp * Vec4::new(0.0, 0.0, 0.0, 1.0);
        let half_res = resolution as f32 * 0.5;
        let o = origin.truncate().truncate() * half_res;
        let delta = (o.round() - o) / half_res;
        proj.w_axis.x += delta.x;
        proj.w_axis.y += delta.y;
        let view_proj = proj * light_view;
        out.push(Cascade { view_proj, texel_world: 2.0 * radius / resolution as f32, frustum: Frustum::from_matrix(&view_proj) });
        prev = far;
    }
    out
}
