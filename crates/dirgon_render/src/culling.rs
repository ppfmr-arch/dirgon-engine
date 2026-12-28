//! Frustum culling and cascaded-shadow-map fitting.

use dirgon_assets::Aabb;
use glam::{Mat4, Vec2, Vec3, Vec4};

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
            } else {
                *p = Vec4::ZERO;
            }
        }
        Self { planes }
    }

    pub(crate) fn intersects_sphere(&self, center: Vec3, radius: f32) -> bool {
        let p = center.extend(1.);
        self.planes.iter().all(|plane| plane.dot(p) >= -radius)
    }

    pub fn intersects_aabb(&self, b: &Aabb) -> bool {
        intersects_planes(&self.planes, b)
    }
}

#[inline]
fn intersects_planes(planes: &[Vec4], b: &Aabb) -> bool {
    let lo = b.min.extend(1.0);
    let hi = b.max.extend(1.0);
    planes.iter().all(|&p| p.dot(Vec4::select(p.cmpge(Vec4::ZERO), hi, lo)) >= 0.0)
}

// The receiver blends into the next cascade over the final 10% of each slice.
pub(crate) const CASCADE_BLEND_START: f32 = 0.9;

pub struct Cascade {
    pub view_proj: Mat4,
    pub texel_world: f32,
    pub frustum: Frustum,
    // At most m retained faces and m*(6-m) silhouette planes.
    caster_planes: [Vec4; 12],
    caster_count: usize,
}

impl Cascade {
    #[inline]
    pub(crate) fn intersects_caster(&self, bounds: &Aabb) -> bool {
        self.frustum.intersects_aabb(bounds)
            && intersects_planes(&self.caster_planes[..self.caster_count], bounds)
    }

    /// Only the projection of the camera slice can receive shadows. Keep the full
    /// light-space depth range so off-screen objects can still cast into the slice.
    pub(crate) fn restrict_to_slice(
        &mut self,
        inv_view: &Mat4,
        slope: Vec2,
        near: f32,
        far: f32,
        resolution: u32,
    ) -> ([u32; 4], f32) {
        let to_light = self.view_proj * *inv_view;
        let size = resolution as f32;
        let mut lo = Vec2::splat(size);
        let mut hi = Vec2::ZERO;
        for z in [near, far] {
            for x in [-slope.x, slope.x] {
                for y in [-slope.y, slope.y] {
                    let p = to_light.transform_point3(Vec3::new(x, y, -1.0) * z);
                    let uv = p.truncate() * Vec2::new(0.5, -0.5) + 0.5;
                    lo = lo.min(uv * size);
                    hi = hi.max(uv * size);
                }
            }
        }
        // Include normal bias, rotated PCF taps and bilinear filtering.
        // The edge of the texture can truncate the intended reuse margin.
        let pad = (lo.min(Vec2::splat(size) - hi).min_element() - 6.).clamp(0., REUSE_PAD);
        let margin = 6. + REUSE_PAD;
        let lo = (lo.floor() - margin).max(Vec2::ZERO);
        let hi = (hi.ceil() + margin).min(Vec2::splat(size));
        let trims = [lo.x, size - hi.x, size - hi.y, lo.y];
        for (plane, trim) in self.frustum.planes.iter_mut().zip(trims) {
            plane.w -= trim * self.texel_world;
        }
        // Extrude the camera slice towards the sun. Keep its back faces and
        // combine adjacent opposite-facing planes to cancel the sun component.
        let forward = -inv_view.z_axis.truncate();
        let right = inv_view.x_axis.truncate();
        let up = inv_view.y_axis.truncate();
        let faces = [
            forward.extend(-near), (-forward).extend(far),
            (forward * slope.x + right).extend(0.), (forward * slope.x - right).extend(0.),
            (forward * slope.y + up).extend(0.), (forward * slope.y - up).extend(0.),
        ];
        let sun = self.frustum.planes[5].truncate();
        let along = faces.map(|p| p.truncate().dot(sun));
        self.caster_count = 0;
        let mut add = |p: Vec4| {
            let len = p.truncate().length();
            if len < 1e-5 { return; }
            let mut plane = p / len;
            // Allow for the filter footprint and displacement of wind-blown crowns.
            plane.w += margin * self.texel_world + 1.5 - plane.truncate().dot(inv_view.w_axis.truncate());
            self.caster_planes[self.caster_count] = plane;
            self.caster_count += 1;
        };
        for (i, &a) in faces.iter().enumerate() {
            if along[i] < 0. { continue; }
            add(a);
            for (j, &b) in faces.iter().enumerate() {
                if i / 2 != j / 2 && along[i] > 0. && along[j] < 0. {
                    add(b * along[i] - a * along[j]);
                }
            }
        }
        let rect = [lo.x as u32, lo.y as u32, (hi.x - lo.x) as u32, (hi.y - lo.y) as u32];
        (rect, pad * self.texel_world)
    }
}

const REUSE_PAD: f32 = 56.;

// Reuse a depth layer only with the projection and coverage it was drawn with.
#[derive(Clone, Copy)]
pub(crate) struct ShadowFrame {
    pub time: f32,
    pub camera: Mat4,
    pub slope: Vec2,
    pub sun: Vec3,
    pub near: f32,
    pub far: f32,
    pub matrix: Mat4,
    pub texel: f32,
    pub coverage: f32,
}

impl ShadowFrame {
    pub fn reuse(&self, last: &Self, i: usize, due: bool) -> bool {
        let dt = self.time - last.time;
        // A distant or smaller cascade covers more metres per texel. Allow
        // about half a texel of ambient motion at 1 m/s before refreshing.
        // Preserve the near layer's cadence for the player's moving shadow.
        let budget = (0.5 * last.texel).clamp(
            [0.007, 0.014, 0.024, 0.036][i],
            [0.007, 0.042, 0.089, 0.148][i],
        );
        if dt <= 0. || dt >= budget || (due && dt >= 0.7 * budget)
            || self.sun != last.sun || self.far != last.far || self.near != last.near {
            return false;
        }
        // Bound displacement since the last actual render, including the far corners.
        let d = self.camera - last.camera;
        let turn = d.z_axis.length()
            + (self.camera.x_axis * self.slope.x - last.camera.x_axis * last.slope.x).length()
            + (self.camera.y_axis * self.slope.y - last.camera.y_axis * last.slope.y).length();
        d.w_axis.length() + turn * self.far < last.coverage
    }
}

#[test]
fn shadow_reuse_checks_age_coverage_and_projection_of_the_stored_layer() {
    let a = ShadowFrame {
        time: 0., camera: Mat4::IDENTITY, slope: Vec2::ONE, sun: Vec3::Y,
        near: 0.1, far: 71., matrix: Mat4::IDENTITY, texel: 0.04, coverage: 2.24,
    };
    let mut b = ShadowFrame { time: 0.007, ..a };
    assert!(!b.reuse(&a, 0, false));
    assert!(b.reuse(&a, 1, false));
    b.camera = Mat4::from_rotation_y(0.1);
    assert!(!b.reuse(&a, 1, false));
    b.camera = Mat4::from_translation(Vec3::X * 3.);
    assert!(!b.reuse(&a, 1, false));
    b.camera = a.camera;
    b.slope.y = 0.999;
    assert!(b.reuse(&a, 1, false));
    assert!(!b.reuse(&ShadowFrame { coverage: 0.05, ..a }, 1, false));
    b.slope.y = 0.8;
    assert!(!b.reuse(&a, 1, false));
    b.slope = a.slope;
    b.time = 0.014;
    assert!(!b.reuse(&ShadowFrame { texel: 0.012, ..a }, 1, false));
    assert!(b.reuse(&a, 1, false));
    assert!(!b.reuse(&a, 1, true));
    assert!(b.reuse(&a, 2, false));
    b.time = 0.037;
    assert!(!b.reuse(&a, 3, false));
    let far = ShadowFrame { texel: 0.6, ..a };
    assert!(b.reuse(&far, 3, false));
    b.sun = Vec3::X;
    assert!(!b.reuse(&far, 3, false));
    b.sun = a.sun;
    b.time = 0.149;
    assert!(!b.reuse(&far, 3, false));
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
        out.push(Cascade {
            view_proj, texel_world: 2.0 * radius / resolution as f32, frustum: Frustum::from_matrix(&view_proj),
            caster_planes: [Vec4::ZERO; 12], caster_count: 0,
        });
        prev = far * CASCADE_BLEND_START;
    }
    out
}

#[test]
fn lights_reaching_the_edge_survive_culling() {
    let m = crate::Camera::look_at(Vec3::ZERO, Vec3::NEG_Z, std::f32::consts::FRAC_PI_2).projection(1.);
    let view = Frustum::from_matrix(&m);
    let edge = Vec3::new(6., 0., -5.);
    assert!(view.intersects_sphere(edge, 1.));
    assert!(!view.intersects_sphere(edge, 0.6));
    assert!(!view.intersects_sphere(Vec3::Z, 0.8));
    assert!(view.intersects_sphere(Vec3::NEG_Z * 2000., 0.1));
}

#[test]
fn shadow_overlap_fits_both_maps_on_a_narrow_camera() {
    let splits = [21., 71., 213., 685.];
    let sun = Vec3::new(-0.91, 0.54, 0.4).normalize();
    let mut maps = fit_cascades(&Mat4::IDENTITY, 0.52, 1.4, 0.1, splits, sun, 4096);
    let slope = Vec2::new(1.4, 1.) * (0.26_f32).tan();
    for i in 1..maps.len() {
        let z = splits[i - 1] * CASCADE_BLEND_START;
        let c = &mut maps[i];
        let ([x, y, w, h], _) = c.restrict_to_slice(&Mat4::IDENTITY, slope, z, splits[i], 4096);
        for sx in [-slope.x, slope.x] {
            for sy in [-slope.y, slope.y] {
                let p = c.view_proj.transform_point3(Vec3::new(sx, sy, -1.) * z);
                let pixel = (p.truncate() * Vec2::new(1., -1.) + 1.) * 2048.;
                assert!((x..x + w).contains(&(pixel.x as u32)));
                assert!((y..y + h).contains(&(pixel.y as u32)));
            }
        }
    }
}

#[test]
fn caster_volume_preserves_offscreen_shadows_but_rejects_empty_corners() {
    let inv = Mat4::from_translation(Vec3::new(600., 8., 350.)) * Mat4::from_rotation_y(0.31);
    let mut maps = fit_cascades(&inv, std::f32::consts::FRAC_PI_2, 1., 0.1, [20., 70., 200., 700.], Vec3::Y, 4096);
    let c = &mut maps[0];
    let point = |x, y| Aabb::from_points([inv.transform_point3(Vec3::new(x, y, -5.))]);
    let unused = point(11., 80.);
    assert!(c.intersects_caster(&unused));
    c.restrict_to_slice(&inv, Vec2::ONE, 0.1, 20., 4096);
    assert!(c.frustum.intersects_aabb(&unused));
    assert!(!c.intersects_caster(&unused));
    assert!(!c.intersects_caster(&point(0., -15.)));
    assert!(c.intersects_caster(&point(5., 80.)));
}

#[test]
fn shadow_crop_keeps_offscreen_casters_and_rejects_unused_texels() {
    let view = Mat4::IDENTITY;
    let fov = 1.0;
    let aspect = 16.0 / 9.0;
    let mut cascades = fit_cascades(&view, fov, aspect, 0.1, [20., 70., 200., 700.], Vec3::Y, 4096);
    let c = &mut cascades[0];
    let slope = Vec2::new(aspect, 1.) * (fov * 0.5).tan();
    let behind = Aabb::from_points([Vec3::Z * 2.]);
    assert!(c.frustum.intersects_aabb(&behind));
    let ([x, y, w, h], _) = c.restrict_to_slice(&view, slope, 0.1, 20., 4096);
    assert!(x + w <= 4096 && y + h <= 4096 && w * h < 4096 * 4096);
    assert!(!c.frustum.intersects_aabb(&behind));
    for z in [0.1, 20.] {
        for side in [-1., 1.] {
            let caster = Vec3::new(side * slope.x * z, 100., -z);
            assert!(c.frustum.intersects_aabb(&Aabb::from_points([caster])));
            let p = c.view_proj.transform_point3(caster);
            let pixel = (p.truncate() * Vec2::new(1., -1.) + 1.) * 2048.;
            assert!((x..x + w).contains(&(pixel.x as u32)));
            assert!((y..y + h).contains(&(pixel.y as u32)));
        }
    }
}
