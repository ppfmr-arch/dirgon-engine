//! Conservative occlusion against the actual triangular height field. The grid
//! spacing and elevation must match the opaque meshes submitted this frame.
use dirgon_assets::Aabb;
use glam::Vec3;

#[derive(Clone)]
pub struct HeightField {
    stride: usize,
    spacing: f32,
    samples: Vec<f32>,
}

impl HeightField {
    pub fn new(nx: usize, nz: usize, spacing: f32) -> Self {
        assert!(nx >= 2 && nz >= 2 && spacing > 0.);
        Self {
            stride: nx,
            spacing,
            samples: vec![f32::NAN; nx * nz],
        }
    }

    pub fn set(&mut self, x: usize, z: usize, h: f32) {
        self.samples[z * self.stride + x] = h;
    }

    // wind.wgsl bounds for flex and rain in [0,1]. A branch moves at
    // most 0.026 * height * 1.37 + 0.251 metres on either horizontal
    // axis. Grass displacement is bounded by 0.23 * vertical scale.
    pub(super) fn occludes(
        &self,
        eye: Vec3,
        mut bounds: Aabb,
        model: &glam::Mat4,
        wind: Option<f32>,
        rain: f32,
    ) -> bool {
        if let Some(flex) = wind {
            if flex > 1. || !(0.0..=1.0).contains(&rain) {
                return false;
            }
            let height = (bounds.max.y - model.w_axis.y).max(0.);
            let pad =
                Vec3::splat((height * 0.04 + 0.3).max(0.26 * model.y_axis.truncate().length()));
            bounds.min -= pad;
            bounds.max += pad;
        }
        self.hidden(eye, &bounds)
    }

    // Project the entire AABB onto successive vertical grid lines. On a line
    // the surface interpolates between adjacent samples. If every ray goes
    // from above to below, it must meet a front-facing terrain triangle.
    fn hidden(&self, eye: Vec3, b: &Aabb) -> bool {
        let delta = b.center() - eye;
        let axis = if delta.x.abs() > delta.z.abs() { 0 } else { 2 };
        let across = 2 - axis;
        let sign = delta[axis].signum();
        let half = b.half_extents()[axis];
        let near = delta[axis].abs() - half;
        if near < 38. {
            return false;
        }
        let inv_near = near.recip();
        let inv_far = (near + 2. * half).recip();
        let a = (b.min[across] - eye[across]) / self.spacing;
        let c = (b.max[across] - eye[across]) / self.spacing;
        let left = (a * inv_near).min(a * inv_far);
        let right = (c * inv_near).max(c * inv_far);
        let low = b.min.y - eye.y;
        let high = b.max.y - eye.y;
        let bottom = (low * inv_near).min(low * inv_far);
        let top = (high * inv_near).max(high * inv_far);
        let center = eye[across] / self.spacing;
        let nz = self.samples.len() / self.stride;
        let (end, width, step, pitch) = if axis == 0 {
            (self.stride, nz, self.stride, 1)
        } else {
            (nz, self.stride, 1, self.stride)
        };
        let mut above = false;
        for range in [6., 16., 32., 64., 112., 192., 320., 512., 768.] {
            let plane = ((eye[axis] + range * sign) / self.spacing).round();
            let dist = (plane * self.spacing - eye[axis]) * sign;
            if dist >= near - 0.5 {
                break;
            }
            if dist < 3. || plane < 1. || plane >= (end - 1) as f32 {
                continue;
            }
            let from = (center + left * dist - 0.1).floor();
            let to = (center + right * dist + 0.1).ceil();
            if from < 1. || to >= (width - 1) as f32 {
                continue;
            }
            let offset = plane as usize * pitch;
            let mut heights =
                (from as usize..=to as usize).map(|i| self.samples[offset + i * step]);
            if !above {
                above = heights.all(|h| h < eye.y + bottom * dist - 0.25);
            } else if heights.all(|h| h > eye.y + top * dist + 0.25) {
                return true;
            }
        }
        false
    }
}

#[test]
fn ridge_must_cover_every_ray_and_be_in_front() {
    let mut h = HeightField::new(96, 96, 2.);
    let eye = Vec3::new(10., 5., 80.);
    let target = Aabb {
        min: Vec3::new(90., 2., 74.),
        max: Vec3::new(95., 8., 86.),
    };
    for z in 0..96 {
        for x in 0..96 {
            h.set(x, z, if x > 50 { 30. } else { 0. });
        }
    }
    assert!(!h.hidden(eye, &target));
    for z in 0..96 {
        h.set(21, z, 12.);
    }
    assert!(h.hidden(eye, &target));
    assert!(!h.occludes(eye, target, &glam::Mat4::IDENTITY, Some(2.), 1.));
    assert!(!h.occludes(eye, target, &glam::Mat4::IDENTITY, Some(1.), 2.));
    assert!(!h.hidden(eye - Vec3::Y * 10., &target));
    assert!(!h.hidden(eye + Vec3::Y * 25., &target));
    h.set(21, 41, 0.);
    assert!(!h.hidden(eye, &target));
}

#[test]
fn reverse_z_ridge_keeps_objects_on_the_near_side_and_outside_the_map() {
    let mut h = HeightField::new(65, 100, 2.);
    let eye = Vec3::new(40., 6., 180.);
    let target = Aabb {
        min: Vec3::new(39., 3., 10.),
        max: Vec3::new(41., 6., 14.),
    };
    assert!(!h.hidden(eye, &target));
    for z in 0..100 {
        for x in 0..65 {
            h.set(x, z, if z == 58 { 16. } else { 0. });
        }
    }
    assert!(h.hidden(eye, &target));
    let moved = |v| Aabb {
        min: target.min + v,
        max: target.max + v,
    };
    assert!(!h.hidden(eye, &moved(Vec3::Z * 120.)));
    assert!(!h.hidden(eye, &moved(Vec3::X * 400.)));
    h.set(20, 58, 0.);
    assert!(!h.hidden(eye, &target));
}
