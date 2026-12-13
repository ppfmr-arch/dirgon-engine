//! Procedural geometry helpers (roads, kerbs, slabs, and parametric solids: cylinders,
//! spheres, capsules, tori, rounded boxes, lathes and extrusions). Flat pieces use world-space
//! planar UVs so tiling PBR textures keep a constant texel density regardless of the piece size.
//! Pieces can be combined with [`MeshBuilder::append`] under an arbitrary transform.

use std::f32::consts::{FRAC_PI_4, TAU};

use glam::{Mat3, Mat4, Vec2, Vec3};

use crate::model::PrimitiveData;

#[derive(Default)]
pub struct MeshBuilder {
    pub prim: PrimitiveData,
}

impl MeshBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Add one vertex; returns its index for [`MeshBuilder::tri`].
    pub fn vertex(&mut self, p: Vec3, n: Vec3, uv: Vec2) -> u32 {
        self.vert(p, n, uv)
    }

    /// Counter-clockwise triangle of existing vertices.
    pub fn tri(&mut self, a: u32, b: u32, c: u32) {
        self.prim.indices.extend_from_slice(&[a, b, c]);
    }

    fn vert(&mut self, p: Vec3, n: Vec3, uv: Vec2) -> u32 {
        let i = self.prim.positions.len() as u32;
        self.prim.positions.push(p.to_array());
        self.prim.normals.push(n.to_array());
        self.prim.uvs.push(uv.to_array());
        i
    }

    /// Counter-clockwise quad (seen from the side the normal points to).
    pub fn quad(&mut self, p: [Vec3; 4], n: Vec3, uv: [Vec2; 4]) {
        let a = self.vert(p[0], n, uv[0]);
        let b = self.vert(p[1], n, uv[1]);
        let c = self.vert(p[2], n, uv[2]);
        let d = self.vert(p[3], n, uv[3]);
        self.prim.indices.extend_from_slice(&[a, b, c, a, c, d]);
    }

    /// Horizontal rectangle facing +Y. `tile` = metres per texture repeat. `rot90` swaps U/V.
    pub fn plane_xz(&mut self, min: Vec2, max: Vec2, y: f32, tile: f32, rot90: bool) {
        let uv = |x: f32, z: f32| if rot90 { Vec2::new(z / tile, x / tile) } else { Vec2::new(x / tile, z / tile) };
        self.quad(
            [
                Vec3::new(min.x, y, max.y),
                Vec3::new(max.x, y, max.y),
                Vec3::new(max.x, y, min.y),
                Vec3::new(min.x, y, min.y),
            ],
            Vec3::Y,
            [uv(min.x, max.y), uv(max.x, max.y), uv(max.x, min.y), uv(min.x, min.y)],
        );
    }

    /// Axis-aligned box with world-planar UVs on every face. `skip_bottom` drops the -Y face.
    pub fn cuboid(&mut self, min: Vec3, max: Vec3, tile: f32, skip_bottom: bool) {
        let t = |v: f32| v / tile;
        let (x0, y0, z0, x1, y1, z1) = (min.x, min.y, min.z, max.x, max.y, max.z);
        // +Y
        self.quad(
            [Vec3::new(x0, y1, z1), Vec3::new(x1, y1, z1), Vec3::new(x1, y1, z0), Vec3::new(x0, y1, z0)],
            Vec3::Y,
            [Vec2::new(t(x0), t(z1)), Vec2::new(t(x1), t(z1)), Vec2::new(t(x1), t(z0)), Vec2::new(t(x0), t(z0))],
        );
        if !skip_bottom {
            self.quad(
                [Vec3::new(x0, y0, z0), Vec3::new(x1, y0, z0), Vec3::new(x1, y0, z1), Vec3::new(x0, y0, z1)],
                -Vec3::Y,
                [Vec2::new(t(x0), t(z0)), Vec2::new(t(x1), t(z0)), Vec2::new(t(x1), t(z1)), Vec2::new(t(x0), t(z1))],
            );
        }
        // +Z
        self.quad(
            [Vec3::new(x0, y0, z1), Vec3::new(x1, y0, z1), Vec3::new(x1, y1, z1), Vec3::new(x0, y1, z1)],
            Vec3::Z,
            [Vec2::new(t(x0), -t(y0)), Vec2::new(t(x1), -t(y0)), Vec2::new(t(x1), -t(y1)), Vec2::new(t(x0), -t(y1))],
        );
        // -Z
        self.quad(
            [Vec3::new(x1, y0, z0), Vec3::new(x0, y0, z0), Vec3::new(x0, y1, z0), Vec3::new(x1, y1, z0)],
            -Vec3::Z,
            [Vec2::new(-t(x1), -t(y0)), Vec2::new(-t(x0), -t(y0)), Vec2::new(-t(x0), -t(y1)), Vec2::new(-t(x1), -t(y1))],
        );
        // +X
        self.quad(
            [Vec3::new(x1, y0, z1), Vec3::new(x1, y0, z0), Vec3::new(x1, y1, z0), Vec3::new(x1, y1, z1)],
            Vec3::X,
            [Vec2::new(-t(z1), -t(y0)), Vec2::new(-t(z0), -t(y0)), Vec2::new(-t(z0), -t(y1)), Vec2::new(-t(z1), -t(y1))],
        );
        // -X
        self.quad(
            [Vec3::new(x0, y0, z0), Vec3::new(x0, y0, z1), Vec3::new(x0, y1, z1), Vec3::new(x0, y1, z0)],
            -Vec3::X,
            [Vec2::new(t(z0), -t(y0)), Vec2::new(t(z1), -t(y0)), Vec2::new(t(z1), -t(y1)), Vec2::new(t(z0), -t(y1))],
        );
    }

    pub fn is_empty(&self) -> bool {
        self.prim.indices.is_empty()
    }

    /// Append another primitive transformed by `m` (normals use the inverse-transpose; a
    /// mirroring transform flips the winding so faces stay outward).
    pub fn append(&mut self, other: &PrimitiveData, m: Mat4) {
        let base = self.prim.positions.len() as u32;
        let nm = Mat3::from_mat4(m).inverse().transpose();
        let flip = Mat3::from_mat4(m).determinant() < 0.0;
        if !other.tint_ao.is_empty() || !self.prim.tint_ao.is_empty(){
            self.prim.tint_ao.resize(base as usize,[255;4]);
            self.prim.tint_ao.extend_from_slice(&other.tint_ao);
            self.prim.tint_ao.resize(base as usize+other.positions.len(),[255;4]);
        }
        for (i, p) in other.positions.iter().enumerate() {
            self.prim.positions.push(m.transform_point3(Vec3::from(*p)).to_array());
            let n = other.normals.get(i).map(|n| (nm * Vec3::from(*n)).normalize_or(Vec3::Y)).unwrap_or(Vec3::Y);
            self.prim.normals.push(n.to_array());
            self.prim.uvs.push(other.uvs.get(i).copied().unwrap_or([0.0; 2]));
        }
        for t in other.indices.as_chunks::<3>().0 {
            if flip {
                self.prim.indices.extend_from_slice(&[base + t[0], base + t[2], base + t[1]]);
            } else {
                self.prim.indices.extend_from_slice(&[base + t[0], base + t[1], base + t[2]]);
            }
        }
    }

    /// Append the builder's own shape generated by `f` under transform `m`.
    pub fn with(&mut self, m: Mat4, f: impl FnOnce(&mut MeshBuilder)) {
        let mut b = MeshBuilder::new();
        f(&mut b);
        self.append(&b.prim, m);
    }

    /// Box centred at the origin with half extents `half` (UVs in metres / `tile`).
    pub fn centered_box(&mut self, half: Vec3, tile: f32) {
        self.cuboid(-half, half, tile, false);
    }

    /// Cylinder / truncated cone along +Y from y = 0 to `height`.
    pub fn cylinder(&mut self, r_bottom: f32, r_top: f32, height: f32, segments: u32, caps: bool) {
        let seg = segments.max(3);
        let slope = (r_bottom - r_top) / height.max(1e-6);
        let base = self.prim.positions.len() as u32;
        for i in 0..=seg {
            let a = i as f32 / seg as f32 * TAU;
            let (s, c) = a.sin_cos();
            let n = Vec3::new(c, slope, s).normalize();
            let u = i as f32 / seg as f32;
            self.vert(Vec3::new(c * r_bottom, 0.0, s * r_bottom), n, Vec2::new(u, 1.0));
            self.vert(Vec3::new(c * r_top, height, s * r_top), n, Vec2::new(u, 0.0));
        }
        for i in 0..seg {
            let (a, b, c, d) = (base + i * 2, base + i * 2 + 1, base + i * 2 + 2, base + i * 2 + 3);
            self.prim.indices.extend_from_slice(&[a, b, d, a, d, c]);
        }
        if caps {
            for (y, r, n) in [(0.0, r_bottom, -Vec3::Y), (height, r_top, Vec3::Y)] {
                if r <= 0.0 {
                    continue;
                }
                let center = self.vert(Vec3::new(0.0, y, 0.0), n, Vec2::splat(0.5));
                let ring = self.prim.positions.len() as u32;
                for i in 0..=seg {
                    let a = i as f32 / seg as f32 * TAU;
                    let (s, c) = a.sin_cos();
                    self.vert(Vec3::new(c * r, y, s * r), n, Vec2::new(0.5 + c * 0.5, 0.5 + s * 0.5));
                }
                for i in 0..seg {
                    if n.y > 0.0 {
                        self.prim.indices.extend_from_slice(&[center, ring + i + 1, ring + i]);
                    } else {
                        self.prim.indices.extend_from_slice(&[center, ring + i, ring + i + 1]);
                    }
                }
            }
        }
    }

    /// Cylinder between two points (useful for pipes, barrels, limbs).
    pub fn cylinder_between(&mut self, a: Vec3, b: Vec3, r_a: f32, r_b: f32, segments: u32, caps: bool) {
        let d = b - a;
        let len = d.length();
        if len < 1e-6 {
            return;
        }
        let rot = glam::Quat::from_rotation_arc(Vec3::Y, d / len);
        self.with(Mat4::from_rotation_translation(rot, a), |m| m.cylinder(r_a, r_b, len, segments, caps));
    }

    /// UV sphere centred at the origin.
    pub fn sphere(&mut self, radius: f32, segments: u32, rings: u32) {
        self.lathe_fn(segments, rings, |t| {
            let th = t * std::f32::consts::PI;
            (Vec2::new(th.sin() * radius, -th.cos() * radius), Vec2::new(th.sin(), -th.cos()))
        });
    }

    /// Capsule along Y, centred at the origin; `length` is the cylinder part.
    pub fn capsule(&mut self, radius: f32, length: f32, segments: u32, rings: u32) {
        let h = length * 0.5;
        let k = rings.max(2);
        let mut pts = Vec::with_capacity(2 * k as usize + 2);
        for (y0, from) in [(-h, 0.0f32), (h, std::f32::consts::FRAC_PI_2)] {
            for j in 0..=k {
                let th = from + j as f32 / k as f32 * std::f32::consts::FRAC_PI_2;
                let n = Vec2::new(th.sin(), -th.cos());
                pts.push((Vec2::new(n.x * radius, y0 + n.y * radius), n));
            }
        }
        self.revolve(&pts, segments);
    }

    /// Torus around Y: ring radius `major`, tube radius `minor`.
    pub fn torus(&mut self, major: f32, minor: f32, segments: u32, sides: u32) {
        let (seg, sid) = (segments.max(3), sides.max(3));
        let base = self.prim.positions.len() as u32;
        for i in 0..=seg {
            let a = i as f32 / seg as f32 * TAU;
            let (s, c) = a.sin_cos();
            for j in 0..=sid {
                let b = j as f32 / sid as f32 * TAU;
                let (sb, cb) = b.sin_cos();
                let n = Vec3::new(c * cb, sb, s * cb);
                let p = Vec3::new(c * major, 0.0, s * major) + n * minor;
                self.vert(p, n, Vec2::new(i as f32 / seg as f32, j as f32 / sid as f32));
            }
        }
        let row = sid + 1;
        for i in 0..seg {
            for j in 0..sid {
                let a = base + i * row + j;
                let b = a + row;
                self.prim.indices.extend_from_slice(&[a, a + 1, b + 1, a, b + 1, b]);
            }
        }
    }

    /// Surface of revolution around Y from a profile of (radius, y) points, bottom to top.
    /// Normals come from the profile tangents (smooth); sharp corners need duplicated points.
    pub fn lathe(&mut self, profile: &[Vec2], segments: u32) {
        if profile.len() < 2 {
            return;
        }
        let n = profile.len();
        let normals: Vec<Vec2> = (0..n)
            .map(|i| {
                let prev = profile[i.saturating_sub(1)];
                let next = profile[(i + 1).min(n - 1)];
                let t = (next - prev).normalize_or(Vec2::Y);
                Vec2::new(t.y, -t.x)
            })
            .collect();
        let pts: Vec<(Vec2, Vec2)> = profile.iter().copied().zip(normals).collect();
        self.revolve(&pts, segments);
    }

    fn lathe_fn(&mut self, segments: u32, steps: u32, f: impl Fn(f32) -> (Vec2, Vec2)) {
        let pts: Vec<(Vec2, Vec2)> = (0..=steps.max(1)).map(|j| f(j as f32 / steps.max(1) as f32)).collect();
        self.revolve(&pts, segments);
    }

    fn revolve(&mut self, pts: &[(Vec2, Vec2)], segments: u32) {
        let seg = segments.max(3);
        let base = self.prim.positions.len() as u32;
        let rows = pts.len() as u32;
        let mut len = vec![0.0f32; pts.len()];
        for j in 1..pts.len() {
            len[j] = len[j - 1] + (pts[j].0 - pts[j - 1].0).length();
        }
        let total = len.last().copied().unwrap_or(1.0).max(1e-6);
        for i in 0..=seg {
            let a = i as f32 / seg as f32 * TAU;
            let (s, c) = a.sin_cos();
            for (j, (p, n)) in pts.iter().enumerate() {
                let nn = Vec3::new(c * n.x, n.y, s * n.x).normalize_or(Vec3::Y);
                self.vert(Vec3::new(c * p.x, p.y, s * p.x), nn, Vec2::new(i as f32 / seg as f32, 1.0 - len[j] / total));
            }
        }
        for i in 0..seg {
            for j in 0..rows - 1 {
                let a = base + i * rows + j;
                let b = a + rows;
                self.prim.indices.extend_from_slice(&[a, a + 1, b + 1, a, b + 1, b]);
            }
        }
    }

    /// Box with rounded edges and corners (`radius` clamped to the smallest half extent),
    /// `bevel_segments` steps per 90°. UVs are planar per face in metres / `tile`.
    pub fn rounded_box(&mut self, half: Vec3, radius: f32, bevel_segments: u32, tile: f32) {
        let r = radius.min(half.min_element()).max(0.0);
        let inner = half - Vec3::splat(r);
        let k = bevel_segments.max(1);
        // Grid coordinates per axis: bevel samples at uniform normal angles, flat middle.
        let coords = |h_in: f32| -> Vec<f32> {
            let mut v = Vec::new();
            for j in (0..=k).rev() {
                v.push(-h_in - r * (FRAC_PI_4 * j as f32 / k as f32).tan());
            }
            for j in 0..=k {
                v.push(h_in + r * (FRAC_PI_4 * j as f32 / k as f32).tan());
            }
            if r <= 0.0 {
                v = vec![-h_in, h_in];
            }
            v
        };
        let cx = coords(inner.x);
        let cy = coords(inner.y);
        let cz = coords(inner.z);
        // (normal axis, u axis, v axis, sign)
        let faces: [(usize, usize, usize, f32); 6] = [(0, 2, 1, 1.0), (0, 2, 1, -1.0), (1, 0, 2, 1.0), (1, 0, 2, -1.0), (2, 0, 1, 1.0), (2, 0, 1, -1.0)];
        let all = [&cx, &cy, &cz];
        for (na, ua, va, sign) in faces {
            let base = self.prim.positions.len() as u32;
            let (us, vs) = (all[ua], all[va]);
            for &v in vs.iter() {
                for &u in us.iter() {
                    let mut p = Vec3::ZERO;
                    p[na] = sign * half[na];
                    p[ua] = u;
                    p[va] = v;
                    let q = p.clamp(-inner, inner);
                    let d = p - q;
                    let n = if d.length_squared() > 1e-12 { d.normalize() } else { let mut f = Vec3::ZERO; f[na] = sign; f };
                    let pos = q + n * r;
                    self.vert(pos, n, Vec2::new(pos[ua], -pos[va]) / tile);
                }
            }
            let row = us.len() as u32;
            for j in 0..vs.len() as u32 - 1 {
                for i in 0..row - 1 {
                    let a = base + j * row + i;
                    let b = a + row;
                    // Orientation: u × v must point along +normal for CCW.
                    let mut cross = Vec3::ZERO;
                    cross[na] = 1.0;
                    let mut eu = Vec3::ZERO;
                    eu[ua] = 1.0;
                    let mut ev = Vec3::ZERO;
                    ev[va] = 1.0;
                    let ccw = eu.cross(ev).dot(cross) * sign > 0.0;
                    if ccw {
                        self.prim.indices.extend_from_slice(&[a, a + 1, b + 1, a, b + 1, b]);
                    } else {
                        self.prim.indices.extend_from_slice(&[a, b + 1, a + 1, a, b, b + 1]);
                    }
                }
            }
        }
    }

    /// Prism from a simple polygon in the XY plane (any winding, may be concave), extruded
    /// symmetrically along Z to `depth`. Side faces are flat shaded.
    pub fn extrude(&mut self, polygon: &[Vec2], depth: f32, tile: f32) {
        if polygon.len() < 3 {
            return;
        }
        let mut poly = polygon.to_vec();
        let area: f32 = (0..poly.len()).map(|i| poly[i].perp_dot(poly[(i + 1) % poly.len()])).sum();
        if area < 0.0 {
            poly.reverse();
        }
        let hz = depth * 0.5;
        let tris = triangulate(&poly);
        for (z, n) in [(hz, Vec3::Z), (-hz, -Vec3::Z)] {
            let base = self.prim.positions.len() as u32;
            for p in &poly {
                self.vert(Vec3::new(p.x, p.y, z), n, Vec2::new(p.x, -p.y) / tile);
            }
            for t in &tris {
                if n.z > 0.0 {
                    self.prim.indices.extend_from_slice(&[base + t[0], base + t[1], base + t[2]]);
                } else {
                    self.prim.indices.extend_from_slice(&[base + t[0], base + t[2], base + t[1]]);
                }
            }
        }
        let mut run = 0.0;
        for i in 0..poly.len() {
            let a = poly[i];
            let b = poly[(i + 1) % poly.len()];
            let e = b - a;
            let len = e.length();
            if len < 1e-6 {
                continue;
            }
            let n = Vec3::new(e.y, -e.x, 0.0) / len;
            let (u0, u1) = (run / tile, (run + len) / tile);
            run += len;
            self.quad(
                [Vec3::new(a.x, a.y, -hz), Vec3::new(b.x, b.y, -hz), Vec3::new(b.x, b.y, hz), Vec3::new(a.x, a.y, hz)],
                n,
                [Vec2::new(u0, 0.0), Vec2::new(u1, 0.0), Vec2::new(u1, depth / tile), Vec2::new(u0, depth / tile)],
            );
        }
    }

    pub fn finish(self) -> PrimitiveData {
        self.prim
    }
}

/// Ear-clipping triangulation of a counter-clockwise simple polygon.
pub fn triangulate(poly: &[Vec2]) -> Vec<[u32; 3]> {
    let mut idx: Vec<usize> = (0..poly.len()).collect();
    let mut out = Vec::new();
    let inside = |p: Vec2, a: Vec2, b: Vec2, c: Vec2| {
        let d1 = (b - a).perp_dot(p - a);
        let d2 = (c - b).perp_dot(p - b);
        let d3 = (a - c).perp_dot(p - c);
        d1 >= 0.0 && d2 >= 0.0 && d3 >= 0.0
    };
    let mut guard = 0;
    while idx.len() > 3 && guard < 10_000 {
        guard += 1;
        let n = idx.len();
        let mut clipped = false;
        for i in 0..n {
            let (ia, ib, ic) = (idx[(i + n - 1) % n], idx[i], idx[(i + 1) % n]);
            let (a, b, c) = (poly[ia], poly[ib], poly[ic]);
            if (b - a).perp_dot(c - b) <= 1e-9 {
                continue; // reflex or degenerate
            }
            if idx.iter().any(|&j| j != ia && j != ib && j != ic && inside(poly[j], a, b, c)) {
                continue;
            }
            out.push([ia as u32, ib as u32, ic as u32]);
            idx.remove(i);
            clipped = true;
            break;
        }
        if !clipped {
            break; // numerically stuck: fan the rest
        }
    }
    for k in 1..idx.len().saturating_sub(1) {
        out.push([idx[0] as u32, idx[k] as u32, idx[k + 1] as u32]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn closed_and_outward(p: &PrimitiveData) {
        assert_eq!(p.positions.len(), p.normals.len());
        assert!(p.indices.iter().all(|&i| (i as usize) < p.positions.len()));
        // Signed volume > 0 means consistently outward-facing triangles.
        let mut vol = 0.0;
        for t in p.indices.chunks_exact(3) {
            let (a, b, c) = (Vec3::from(p.positions[t[0] as usize]), Vec3::from(p.positions[t[1] as usize]), Vec3::from(p.positions[t[2] as usize]));
            vol += a.dot(b.cross(c)) / 6.0;
        }
        assert!(vol > 0.0, "volume {vol}");
    }

    #[test]
    fn solids_face_outward() {
        let shapes: Vec<Box<dyn Fn(&mut MeshBuilder)>> = vec![
            Box::new(|m| m.cylinder(0.5, 0.3, 1.0, 16, true)),
            Box::new(|m| m.sphere(1.0, 16, 8)),
            Box::new(|m| m.capsule(0.3, 1.0, 12, 6)),
            Box::new(|m| m.torus(1.0, 0.2, 16, 8)),
            Box::new(|m| m.rounded_box(Vec3::new(1.0, 0.5, 0.25), 0.1, 3, 1.0)),
            Box::new(|m| m.centered_box(Vec3::splat(0.5), 1.0)),
            Box::new(|m| m.extrude(&[Vec2::new(0.0, 0.0), Vec2::new(2.0, 0.0), Vec2::new(2.0, 1.0), Vec2::new(1.0, 0.4), Vec2::new(0.0, 1.0)], 0.5, 1.0)),
            Box::new(|m| m.lathe(&[Vec2::new(0.0, 0.0), Vec2::new(0.5, 0.0), Vec2::new(0.5, 1.0), Vec2::new(0.0, 1.0)], 12)),
        ];
        for f in shapes {
            let mut b = MeshBuilder::new();
            f(&mut b);
            closed_and_outward(&b.prim);
        }
    }

    #[test]
    fn rounded_box_stays_in_bounds() {
        let mut b = MeshBuilder::new();
        b.rounded_box(Vec3::new(1.0, 0.5, 0.25), 0.2, 4, 1.0);
        let bb = b.prim.aabb();
        assert!((bb.max - Vec3::new(1.0, 0.5, 0.25)).abs().max_element() < 1e-4, "{:?}", bb);
    }

    #[test]
    fn mirrored_append_keeps_winding() {
        let mut src = MeshBuilder::new();
        src.sphere(1.0, 12, 6);
        let mut b = MeshBuilder::new();
        b.append(&src.prim, Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0)));
        closed_and_outward(&b.prim);
    }

    #[test]
    fn concave_polygon_triangulates() {
        let poly = [Vec2::new(0.0, 0.0), Vec2::new(3.0, 0.0), Vec2::new(3.0, 3.0), Vec2::new(1.5, 1.0), Vec2::new(0.0, 3.0)];
        let t = triangulate(&poly);
        assert_eq!(t.len(), 3);
        let area: f32 = t.iter().map(|t| (poly[t[1] as usize] - poly[t[0] as usize]).perp_dot(poly[t[2] as usize] - poly[t[0] as usize]) * 0.5).sum();
        assert!((area - 6.0).abs() < 1e-4, "{area}");
    }
}
