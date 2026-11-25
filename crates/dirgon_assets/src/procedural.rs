//! Procedural geometry helpers (roads, kerbs, slabs). World-space planar UVs so tiling
//! PBR textures keep a constant texel density regardless of the piece size.

use glam::{Vec2, Vec3};

use crate::model::PrimitiveData;

#[derive(Default)]
pub struct MeshBuilder {
    pub prim: PrimitiveData,
}

impl MeshBuilder {
    pub fn new() -> Self {
        Self::default()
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

    pub fn finish(self) -> PrimitiveData {
        self.prim
    }
}
