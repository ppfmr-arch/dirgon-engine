//! Dirgon physics: static collision world (yaw-oriented boxes in a uniform grid), ray casts,
//! and a kinematic character controller with step-up, ground snapping and slide.

pub mod vehicle;

use std::collections::HashMap;

use glam::{Quat, Vec2, Vec3};

/// Box rotated only around +Y — enough for city geometry and cheap to test exactly.
#[derive(Clone, Copy, Debug)]
pub struct BoxCollider {
    pub center: Vec3,
    pub half: Vec3,
    pub yaw: f32,
    /// Free-form tag the game can use (surface type, building id, ...).
    pub tag: u32,
}

impl BoxCollider {
    pub fn from_min_max(min: Vec3, max: Vec3) -> Self {
        Self { center: (min + max) * 0.5, half: (max - min) * 0.5, yaw: 0.0, tag: 0 }
    }
    pub fn rotation(&self) -> Quat {
        Quat::from_rotation_y(self.yaw)
    }
    fn to_local(&self, p: Vec3) -> Vec3 {
        let d = p - self.center;
        let (s, c) = self.yaw.sin_cos();
        // inverse yaw rotation
        Vec3::new(c * d.x - s * d.z, d.y, s * d.x + c * d.z)
    }
    fn dir_to_local(&self, d: Vec3) -> Vec3 {
        let (s, c) = self.yaw.sin_cos();
        Vec3::new(c * d.x - s * d.z, d.y, s * d.x + c * d.z)
    }
    fn dir_to_world(&self, d: Vec3) -> Vec3 {
        let (s, c) = self.yaw.sin_cos();
        Vec3::new(c * d.x + s * d.z, d.y, -s * d.x + c * d.z)
    }
    pub fn top(&self) -> f32 {
        self.center.y + self.half.y
    }
    pub fn bottom(&self) -> f32 {
        self.center.y - self.half.y
    }
    /// XZ radius of the footprint's bounding circle.
    pub fn footprint_radius(&self) -> f32 {
        Vec2::new(self.half.x, self.half.z).length()
    }
    /// Axis-aligned extent of the rotated footprint. Thin walls should only occupy
    /// the cells they actually cross, even when they span the entire level.
    fn footprint_extent(&self) -> Vec2 {
        let (s, c) = self.yaw.sin_cos();
        Vec2::new(c.abs()*self.half.x + s.abs()*self.half.z, s.abs()*self.half.x + c.abs()*self.half.z)
    }
    pub fn corners(&self) -> [Vec3; 8] {
        let r = self.rotation();
        let h = self.half;
        let mut out = [Vec3::ZERO; 8];
        for (i, o) in out.iter_mut().enumerate() {
            let s = Vec3::new(
                if i & 1 == 0 { -1.0 } else { 1.0 },
                if i & 2 == 0 { -1.0 } else { 1.0 },
                if i & 4 == 0 { -1.0 } else { 1.0 },
            );
            *o = self.center + r * (h * s);
        }
        out
    }
}

#[derive(Clone, Copy, Debug)]
pub struct RayHit {
    pub distance: f32,
    pub point: Vec3,
    pub normal: Vec3,
    pub collider: Option<u32>,
}

const CELL: f32 = 8.0;

/// Static collision world. Ground is an infinite plane at `ground_height`.
pub struct PhysicsWorld {
    pub boxes: Vec<BoxCollider>,
    /// Moving obstacles (vehicles) refreshed by the game every frame; tested linearly.
    pub dynamic: Vec<BoxCollider>,
    grid: HashMap<(i32, i32), Vec<u32>>,
    pub ground_height: f32,
    pub gravity: f32,
    /// Removed box ids, reused by `add_box`.
    free_ids: Vec<u32>,
    /// When set, `add_box` appends every new id here (streaming groups).
    pub recording: Option<Vec<u32>>,
}

impl Default for PhysicsWorld {
    fn default() -> Self {
        Self::new()
    }
}

fn cell_of(x: f32, z: f32) -> (i32, i32) {
    ((x / CELL).floor() as i32, (z / CELL).floor() as i32)
}

impl PhysicsWorld {
    pub fn new() -> Self {
        Self { boxes: Vec::new(), dynamic: Vec::new(), grid: HashMap::new(), ground_height: 0.0, gravity: -19.0, free_ids: Vec::new(), recording: None }
    }

    pub fn add_box(&mut self, b: BoxCollider) -> u32 {
        let id = self.free_ids.pop().unwrap_or(self.boxes.len() as u32);
        if let Some(rec) = self.recording.as_mut() {
            rec.push(id);
        }
        let r = b.footprint_extent();
        let (x0, z0) = cell_of(b.center.x - r.x, b.center.z - r.y);
        let (x1, z1) = cell_of(b.center.x + r.x, b.center.z + r.y);
        for cx in x0..=x1 {
            for cz in z0..=z1 {
                self.grid.entry((cx, cz)).or_default().push(id);
            }
        }
        if (id as usize) < self.boxes.len() {
            self.boxes[id as usize] = b;
        } else {
            self.boxes.push(b);
        }
        id
    }

    /// Remove a static box (its id may be reused by a later `add_box`).
    pub fn remove_box(&mut self, id: u32) {
        let Some(b) = self.boxes.get(id as usize).copied() else { return };
        if b.half == Vec3::ZERO {
            return; // already removed
        }
        let r = b.footprint_extent();
        let (x0, z0) = cell_of(b.center.x - r.x, b.center.z - r.y);
        let (x1, z1) = cell_of(b.center.x + r.x, b.center.z + r.y);
        for cx in x0..=x1 {
            for cz in z0..=z1 {
                if let Some(v) = self.grid.get_mut(&(cx, cz)) {
                    v.retain(|&i| i != id);
                    if v.is_empty() {
                        self.grid.remove(&(cx, cz));
                    }
                }
            }
        }
        self.boxes[id as usize] = BoxCollider { center: Vec3::new(0.0, -1.0e6, 0.0), half: Vec3::ZERO, yaw: 0.0, tag: 0 };
        self.free_ids.push(id);
    }

    pub fn query_public(&self, min: Vec2, max: Vec2, out: &mut Vec<u32>) {
        self.query(min, max, out)
    }

    /// Candidate boxes whose grid cells touch the XZ rectangle.
    fn query(&self, min: Vec2, max: Vec2, out: &mut Vec<u32>) {
        out.clear();
        let (x0, z0) = cell_of(min.x, min.y);
        let (x1, z1) = cell_of(max.x, max.y);
        for cx in x0..=x1 {
            for cz in z0..=z1 {
                if let Some(v) = self.grid.get(&(cx, cz)) {
                    out.extend_from_slice(v);
                }
            }
        }
        out.sort_unstable();
        out.dedup();
    }

    /// Ray cast against static boxes, moving obstacles and the ground plane.
    pub fn raycast(&self, origin: Vec3, dir: Vec3, max_dist: f32, radius: f32) -> Option<RayHit> {
        let mut best = self.raycast_static(origin, dir, max_dist, radius);
        let dir = dir.normalize_or_zero();
        for (i, b) in self.dynamic.iter().enumerate() {
            let limit = best.map(|h| h.distance).unwrap_or(max_dist);
            if let Some((t, n)) = ray_box(b, origin, dir, limit, radius) {
                best = Some(RayHit { distance: t, point: origin + dir * t, normal: n, collider: Some(u32::MAX - i as u32) });
            }
        }
        best
    }

    /// Ray cast against static boxes (inflated by `radius`, a cheap sphere-cast) and the ground plane.
    pub fn raycast_static(&self, origin: Vec3, dir: Vec3, max_dist: f32, radius: f32) -> Option<RayHit> {
        let dir = dir.normalize_or_zero();
        if dir == Vec3::ZERO {
            return None;
        }
        let mut best: Option<RayHit> = None;
        // Ground plane.
        if dir.y < -1e-6 {
            let t = (self.ground_height + radius - origin.y) / dir.y;
            if (0.0..=max_dist).contains(&t) {
                best = Some(RayHit { distance: t, point: origin + dir * t, normal: Vec3::Y, collider: None });
            }
        }
        // Walk the grid along the ray's XZ bounding box (rays here are short: camera, probes).
        let end = origin + dir * max_dist;
        let pad = Vec2::splat(radius + 0.01);
        let min = Vec2::new(origin.x.min(end.x), origin.z.min(end.z)) - pad;
        let max = Vec2::new(origin.x.max(end.x), origin.z.max(end.z)) + pad;
        let mut cands = Vec::new();
        self.query(min, max, &mut cands);
        for id in cands {
            let b = &self.boxes[id as usize];
            let limit = best.map(|h| h.distance).unwrap_or(max_dist);
            if let Some((t, n)) = ray_box(b, origin, dir, limit, radius) {
                best = Some(RayHit { distance: t, point: origin + dir * t, normal: n, collider: Some(id) });
            }
        }
        best
    }

    /// Highest walkable surface under a vertical cylinder footprint that is not above `max_y`.
    pub fn ground_under(&self, pos: Vec3, radius: f32, max_y: f32) -> f32 {
        let mut g = self.ground_height;
        let mut cands = Vec::new();
        self.query(Vec2::new(pos.x, pos.z) - radius, Vec2::new(pos.x, pos.z) + radius, &mut cands);
        for id in cands {
            let b = &self.boxes[id as usize];
            let top = b.top();
            if top <= max_y && top > g {
                let l = b.to_local(pos);
                let dx = (l.x.abs() - b.half.x).max(0.0);
                let dz = (l.z.abs() - b.half.z).max(0.0);
                // Count as support if the centre is over it, or most of the foot is.
                if dx * dx + dz * dz < (radius * 0.5) * (radius * 0.5) {
                    g = top;
                }
            }
        }
        g
    }

    /// Push a vertical cylinder [y0, y1] of `radius` out of all boxes it overlaps (XZ only).
    /// Returns the accumulated correction and the last contact normal.
    pub fn depenetrate_cylinder(&self, pos: &mut Vec3, radius: f32, y0: f32, y1: f32) -> Option<Vec3> {
        let mut contact = None;
        let mut cands = Vec::new();
        for _ in 0..4 {
            self.query(Vec2::new(pos.x, pos.z) - radius - 0.1, Vec2::new(pos.x, pos.z) + radius + 0.1, &mut cands);
            let mut moved = false;
            let dyn_ids = (0..self.dynamic.len()).map(|i| u32::MAX - i as u32);
            for id in cands.iter().copied().chain(dyn_ids) {
                let b = if id > u32::MAX - 4096 { &self.dynamic[(u32::MAX - id) as usize] } else { &self.boxes[id as usize] };
                if b.top() <= y0 || b.bottom() >= y1 {
                    continue;
                }
                let l = b.to_local(*pos);
                let cx = l.x.clamp(-b.half.x, b.half.x);
                let cz = l.z.clamp(-b.half.z, b.half.z);
                let dx = l.x - cx;
                let dz = l.z - cz;
                let d2 = dx * dx + dz * dz;
                if d2 >= radius * radius {
                    continue;
                }
                let push_local = if d2 > 1e-10 {
                    let d = d2.sqrt();
                    Vec3::new(dx / d, 0.0, dz / d) * (radius - d)
                } else {
                    // Centre inside the box: exit through the nearest side.
                    let px = b.half.x - l.x.abs();
                    let pz = b.half.z - l.z.abs();
                    if px < pz {
                        Vec3::new(l.x.signum() * (px + radius), 0.0, 0.0)
                    } else {
                        Vec3::new(0.0, 0.0, l.z.signum() * (pz + radius))
                    }
                };
                let push = b.dir_to_world(push_local);
                *pos += push;
                contact = Some(push.normalize_or_zero());
                moved = true;
            }
            if !moved {
                break;
            }
        }
        contact
    }

    /// True if an upright cylinder of `radius` spanning [y0, y1] overlaps any static box
    /// (e.g. "is there head room to stand up from a crouch?").
    pub fn cylinder_blocked(&self, pos: Vec3, radius: f32, y0: f32, y1: f32) -> bool {
        let mut cands = Vec::new();
        self.query(Vec2::new(pos.x, pos.z) - radius, Vec2::new(pos.x, pos.z) + radius, &mut cands);
        cands.iter().any(|&id| {
            let b = &self.boxes[id as usize];
            if b.top() <= y0 || b.bottom() >= y1 {
                return false;
            }
            let l = b.to_local(pos);
            let dx = (l.x.abs() - b.half.x).max(0.0);
            let dz = (l.z.abs() - b.half.z).max(0.0);
            dx * dx + dz * dz < radius * radius
        })
    }

    /// Debug wireframe: pairs of points per box edge.
    pub fn debug_lines(&self, center: Vec3, range: f32, mut line: impl FnMut(Vec3, Vec3)) {
        const EDGES: [(usize, usize); 12] =
            [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)];
        for b in &self.boxes {
            if (b.center - center).length() - b.footprint_radius() > range {
                continue;
            }
            let c = b.corners();
            for (a, e) in EDGES {
                line(c[a], c[e]);
            }
        }
    }
}

/// Slab test of a ray against a yaw box inflated by `radius`. Returns (t, world normal).
pub fn ray_box(b: &BoxCollider, origin: Vec3, dir: Vec3, max_t: f32, radius: f32) -> Option<(f32, Vec3)> {
    let o = b.to_local(origin);
    let d = b.dir_to_local(dir);
    let h = b.half + Vec3::splat(radius);
    let mut tmin = 0.0f32;
    let mut tmax = max_t;
    let mut n_local = Vec3::ZERO;
    for a in 0..3 {
        let (oa, da, ha) = (o[a], d[a], h[a]);
        if da.abs() < 1e-8 {
            if oa.abs() > ha {
                return None;
            }
        } else {
            let inv = 1.0 / da;
            let mut t1 = (-ha - oa) * inv;
            let mut t2 = (ha - oa) * inv;
            let mut sign = -1.0;
            if t1 > t2 {
                std::mem::swap(&mut t1, &mut t2);
                sign = 1.0;
            }
            if t1 > tmin {
                tmin = t1;
                n_local = Vec3::ZERO;
                n_local[a] = sign;
            }
            tmax = tmax.min(t2);
            if tmin > tmax {
                return None;
            }
        }
    }
    if n_local == Vec3::ZERO {
        return None; // origin inside the box
    }
    Some((tmin, b.dir_to_world(n_local)))
}

/// Ray against a sphere. Returns the entry distance (0 if the origin is inside).
pub fn ray_sphere(origin: Vec3, dir: Vec3, center: Vec3, radius: f32, max_t: f32) -> Option<f32> {
    let m = origin - center;
    let b = m.dot(dir);
    let c = m.length_squared() - radius * radius;
    if c > 0.0 && b > 0.0 {
        return None;
    }
    let disc = b * b - c;
    if disc < 0.0 {
        return None;
    }
    let t = (-b - disc.sqrt()).max(0.0);
    (t <= max_t).then_some(t)
}

/// Ray against a capsule (segment `a`–`b`, `radius`); `dir` must be normalised.
/// Used for character hit boxes: torso, head and limbs as a handful of capsules.
pub fn ray_capsule(origin: Vec3, dir: Vec3, a: Vec3, b: Vec3, radius: f32, max_t: f32) -> Option<f32> {
    let ab = b - a;
    let ao = origin - a;
    let ab2 = ab.length_squared();
    if ab2 < 1e-10 {
        return ray_sphere(origin, dir, a, radius, max_t);
    }
    // Infinite cylinder part.
    let abd = ab.dot(dir);
    let abo = ab.dot(ao);
    let qa = ab2 - abd * abd;
    let qb = ab2 * ao.dot(dir) - abo * abd;
    let qc = ab2 * ao.length_squared() - abo * abo - radius * radius * ab2;
    let mut best: Option<f32> = None;
    if qa.abs() > 1e-10 {
        let h = qb * qb - qa * qc;
        if h >= 0.0 {
            let t = (-qb - h.sqrt()) / qa;
            let y = abo + t * abd;
            if y > 0.0 && y < ab2 && t >= 0.0 && t <= max_t {
                best = Some(t);
            }
        }
    }
    // Caps.
    for c in [a, b] {
        if let Some(t) = ray_sphere(origin, dir, c, radius, max_t)
            && best.is_none_or(|bt| t < bt) {
                best = Some(t);
            }
    }
    best
}

/// Kinematic capsule (treated as an upright cylinder against the yaw-box world).
#[derive(Clone, Debug)]
pub struct CharacterController {
    pub radius: f32,
    pub height: f32,
    pub step_height: f32,
    pub snap_distance: f32,
    /// Feet position.
    pub position: Vec3,
    pub velocity: Vec3,
    pub grounded: bool,
    pub wall_contact: Option<Vec3>,
}

impl CharacterController {
    pub fn new(position: Vec3) -> Self {
        Self {
            radius: 0.32,
            height: 1.8,
            step_height: 0.38,
            snap_distance: 0.25,
            position,
            velocity: Vec3::ZERO,
            grounded: false,
            wall_contact: None,
        }
    }

    /// Integrate gravity, move horizontally with sliding, step up kerbs and snap to the ground.
    pub fn step(&mut self, world: &PhysicsWorld, dt: f32) {
        if !self.grounded || self.velocity.y > 0.0 {
            self.velocity.y += world.gravity * dt;
        }
        // Horizontal move in sub-steps so fast sprints do not tunnel through thin walls.
        let horiz = Vec3::new(self.velocity.x, 0.0, self.velocity.z) * dt;
        let steps = (horiz.length() / (self.radius * 0.5)).ceil().max(1.0) as usize;
        self.wall_contact = None;
        for _ in 0..steps {
            self.position += horiz / steps as f32;
            // Collide only above step height: kerbs and low ledges are stepped over.
            let y0 = self.position.y + self.step_height;
            let y1 = self.position.y + self.height;
            if let Some(n) = world.depenetrate_cylinder(&mut self.position, self.radius, y0, y1) {
                self.wall_contact = Some(n);
                // Remove velocity into the wall so we slide along it.
                let into = self.velocity.dot(n);
                if into < 0.0 {
                    self.velocity -= n * into;
                }
            }
        }
        // Vertical.
        let ground = world.ground_under(self.position, self.radius, self.position.y + self.step_height);
        let new_y = self.position.y + self.velocity.y * dt;
        if self.velocity.y <= 0.0 && new_y <= ground + if self.grounded { self.snap_distance } else { 0.0 } {
            self.position.y = ground;
            self.velocity.y = 0.0;
            self.grounded = true;
        } else {
            self.position.y = new_y.max(ground);
            if self.position.y <= ground {
                self.velocity.y = 0.0;
            }
            self.grounded = self.position.y <= ground + 1e-3 && self.velocity.y <= 0.0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn world_with_wall() -> PhysicsWorld {
        let mut w = PhysicsWorld::new();
        w.add_box(BoxCollider::from_min_max(Vec3::new(2.0, 0.0, -5.0), Vec3::new(3.0, 4.0, 5.0)));
        w.add_box(BoxCollider::from_min_max(Vec3::new(-5.0, 0.0, -5.0), Vec3::new(-1.0, 0.15, 5.0))); // kerb
        w
    }

    #[test]
    fn walks_into_wall_and_stops() {
        let w = world_with_wall();
        let mut c = CharacterController::new(Vec3::ZERO);
        for _ in 0..120 {
            c.velocity.x = 4.0;
            c.velocity.z = 0.0;
            c.step(&w, 1.0 / 60.0);
        }
        assert!(c.position.x <= 2.0 - c.radius + 1e-3, "x = {}", c.position.x);
        assert!(c.grounded);
    }

    #[test]
    fn steps_up_kerb() {
        let w = world_with_wall();
        let mut c = CharacterController::new(Vec3::ZERO);
        for _ in 0..60 {
            c.velocity.x = -3.0;
            c.velocity.z = 0.0;
            c.step(&w, 1.0 / 60.0);
        }
        assert!((c.position.y - 0.15).abs() < 1e-4, "y = {}", c.position.y);
        assert!(c.position.x < -1.5);
    }

    #[test]
    fn jump_and_land() {
        let w = PhysicsWorld::new();
        let mut c = CharacterController::new(Vec3::ZERO);
        c.step(&w, 1.0 / 60.0);
        c.velocity.y = 5.0;
        c.grounded = false;
        let mut peak: f32 = 0.0;
        for _ in 0..120 {
            c.step(&w, 1.0 / 60.0);
            peak = peak.max(c.position.y);
        }
        assert!(peak > 0.5 && c.grounded && c.position.y == 0.0);
    }

    #[test]
    fn capsule_and_sphere_hits() {
        let t = ray_capsule(Vec3::new(-5.0, 1.0, 0.0), Vec3::X, Vec3::ZERO, Vec3::new(0.0, 2.0, 0.0), 0.5, 100.0).unwrap();
        assert!((t - 4.5).abs() < 1e-4, "{t}");
        // Above the segment: hits the upper cap.
        let t = ray_capsule(Vec3::new(-5.0, 2.3, 0.0), Vec3::X, Vec3::ZERO, Vec3::new(0.0, 2.0, 0.0), 0.5, 100.0).unwrap();
        assert!((t - (5.0 - 0.4)).abs() < 1e-3, "{t}");
        assert!(ray_capsule(Vec3::new(-5.0, 3.0, 0.0), Vec3::X, Vec3::ZERO, Vec3::new(0.0, 2.0, 0.0), 0.5, 100.0).is_none());
        assert!(ray_sphere(Vec3::new(0.0, 0.0, -3.0), Vec3::Z, Vec3::ZERO, 1.0, 1.5).is_none());
        assert_eq!(ray_sphere(Vec3::ZERO, Vec3::Z, Vec3::ZERO, 1.0, 5.0), Some(0.0));
    }

    #[test]
    fn crouch_headroom() {
        let mut w = PhysicsWorld::new();
        w.add_box(BoxCollider::from_min_max(Vec3::new(-2.0, 1.3, -2.0), Vec3::new(2.0, 1.6, 2.0)));
        assert!(w.cylinder_blocked(Vec3::ZERO, 0.3, 0.4, 1.8));
        assert!(!w.cylinder_blocked(Vec3::ZERO, 0.3, 0.4, 1.2));
        assert!(!w.cylinder_blocked(Vec3::new(5.0, 0.0, 0.0), 0.3, 0.4, 1.8));
    }

    #[test]
    fn raycast_hits_rotated_box() {
        let mut w = PhysicsWorld::new();
        w.add_box(BoxCollider { center: Vec3::new(10.0, 1.0, 0.0), half: Vec3::new(1.0, 1.0, 1.0), yaw: 0.785, tag: 0 });
        let h = w.raycast(Vec3::new(0.0, 1.0, 0.0), Vec3::X, 50.0, 0.0).unwrap();
        assert!((h.distance - (10.0 - 2f32.sqrt())).abs() < 1e-3, "{}", h.distance);
        assert!(h.collider == Some(0));
    }
}
