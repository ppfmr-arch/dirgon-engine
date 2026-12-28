//! Dirgon physics: static collision world (yaw boxes and vertical prisms in a uniform grid), ray casts,
//! and a kinematic character controller with step-up, ground snapping and slide.

mod prism;
pub mod vehicle;

use prism::Prism;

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
        self.dir_to_local(p - self.center)
    }
    fn dir_to_local(&self, d: Vec3) -> Vec3 {
        if self.yaw == 0.0 { return d; }
        let (s, c) = self.yaw.sin_cos();
        Vec3::new(c * d.x - s * d.z, d.y, s * d.x + c * d.z)
    }
    fn dir_to_world(&self, d: Vec3) -> Vec3 {
        if self.yaw == 0.0 { return d; }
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
    pub fn footprint_extent(&self) -> Vec2 {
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
    /// Only bounds with a non-rectangular footprint have a narrow phase.
    prisms: HashMap<u32, Prism>,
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
        Self { boxes: Vec::new(), dynamic: Vec::new(), grid: HashMap::new(), prisms: HashMap::new(), ground_height: 0.0, gravity: -19.0, free_ids: Vec::new(), recording: None }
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
                // Preserve contact order even when a moving platform reuses an old ID.
                let ids = self.grid.entry((cx, cz)).or_default();
                if ids.last().is_some_and(|&last| last > id) {
                    ids.insert(ids.partition_point(|&i| i < id), id);
                } else {
                    ids.push(id);
                }
            }
        }
        if (id as usize) < self.boxes.len() {
            self.boxes[id as usize] = b;
        } else {
            self.boxes.push(b);
        }
        id
    }

    /// Extrude the convex hull of unsorted local XZ points between the box's
    /// bottom and top. Points are relative to the centre, scaled before yaw.
    /// A degenerate hull retains its bounding box as a conservative fallback.
    pub fn add_prism(&mut self, b: BoxCollider, points: &[Vec2]) -> u32 {
        let id = self.add_box(b);
        if let Some(shape) = Prism::new(points) {
            self.prisms.insert(id, shape);
        }
        id
    }

    /// Translate an indexed collider, preserving its ID and streaming group.
    pub fn move_box(&mut self, id: u32, center: Vec3) {
        let Some(&b) = self.boxes.get(id as usize) else { return };
        if b.half == Vec3::ZERO || b.center == center { return; }
        let r = b.footprint_extent();
        let cells = |p: Vec3| (cell_of(p.x-r.x, p.z-r.y), cell_of(p.x+r.x, p.z+r.y));
        if cells(b.center) == cells(center) {
            self.boxes[id as usize].center = center;
        } else {
            // remove_box pushes the ID onto the same free list that add_box pops.
            let prism = self.prisms.remove(&id);
            self.remove_box(id);
            let group = self.recording.take();
            let reused = self.add_box(BoxCollider { center, ..b });
            debug_assert_eq!(reused, id);
            self.recording = group;
            if let Some(shape) = prism {
                self.prisms.insert(id, shape);
            }
        }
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
        self.prisms.remove(&id);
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
        let dir = dir.normalize_or_zero();
        if dir == Vec3::ZERO { return None; }
        let mut best = self.raycast_static(origin, dir, max_dist, radius);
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
        // Traverse strips of the grid along the longer projected axis. A cell may
        // repeat a box, so break exact ties by greatest id, as in sorted queries.
        let mut limit = best.map_or(max_dist, |h| h.distance);
        let end = origin + dir * limit;
        let ymin = origin.y.min(end.y) - radius - 0.001;
        let ymax = origin.y.max(end.y) + radius + 0.001;
        // A yaw box inflated in local space grows up to sqrt(2)*radius on X/Z.
        let margin = radius * std::f32::consts::SQRT_2 + 0.01;
        let swapped = dir.z.abs() > dir.x.abs();
        let project = |p: Vec3| {
            if swapped {
                Vec2::new(p.z, p.x)
            } else {
                Vec2::new(p.x, p.z)
            }
        };
        let a = project(origin);
        let d = project(dir);
        let b = project(end);
        let cell = |x: f32| (x / CELL).floor() as i32;
        let first = cell(a.x - margin.copysign(d.x));
        let last = cell(b.x + margin.copysign(d.x));
        let sign = if d.x.is_sign_negative() { -1 } else { 1 };
        for n in 0..=first.abs_diff(last) {
            let row = first + sign * n as i32;
            let (z0, z1) = if first == last || d.x.abs() < 1e-7 {
                (a.y, b.y)
            } else {
                let near = (row + i32::from(sign < 0)) as f32 * CELL;
                let t0 = (near - margin.copysign(d.x) - a.x) / d.x;
                if t0 > limit {
                    break;
                }
                let t1 = (near + (CELL + margin).copysign(d.x) - a.x) / d.x;
                (a.y + d.y * t0.max(0.), a.y + d.y * t1.min(limit))
            };
            for col in cell(z0.min(z1) - margin)..=cell(z0.max(z1) + margin) {
                let key = if swapped { (col, row) } else { (row, col) };
                let Some(ids) = self.grid.get(&key) else {
                    continue;
                };
                for &id in ids {
                    let b = &self.boxes[id as usize];
                    if b.top() < ymin || b.bottom() > ymax {
                        continue;
                    }
                    if let Some((t, normal)) = ray_shape(b, origin, dir, limit, radius, || self.prisms.get(&id)) {
                        if t == limit && best.is_some_and(|h| h.collider >= Some(id)) {
                            continue;
                        }
                        limit = t;
                        best = Some(RayHit {
                            distance: t,
                            point: origin + dir * t,
                            normal,
                            collider: Some(id),
                        });
                    }
                }
            }
        }
        best
    }

    /// Broad phase only. Spanning boxes may repeat, so use this for extrema and overlap tests.
    pub fn nearby(&self, min: Vec2, max: Vec2) -> impl Iterator<Item = &BoxCollider> {
        self.nearby_indexed(min, max).map(|(_, b)| b)
    }

    /// Like nearby, with the static ID (u32::MAX for moving boxes).
    pub fn nearby_indexed(&self, min: Vec2, max: Vec2) -> impl Iterator<Item = (u32, &BoxCollider)> {
        let (x0, z0) = cell_of(min.x, min.y);
        let (x1, z1) = cell_of(max.x, max.y);
        let cells =
            (x0..=x1).flat_map(move |x| (z0..=z1).filter_map(move |z| self.grid.get(&(x, z))));
        cells
            .flatten()
            .map(|&id| (id, &self.boxes[id as usize]))
            .chain(self.dynamic.iter().map(|b| (u32::MAX, b)))
    }

    pub fn is_prism(&self, id: u32) -> bool {
        self.prisms.contains_key(&id)
    }

    /// XZ-only disk query for a static collider, including its exact convex footprint.
    pub fn footprint_overlaps(&self, id: u32, pos: Vec3, radius: f32) -> bool {
        self.boxes.get(id as usize).is_some_and(|b| {
            b.half != Vec3::ZERO && self.disk_overlaps(id, b, pos, radius)
        })
    }

    fn disk_overlaps(&self, id: u32, b: &BoxCollider, pos: Vec3, radius: f32) -> bool {
        let l = b.to_local(pos);
        let dx = (l.x.abs() - b.half.x).max(0.0);
        let dz = (l.z.abs() - b.half.z).max(0.0);
        let d2 = dx * dx + dz * dz;
        (d2 == 0.0 || d2 < radius * radius)
            && self.prisms.get(&id).is_none_or(|p| p.push(l, radius).is_some())
    }

    /// Highest walkable surface under a vertical cylinder footprint that is not above `max_y`.
    pub fn ground_under(&self, pos: Vec3, radius: f32, max_y: f32) -> f32 {
        let mut g = self.ground_height;
        let at = Vec2::new(pos.x, pos.z);
        for (id, b) in self.nearby_indexed(at - radius, at + radius) {
            let top = b.top();
            // Count as support if the centre is over it, or most of the foot is.
            if top <= max_y && top > g && self.disk_overlaps(id, b, pos, radius * 0.5) {
                g = top;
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
            let at = Vec2::new(pos.x, pos.z);
            let min = at - radius - 0.1;
            let max = at + radius + 0.1;
            let key = cell_of(min.x, min.y);
            let ids = if key == cell_of(max.x, max.y) {
                self.grid.get(&key).map_or(&[][..], Vec::as_slice)
            } else {
                self.query(min, max, &mut cands);
                &cands[..]
            };
            let mut moved = false;
            for (id, b) in ids.iter().map(|&id| (id, &self.boxes[id as usize]))
                .chain(self.dynamic.iter().map(|b| (u32::MAX, b)))
            {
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
                let push_local = if let Some(prism) = self.prisms.get(&id) {
                    let Some(offset) = prism.push(l, radius) else { continue };
                    offset
                } else if d2 > 1e-10 {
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

    /// True if an upright cylinder of `radius` spanning [y0, y1] overlaps any static or dynamic box
    /// (e.g. "is there head room to stand up from a crouch?").
    pub fn cylinder_blocked(&self, pos: Vec3, radius: f32, y0: f32, y1: f32) -> bool {
        let at = Vec2::new(pos.x, pos.z);
        self.nearby_indexed(at - radius, at + radius).any(|(id, b)| {
            b.top() > y0 && b.bottom() < y1 && self.disk_overlaps(id, b, pos, radius)
        })
    }

    /// Debug wireframe: pairs of points per box edge.
    pub fn debug_lines(&self, center: Vec3, range: f32, mut line: impl FnMut(Vec3, Vec3)) {
        const EDGES: [(usize, usize); 12] =
            [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)];
        for (id, b) in self.boxes.iter().chain(&self.dynamic).enumerate() {
            if (b.center - center).length() - b.footprint_radius() > range {
                continue;
            }
            if let Some(prism) = self.prisms.get(&(id as u32)) {
                let at = |v: Vec2| b.center + b.dir_to_world(Vec3::new(v.x, 0., v.y));
                let dy = Vec3::Y * b.half.y;
                let mut previous = at(prism.0.last().unwrap().start);
                for edge in &prism.0 {
                    let p = at(edge.start);
                    line(previous + dy, p + dy);
                    line(previous - dy, p - dy);
                    line(p - dy, p + dy);
                    previous = p;
                }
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
    ray_shape(b, origin, dir, max_t, radius, || None)
}

// Delay the sparse lookup until after clipping to the broad box. Its entry is
// allowed to be behind the origin when a ray starts in an empty prism corner.
fn ray_shape<'a>(
    b: &BoxCollider, origin: Vec3, dir: Vec3, max_t: f32, radius: f32,
    footprint: impl FnOnce() -> Option<&'a Prism>,
) -> Option<(f32, Vec3)> {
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
    if let Some(prism) = footprint() {
        for edge in &prism.0 {
            let offset = (Vec2::new(o.x, o.z) - edge.start).dot(edge.normal) - radius;
            let rate = Vec2::new(d.x, d.z).dot(edge.normal);
            if rate.abs() < 1e-8 {
                if offset > 0.0 { return None; }
                continue;
            }
            let t = -offset / rate;
            if rate < 0.0 {
                if t > tmin {
                    tmin = t;
                    n_local = Vec3::new(edge.normal.x, 0.0, edge.normal.y);
                }
            } else {
                tmax = tmax.min(t);
            }
            if tmin > tmax { return None; }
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
    fn moving_registered_box_reindexes_without_rejoining_its_streaming_group() {
        let mut w = PhysicsWorld::new();
        w.recording = Some(vec![]);
        let id = w.add_box(BoxCollider {
            center: Vec3::Y, half: Vec3::new(2., 0.5, 1.), yaw: 0.81, tag: 9,
        });
        w.move_box(id, Vec3::Y * 2.);
        assert_eq!(w.ground_under(Vec3::ZERO, 0.32, 3.), 2.5);
        let end = Vec3::new(3. * CELL, 4., -5. * CELL);
        w.move_box(id, end);
        assert_eq!(w.ground_under(Vec3::ZERO, 0.32, 6.), 0.);
        assert_eq!(w.ground_under(end, 0.32, 6.), 4.5);
        assert_eq!(w.recording.as_deref(), Some(&[id][..]));
        w.remove_box(id);
        assert!(!w.cylinder_blocked(end, 0.32, 3., 5.));
    }

    #[test]
    fn moving_deck_supports_feet_and_blocks_rays_and_headroom() {
        let mut w = PhysicsWorld::new();
        w.dynamic.push(BoxCollider::from_min_max(Vec3::new(-1., 1., -2.), Vec3::new(1., 1.5, 2.)));
        let p = Vec3::ZERO;
        assert!(w.raycast(w.dynamic[0].center, Vec3::ZERO, 1., 0.).is_none());
        assert_eq!(w.ground_under(p, 0.32, 1.6), 1.5);
        assert_eq!(w.ground_under(p, 0.32, 1.4), 0.);
        assert!(w.cylinder_blocked(p, 0.32, 0.9, 1.1));
        assert_eq!(w.raycast(p, Vec3::Y, 2., 0.).unwrap().distance, 1.);
        let mut side = Vec3::X * 1.1;
        assert!(w.depenetrate_cylinder(&mut side, 0.32, 1., 2.).is_some());
        assert!((side.x - 1.32).abs() < 0.001);
        w.dynamic[0].center.x += 3.;
        assert!(!w.cylinder_blocked(p, 0.32, 0.9, 1.1));
        assert_eq!(w.ground_under(p, 0.32, 1.6), 0.);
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
    fn footprint_on_cell_boundary() {
        let mut w = PhysicsWorld::new();
        let edge = Vec3::new(CELL, 0., -CELL);
        let b = BoxCollider { center: edge, half: Vec3::splat(0.3), yaw: 0.35, tag: 0 };
        let id = w.add_box(b);
        w.dynamic.push(BoxCollider { center: edge + Vec3::Y, ..b });
        assert_eq!(w.ground_under(edge, 0.03, 0.4), 0.3);
        assert_eq!(w.ground_under(edge, 0.03, 1.4), 1.3);
        w.remove_box(id);
        assert_eq!(w.ground_under(edge, 0.03, 0.4), 0.0);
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
    fn single_cell_contacts_match_seam_after_reinserting_old_id() {
        let trial = |x: f32| {
            let mut w = PhysicsWorld::new();
            let at = Vec3::new(x, 1., 4.);
            let first = w.add_box(BoxCollider::from_min_max(
                at - 1.,
                at + Vec3::new(-0.1, 1., 1.),
            ));
            w.add_box(BoxCollider::from_min_max(
                at - 1.,
                at + Vec3::new(1., 1., -0.1),
            ));
            w.move_box(first, at - Vec3::X * 23.);
            w.move_box(first, at - Vec3::X * 0.55);
            let mut p = at;
            let normal = w.depenetrate_cylinder(&mut p, 0.35, 0., 2.);
            (p - at, normal)
        };
        let (center, n) = trial(4.);
        let (seam, other) = trial(8.);
        assert!(center.distance(seam) < 1e-5 && center.z > 0.24);
        assert_eq!(n, other);
    }

    #[test]
    fn grid_cast_agrees_with_brute_force_across_seams_and_ties() {
        let mut w = PhysicsWorld::new();
        w.ground_height = -200.;
        let mut state = 37_u32;
        let mut sample = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            state as f32 / u32::MAX as f32 * 2. - 1.
        };
        for _ in 0..140 {
            let center = Vec3::new(sample() * 52., sample() * 7., sample() * 52.);
            let half = Vec3::new(sample().abs() * 9., 2., sample().abs() * 3.) + 0.01;
            w.add_box(BoxCollider {
                center,
                half,
                yaw: sample() * 3.,
                tag: 0,
            });
        }
        for i in 0..2400 {
            let at = Vec3::new(sample() * 66., sample() * 9., sample() * 66.);
            let dir = match i % 11 {
                0 => -Vec3::X,
                1 => Vec3::Z,
                2 => -Vec3::Y,
                3 => Vec3::new(1., 0., -1.),
                _ => Vec3::new(sample(), sample() * 0.16, sample()),
            };
            let max = sample().abs() * 123.;
            let r = if i % 4 == 0 { 0. } else { sample().abs() * 0.7 };
            let mut nearest = None;
            let mut t = max;
            for (j, b) in w.boxes.iter().enumerate() {
                if let Some((d, n)) = ray_box(b, at, dir.normalize_or_zero(), t, r) {
                    t = d;
                    nearest = Some((j as u32, d, n));
                }
            }
            let hit = w.raycast_static(at, dir, max, r);
            assert_eq!(
                hit.map(|h| (h.collider.unwrap(), h.distance, h.normal)),
                nearest
            );
        }
        let mut w = PhysicsWorld::new();
        let b = BoxCollider {
            center: Vec3::new(9.45, 3., 4.),
            half: Vec3::ONE,
            yaw: std::f32::consts::FRAC_PI_4,
            tag: 0,
        };
        let first = w.add_box(b);
        let last = w.add_box(b);
        w.remove_box(first);
        w.add_box(b);
        // The inflated corner projects into the preceding grid cell.
        let p = Vec3::new(7.6, 3., 0.);
        assert_eq!(
            w.raycast(p, Vec3::Z, 8., 0.35).unwrap().collider,
            Some(last)
        );
        w.dynamic.push(b);
        assert_eq!(
            w.raycast(p, Vec3::Z, 8., 0.35).unwrap().collider,
            Some(u32::MAX)
        );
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
