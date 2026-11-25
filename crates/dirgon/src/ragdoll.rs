//! Verlet ragdoll for skinned humanoids (Biped-style rigs: `Bip01 Pelvis`, `Bip01 L Thigh`, ...).
//!
//! Sixteen particles sit on the main joints. Distance constraints keep bones rigid, a few
//! cross braces keep the torso a torso, and one-sided limits stop knees and elbows folding
//! through the body. Particles collide with the ground and static/dynamic boxes. Each frame the
//! driven bones are re-oriented from their particles (direction + a twist reference from the
//! shoulder or hip line) and the rest of the skeleton follows through the frozen local pose.

use dirgon_physics::PhysicsWorld;
use glam::{Mat3, Mat4, Quat, Vec3};

use crate::anim::Animator;

const JOINTS: [&str; 16] = [
    "Bip01 Pelvis",      // 0
    "Bip01 Spine2",      // 1
    "Bip01 Neck",        // 2
    "Bip01 Head",        // 3
    "Bip01 L UpperArm",  // 4
    "Bip01 L Forearm",   // 5
    "Bip01 L Hand",      // 6
    "Bip01 R UpperArm",  // 7
    "Bip01 R Forearm",   // 8
    "Bip01 R Hand",      // 9
    "Bip01 L Thigh",     // 10
    "Bip01 L Calf",      // 11
    "Bip01 L Foot",      // 12
    "Bip01 R Thigh",     // 13
    "Bip01 R Calf",      // 14
    "Bip01 R Foot",      // 15
];

/// (driven particle = bone, child particle, twist reference A→B) — twist from the hips (13 - 10)
/// or the shoulders (7 - 4).
const SEGMENTS: [(usize, usize, (usize, usize)); 11] = [
    (0, 1, (10, 13)),
    (1, 2, (4, 7)),
    (2, 3, (4, 7)),
    (4, 5, (4, 7)),
    (5, 6, (4, 7)),
    (7, 8, (4, 7)),
    (8, 9, (4, 7)),
    (10, 11, (10, 13)),
    (11, 12, (10, 13)),
    (13, 14, (10, 13)),
    (14, 15, (10, 13)),
];

/// Rigid links: bones plus torso braces.
const RIGID: [(usize, usize); 24] = [
    (0, 1), (1, 2), (2, 3), (4, 5), (5, 6), (7, 8), (8, 9), (10, 11), (11, 12), (13, 14), (14, 15),
    (1, 4), (1, 7), (4, 7), (2, 4), (2, 7), (0, 10), (0, 13), (10, 13), (1, 10), (1, 13), (4, 10), (7, 13), (3, 1),
];

/// Joint limits: (a, b, minimum fraction of the initial distance).
const LIMITS: [(usize, usize, f32); 8] =
    [(4, 6, 0.45), (7, 9, 0.45), (10, 12, 0.6), (13, 15, 0.6), (3, 0, 0.85), (6, 0, 0.25), (9, 0, 0.25), (12, 13, 0.25)];

struct Segment {
    node: usize,
    a: usize,
    b: usize,
    twist: (usize, usize),
    /// Bone world rotation and scale at the start, and the particle frame at the start.
    rot0: Quat,
    scale0: Vec3,
    frame0: Quat,
}

pub struct Ragdoll {
    pos: Vec<Vec3>,
    prev: Vec<Vec3>,
    radius: Vec<f32>,
    rigid: Vec<(usize, usize, f32)>,
    limits: Vec<(usize, usize, f32)>,
    segments: Vec<Segment>,
    /// World transform the character had when it went limp (the skin is drawn with it).
    pub model: Mat4,
    model_inv: Mat4,
    pub time: f32,
    still: f32,
    overrides: Vec<(usize, Mat4)>,
}

fn frame(dir: Vec3, side: Vec3) -> Quat {
    let x = dir.normalize_or(Vec3::Y);
    let z = x.cross(side).normalize_or(x.any_orthonormal_vector());
    let y = z.cross(x);
    Quat::from_mat3(&Mat3::from_cols(x, y, z)).normalize()
}

impl Ragdoll {
    /// Start from the animator's current pose. `model` is the character's world transform,
    /// `velocity` the body's motion and `impulse` an extra kick applied around `hit_point`.
    pub fn new(animator: &Animator, model: Mat4, velocity: Vec3, impulse: Vec3, hit_point: Vec3) -> Option<Self> {
        let mut nodes = [0usize; 16];
        for (i, name) in JOINTS.iter().enumerate() {
            nodes[i] = animator.find_bone(name)?;
        }
        let world = |n: usize| model * animator.node_global(n);
        let pos: Vec<Vec3> = nodes.iter().map(|&n| world(n).w_axis.truncate()).collect();
        let dt = 1.0 / 60.0;
        let prev: Vec<Vec3> = pos
            .iter()
            .map(|&p| {
                let near = (1.0 - (p - hit_point).length() / 0.8).clamp(0.15, 1.0);
                p - (velocity + impulse * near) * dt
            })
            .collect();
        let radius = (0..16).map(|i| match i { 0 | 1 => 0.13, 3 => 0.11, 2 => 0.08, _ => 0.06 }).collect();
        let d = |a: usize, b: usize| (pos[a] - pos[b]).length();
        let rigid = RIGID.iter().map(|&(a, b)| (a, b, d(a, b))).collect();
        let limits = LIMITS.iter().map(|&(a, b, f)| (a, b, d(a, b) * f)).collect();
        let segments = SEGMENTS
            .iter()
            .map(|&(a, b, twist)| {
                let (scale0, rot0, _) = world(nodes[a]).to_scale_rotation_translation();
                let frame0 = frame(pos[b] - pos[a], pos[twist.1] - pos[twist.0]);
                Segment { node: nodes[a], a, b, twist, rot0, scale0, frame0 }
            })
            .collect();
        Some(Self { pos, prev, radius, rigid, limits, segments, model, model_inv: model.inverse(), time: 0.0, still: 0.0, overrides: Vec::new() })
    }

    /// Pelvis position (world).
    pub fn root(&self) -> Vec3 {
        self.pos[0]
    }

    /// Push the body (e.g. another bullet or a car).
    pub fn kick(&mut self, impulse: Vec3, at: Vec3) {
        let dt = 1.0 / 60.0;
        for i in 0..self.pos.len() {
            let near = (1.0 - (self.pos[i] - at).length() / 0.8).clamp(0.1, 1.0);
            self.prev[i] -= impulse * near * dt;
        }
        self.still = 0.0;
    }

    pub fn step(&mut self, physics: &PhysicsWorld, dt: f32) {
        self.time += dt;
        if self.still > 1.5 {
            return; // at rest
        }
        let sub = 2;
        let h = dt / sub as f32;
        let mut motion = 0.0f32;
        for _ in 0..sub {
            for i in 0..self.pos.len() {
                let v = (self.pos[i] - self.prev[i]) * 0.996;
                self.prev[i] = self.pos[i];
                self.pos[i] += v + Vec3::new(0.0, -11.0, 0.0) * h * h;
            }
            for _ in 0..6 {
                for &(a, b, rest) in &self.rigid {
                    let d = self.pos[b] - self.pos[a];
                    let len = d.length().max(1e-5);
                    let corr = d * ((len - rest) / len * 0.5);
                    self.pos[a] += corr;
                    self.pos[b] -= corr;
                }
                for &(a, b, min) in &self.limits {
                    let d = self.pos[b] - self.pos[a];
                    let len = d.length().max(1e-5);
                    if len < min {
                        let corr = d * ((len - min) / len * 0.5);
                        self.pos[a] += corr;
                        self.pos[b] -= corr;
                    }
                }
                for i in 0..self.pos.len() {
                    let r = self.radius[i];
                    let g = physics.ground_under(self.pos[i], 0.02, self.pos[i].y + 0.3);
                    if self.pos[i].y - r < g {
                        self.pos[i].y = g + r;
                        // Ground friction: bleed off sliding.
                        let v = self.pos[i] - self.prev[i];
                        self.prev[i].x = self.pos[i].x - v.x * 0.6;
                        self.prev[i].z = self.pos[i].z - v.z * 0.6;
                    }
                    let mut p = self.pos[i];
                    let (y0, y1) = (p.y - r, p.y + r);
                    if physics.depenetrate_cylinder(&mut p, r, y0, y1).is_some() {
                        self.pos[i] = p;
                    }
                }
            }
            for i in 0..self.pos.len() {
                motion = motion.max((self.pos[i] - self.prev[i]).length() / h);
            }
        }
        if motion < 0.08 {
            self.still += dt;
        } else {
            self.still = 0.0;
        }
    }

    /// Pose the animator's skeleton from the particles (call before `draw_skinned` with `model`).
    pub fn apply(&mut self, animator: &mut Animator) {
        self.overrides.clear();
        for s in &self.segments {
            let f = frame(self.pos[s.b] - self.pos[s.a], self.pos[s.twist.1] - self.pos[s.twist.0]);
            let rot = (f * s.frame0.inverse() * s.rot0).normalize();
            let world = Mat4::from_scale_rotation_translation(s.scale0, rot, self.pos[s.a]);
            self.overrides.push((s.node, self.model_inv * world));
        }
        animator.pose_with_overrides(&self.overrides);
    }
}
