//! Arcade-but-physical vehicles: rigid body + ray-cast suspension per wheel, rear-wheel drive,
//! tyre forces limited by a friction circle (handbrake drifts), SAT collisions against the static
//! world and between vehicles.

use glam::{Mat3, Mat4, Quat, Vec2, Vec3};

use crate::{BoxCollider, PhysicsWorld};

#[derive(Clone, Debug)]
pub struct WheelSpec {
    /// Wheel centre at rest, model space (origin on the ground under the car, +Z forward).
    pub pos: Vec3,
    pub radius: f32,
    pub front: bool,
    /// On the model's +X side.
    pub left: bool,
}

#[derive(Clone, Debug)]
pub struct VehicleSpec {
    pub mass: f32,
    /// Body half extents (x width, y height, z length) and its centre in model space.
    pub half: Vec3,
    pub body_center: Vec3,
    pub com: Vec3,
    pub wheels: Vec<WheelSpec>,
    pub travel: f32,
    pub engine_force: f32,
    pub brake_force: f32,
    pub max_speed: f32,
    pub max_steer: f32,
    pub grip: f32,
}

impl VehicleSpec {
    /// Sensible defaults from dimensions and wheel layout.
    pub fn new(mass: f32, length: f32, width: f32, height: f32, wheels: Vec<WheelSpec>) -> Self {
        let r = wheels.first().map(|w| w.radius).unwrap_or(0.35);
        Self {
            mass,
            half: Vec3::new(width * 0.5, (height - r * 0.6) * 0.5, length * 0.5),
            body_center: Vec3::new(0.0, r * 0.6 + (height - r * 0.6) * 0.5, 0.0),
            com: Vec3::new(0.0, r + 0.15, 0.0),
            wheels,
            travel: 0.24,
            engine_force: mass * 6.2,
            brake_force: mass * 9.0,
            max_speed: 52.0,
            max_steer: 0.62,
            grip: 1.15,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct VehicleInput {
    /// -1 (brake/reverse) .. 1 (throttle)
    pub throttle: f32,
    /// -1 (left) .. 1 (right)
    pub steer: f32,
    pub handbrake: bool,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct WheelState {
    pub compression: f32,
    pub spin: f32,
    pub spin_vel: f32,
    pub grounded: bool,
    /// 0..1 how much the tyre slides (for skid sounds / marks).
    pub slip: f32,
    pub contact: Vec3,
}

#[derive(Clone, Debug)]
pub struct Vehicle {
    pub spec: VehicleSpec,
    /// Model origin (ground point under the body at rest).
    pub pos: Vec3,
    pub rot: Quat,
    pub vel: Vec3,
    pub ang_vel: Vec3,
    pub wheels: Vec<WheelState>,
    pub steer: f32,
    pub input: VehicleInput,
    pub asleep: bool,
    /// Largest impact speed this frame (for damage / sounds).
    pub impact: f32,
    idle_time: f32,
}

const G: f32 = 19.0;

impl Vehicle {
    pub fn new(spec: VehicleSpec, pos: Vec3, yaw: f32) -> Self {
        let n = spec.wheels.len();
        Self {
            spec,
            pos,
            rot: Quat::from_rotation_y(yaw),
            vel: Vec3::ZERO,
            ang_vel: Vec3::ZERO,
            wheels: vec![WheelState::default(); n],
            steer: 0.0,
            input: VehicleInput::default(),
            asleep: true,
            impact: 0.0,
            idle_time: 0.0,
        }
    }

    pub fn forward(&self) -> Vec3 {
        self.rot * Vec3::Z
    }
    pub fn up(&self) -> Vec3 {
        self.rot * Vec3::Y
    }
    pub fn yaw(&self) -> f32 {
        let f = self.forward();
        f.x.atan2(f.z)
    }
    /// Signed forward speed (m/s).
    pub fn speed(&self) -> f32 {
        self.vel.dot(self.forward())
    }
    pub fn matrix(&self) -> Mat4 {
        Mat4::from_rotation_translation(self.rot, self.pos)
    }
    fn com_world(&self) -> Vec3 {
        self.pos + self.rot * self.spec.com
    }

    pub fn wake(&mut self) {
        self.asleep = false;
        self.idle_time = 0.0;
    }

    /// Yaw-aligned box of the body (for collisions and character blocking).
    pub fn collider(&self) -> BoxCollider {
        let c = self.pos + self.rot * self.spec.body_center;
        BoxCollider { center: c, half: self.spec.half, yaw: self.yaw(), tag: 100 }
    }

    /// World matrix of wheel `i` for rendering (suspension, steering and spin included).
    pub fn wheel_matrix(&self, i: usize) -> Mat4 {
        let w = &self.spec.wheels[i];
        let st = &self.wheels[i];
        let offset = Vec3::Y * (st.compression - self.spec.travel * 0.5);
        let steer = if w.front { self.steer } else { 0.0 };
        let mut m = Mat4::from_rotation_translation(self.rot, self.pos)
            * Mat4::from_translation(w.pos + offset)
            * Mat4::from_rotation_y(-steer)
            * Mat4::from_rotation_x(st.spin);
        if !w.left {
            m *= Mat4::from_rotation_y(std::f32::consts::PI);
        }
        m
    }

    fn inv_inertia_world(&self) -> Mat3 {
        let h = self.spec.half * 2.0;
        let m = self.spec.mass;
        let i = Vec3::new(m / 12.0 * (h.y * h.y + h.z * h.z), m / 12.0 * (h.x * h.x + h.z * h.z), m / 12.0 * (h.x * h.x + h.y * h.y)) * 1.3;
        let r = Mat3::from_quat(self.rot);
        r * Mat3::from_diagonal(Vec3::ONE / i) * r.transpose()
    }

    pub fn step(&mut self, world: &PhysicsWorld, dt: f32) {
        self.impact = 0.0;
        let active = self.input.throttle.abs() > 0.01 || self.input.handbrake || self.vel.length_squared() > 0.01 || self.ang_vel.length_squared() > 0.01;
        if !active {
            self.idle_time += dt;
            if self.idle_time > 1.0 {
                self.asleep = true;
            }
        } else {
            self.idle_time = 0.0;
            self.asleep = false;
        }
        if self.asleep {
            self.vel = Vec3::ZERO;
            self.ang_vel = Vec3::ZERO;
            return;
        }
        // Steering: speed sensitive and smoothed.
        let speed = self.speed().abs();
        let limit = self.spec.max_steer / (1.0 + speed * 0.045);
        let target = self.input.steer * limit;
        self.steer += (target - self.steer) * (1.0 - (-8.0 * dt).exp());
        let substeps = 4;
        let h = dt / substeps as f32;
        for _ in 0..substeps {
            self.substep(world, h);
        }
        self.collide_world(world);
        for (i, w) in self.spec.wheels.iter().enumerate() {
            let st = &mut self.wheels[i];
            st.spin = (st.spin + st.spin_vel * dt).rem_euclid(std::f32::consts::TAU);
            let _ = w;
        }
    }

    fn substep(&mut self, world: &PhysicsWorld, dt: f32) {
        let m = self.spec.mass;
        let up = self.up();
        let fwd = self.forward();
        let com = self.com_world();
        let n_wheels = self.spec.wheels.len() as f32;
        let k = m * G / n_wheels / (self.spec.travel * 0.5);
        let c = 2.0 * 0.35 * (k * m / n_wheels).sqrt();
        let mut force = Vec3::new(0.0, -G * m, 0.0);
        let mut torque = Vec3::ZERO;
        let v_f = self.vel.dot(fwd);
        let drive_wheels = self.spec.wheels.iter().filter(|w| !w.front).count().max(1) as f32;
        let speed_factor = (1.0 - (v_f.abs() / self.spec.max_speed).powi(2)).max(0.0);
        for i in 0..self.spec.wheels.len() {
            let w = self.spec.wheels[i].clone();
            let mount = self.pos + self.rot * (w.pos + Vec3::Y * (self.spec.travel * 0.5));
            let max_len = self.spec.travel + w.radius;
            let hit = world.raycast_static(mount, -up, max_len, 0.0);
            let st = &mut self.wheels[i];
            let Some(hit) = hit else {
                st.grounded = false;
                st.compression = 0.0;
                st.slip = 0.0;
                st.spin_vel *= 0.99;
                continue;
            };
            let compression = (max_len - hit.distance).clamp(0.0, self.spec.travel + 0.05);
            let comp_vel = (compression - st.compression) / dt;
            st.compression = compression;
            st.grounded = true;
            st.contact = hit.point;
            let n_force = (k * compression + c * comp_vel).max(0.0);
            let normal = hit.normal;
            // Tyre frame on the contact plane.
            let steer = if w.front { self.steer } else { 0.0 };
            let wf = self.rot * (Quat::from_rotation_y(-steer) * Vec3::Z);
            let f = (wf - normal * wf.dot(normal)).normalize_or_zero();
            let s = normal.cross(f).normalize_or_zero();
            let r = hit.point - com;
            let v = self.vel + self.ang_vel.cross(r);
            let vf = v.dot(f);
            let vs = v.dot(s);
            // Longitudinal.
            let mut f_long = 0.0;
            let thr = self.input.throttle;
            if !w.front {
                if thr > 0.0 && v_f > -0.5 || thr < 0.0 && v_f < 0.5 {
                    // Drive (forward) or reverse when nearly stopped.
                    let rev = if thr < 0.0 { 0.45 } else { 1.0 };
                    f_long += thr * self.spec.engine_force * rev * speed_factor / drive_wheels;
                }
            }
            let braking = thr > 0.0 && v_f < -0.5 || thr < 0.0 && v_f > 0.5;
            if braking {
                f_long -= vf.signum() * thr.abs() * self.spec.brake_force / n_wheels;
            }
            let handbrake = self.input.handbrake && !w.front;
            if handbrake {
                f_long -= vf.clamp(-1.0, 1.0) * self.spec.brake_force * 0.6 / drive_wheels;
            }
            f_long -= vf * 35.0; // rolling resistance
            // Lateral.
            let stiffness = m * 9.0 / n_wheels;
            let mut f_lat = -vs * stiffness;
            let mu = self.spec.grip * if handbrake { 0.38 } else { 1.0 };
            let max_f = mu * n_force;
            let total = Vec2::new(f_long, f_lat);
            let mag = total.length();
            st.slip = if mag > max_f && max_f > 0.0 { ((mag - max_f) / mag).min(1.0) } else { 0.0 };
            if mag > max_f && mag > 0.0 {
                let k2 = max_f / mag;
                f_long *= k2;
                f_lat *= k2;
            }
            if st.slip < 0.05 {
                st.slip = (vs.abs() / 8.0).min(1.0) * 0.5;
            }
            let fv = normal * n_force + f * f_long + s * f_lat;
            force += fv;
            torque += r.cross(fv);
            st.spin_vel = if handbrake { 0.0 } else { vf / w.radius };
        }
        // Aerodynamic drag.
        force -= self.vel * self.vel.length() * 0.42;
        self.vel += force / m * dt;
        self.ang_vel += self.inv_inertia_world() * torque * dt;
        self.ang_vel *= 1.0 - (1.5 * dt).min(1.0);
        // Integrate around the centre of mass.
        let com0 = self.com_world();
        let com1 = com0 + self.vel * dt;
        let dq = Quat::from_scaled_axis(self.ang_vel * dt);
        self.rot = (dq * self.rot).normalize();
        self.pos = com1 - self.rot * self.spec.com;
        // Never sink through the ground plane.
        let low = self.pos.y + (self.rot * Vec3::Y).y * 0.0;
        if low < world.ground_height - 0.5 {
            self.pos.y = world.ground_height;
            self.vel.y = self.vel.y.max(0.0);
        }
        // Self-right when flipped and slow.
        if self.up().y < 0.2 && self.vel.length() < 1.0 {
            let target = Quat::from_rotation_y(self.yaw());
            self.rot = self.rot.slerp(target, (2.0 * dt).min(1.0));
        }
    }

    /// Push the body out of static boxes (SAT on the ground plane) and apply impulses.
    fn collide_world(&mut self, world: &PhysicsWorld) {
        let mut cands = Vec::new();
        let me = self.collider();
        let r = me.footprint_radius() + 0.5;
        world.query_public(Vec2::new(me.center.x, me.center.z) - r, Vec2::new(me.center.x, me.center.z) + r, &mut cands);
        for id in cands {
            let b = world.boxes[id as usize];
            let me = self.collider();
            if b.top() <= me.bottom() + 0.18 || b.bottom() >= me.top() {
                continue;
            }
            if let Some((n, depth, point)) = sat_2d(&me, &b) {
                self.resolve(n, depth, point, None);
            }
        }
    }

    /// Positional correction + impulse along `n` (pointing out of the other object, towards self).
    fn resolve(&mut self, n: Vec3, depth: f32, point: Vec3, other_vel: Option<Vec3>) {
        self.wake();
        self.pos += n * depth;
        let com = self.com_world();
        let r = point - com;
        let v = self.vel + self.ang_vel.cross(r) - other_vel.unwrap_or(Vec3::ZERO);
        let vn = v.dot(n);
        if vn >= 0.0 {
            return;
        }
        self.impact = self.impact.max(-vn);
        let e = 0.15;
        let inv_i = self.inv_inertia_world();
        let rn = r.cross(n);
        let denom = 1.0 / self.spec.mass + n.dot((inv_i * rn).cross(r));
        let j = -(1.0 + e) * vn / denom;
        let imp = n * j;
        self.vel += imp / self.spec.mass;
        self.ang_vel += inv_i * r.cross(imp) * 0.6;
        // Tangential friction.
        let vt = v - n * vn;
        self.vel -= vt * 0.12;
    }
}

/// Collide every pair of vehicles.
pub fn collide_vehicles(vehicles: &mut [Vehicle]) {
    let n = vehicles.len();
    for i in 0..n {
        for j in (i + 1)..n {
            let (l, r) = vehicles.split_at_mut(j);
            collide_pair(&mut l[i], &mut r[0]);
        }
    }
}

/// Collide two vehicles; the correction is shared by mass ratio. Returns the impact speed.
pub fn collide_pair(a: &mut Vehicle, b: &mut Vehicle) -> f32 {
    if a.asleep && b.asleep {
        return 0.0;
    }
    let ca = a.collider();
    let cb = b.collider();
    if (ca.center - cb.center).length() > ca.footprint_radius() + cb.footprint_radius() {
        return 0.0;
    }
    let Some((nrm, depth, point)) = sat_2d(&ca, &cb) else { return 0.0 };
    let rel = (a.vel - b.vel).dot(nrm).min(0.0).abs();
    let (ma, mb) = (a.spec.mass, b.spec.mass);
    let wa = mb / (ma + mb);
    let va = a.vel;
    let vb = b.vel;
    a.resolve(nrm, depth * wa, point, Some(vb * 0.5));
    b.resolve(-nrm, depth * (1.0 - wa), point, Some(va * 0.5));
    rel
}

/// 2D separating-axis test between two yaw boxes. Returns (normal from `b` to `a`, depth, contact).
pub fn sat_2d(a: &BoxCollider, b: &BoxCollider) -> Option<(Vec3, f32, Vec3)> {
    let axes = |c: &BoxCollider| {
        let (s, co) = c.yaw.sin_cos();
        [Vec2::new(co, -s), Vec2::new(s, co)] // local X and Z in world XZ
    };
    let corners = |c: &BoxCollider| {
        let [ax, az] = axes(c);
        let ctr = Vec2::new(c.center.x, c.center.z);
        [
            ctr + ax * c.half.x + az * c.half.z,
            ctr - ax * c.half.x + az * c.half.z,
            ctr - ax * c.half.x - az * c.half.z,
            ctr + ax * c.half.x - az * c.half.z,
        ]
    };
    let ca = corners(a);
    let cb = corners(b);
    let mut best = (f32::MAX, Vec2::ZERO);
    for axis in axes(a).into_iter().chain(axes(b)) {
        let proj = |cs: &[Vec2; 4]| {
            let mut mn = f32::MAX;
            let mut mx = f32::MIN;
            for c in cs {
                let d = c.dot(axis);
                mn = mn.min(d);
                mx = mx.max(d);
            }
            (mn, mx)
        };
        let (a0, a1) = proj(&ca);
        let (b0, b1) = proj(&cb);
        let overlap = a1.min(b1) - a0.max(b0);
        if overlap <= 0.0 {
            return None;
        }
        if overlap < best.0 {
            // Orient from b to a.
            let dir = if (a0 + a1) * 0.5 > (b0 + b1) * 0.5 { axis } else { -axis };
            best = (overlap, dir);
        }
    }
    // Contact: the deepest corner of either box inside the other, else the midpoint.
    let inside = |p: Vec2, c: &BoxCollider| {
        let [ax, az] = axes(c);
        let d = p - Vec2::new(c.center.x, c.center.z);
        d.dot(ax).abs() <= c.half.x && d.dot(az).abs() <= c.half.z
    };
    let mut pts: Vec<Vec2> = ca.iter().copied().filter(|p| inside(*p, b)).chain(cb.iter().copied().filter(|p| inside(*p, a))).collect();
    if pts.is_empty() {
        pts.push((Vec2::new(a.center.x, a.center.z) + Vec2::new(b.center.x, b.center.z)) * 0.5);
    }
    let p = pts.iter().fold(Vec2::ZERO, |s, q| s + *q) / pts.len() as f32;
    let y = (a.center.y.max(b.bottom()) + a.center.y.min(b.top())) * 0.5;
    Some((Vec3::new(best.1.x, 0.0, best.1.y), best.0, Vec3::new(p.x, y, p.y)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_car(pos: Vec3) -> Vehicle {
        let r = 0.36;
        let wheels = vec![
            WheelSpec { pos: Vec3::new(0.75, r, 1.5), radius: r, front: true, left: true },
            WheelSpec { pos: Vec3::new(-0.75, r, 1.5), radius: r, front: true, left: false },
            WheelSpec { pos: Vec3::new(0.75, r, -1.4), radius: r, front: false, left: true },
            WheelSpec { pos: Vec3::new(-0.75, r, -1.4), radius: r, front: false, left: false },
        ];
        let mut v = Vehicle::new(VehicleSpec::new(1500.0, 5.0, 1.9, 1.45, wheels), pos, 0.0);
        v.wake();
        v
    }

    #[test]
    fn settles_on_suspension() {
        let w = PhysicsWorld::new();
        let mut v = test_car(Vec3::new(0.0, 0.3, 0.0));
        for _ in 0..240 {
            v.step(&w, 1.0 / 60.0);
        }
        assert!(v.pos.y.abs() < 0.2, "y = {}", v.pos.y);
        assert!(v.up().y > 0.99);
        assert!(v.wheels.iter().all(|w| w.grounded));
    }

    #[test]
    fn accelerates_and_steers() {
        let w = PhysicsWorld::new();
        let mut v = test_car(Vec3::ZERO);
        for _ in 0..60 {
            v.step(&w, 1.0 / 60.0);
        }
        v.input.throttle = 1.0;
        for _ in 0..240 {
            v.step(&w, 1.0 / 60.0);
        }
        let s = v.speed();
        assert!(s > 15.0, "speed after 4 s = {s}");
        assert!(v.pos.z > 20.0);
        let yaw0 = v.yaw();
        v.input.steer = 1.0;
        for _ in 0..60 {
            v.step(&w, 1.0 / 60.0);
        }
        assert!((v.yaw() - yaw0).abs() > 0.2, "turned {}", v.yaw() - yaw0);
        assert!(v.up().y > 0.9, "rolled over");
    }

    #[test]
    fn stops_at_wall() {
        let mut w = PhysicsWorld::new();
        w.add_box(BoxCollider::from_min_max(Vec3::new(-10.0, 0.0, 30.0), Vec3::new(10.0, 5.0, 32.0)));
        let mut v = test_car(Vec3::ZERO);
        v.input.throttle = 1.0;
        for _ in 0..600 {
            v.step(&w, 1.0 / 60.0);
        }
        assert!(v.pos.z + 2.5 < 30.3, "z = {}", v.pos.z);
    }
}
