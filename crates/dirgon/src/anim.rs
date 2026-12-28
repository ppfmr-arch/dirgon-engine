//! Animation playback: pose blending and a speed-driven locomotion blend space
//! (idle → walk → run → sprint) with phase-synchronised cycles.

use dirgon_assets::{AnimationClip, ModelData, Pose, Skeleton};
use glam::Mat4;

pub struct Animator {
    pub skeleton: Skeleton,
    pub clips: Vec<AnimationClip>,
    pose: Pose,
    tmp: Pose,
    globals: Vec<Mat4>,
    joints: Vec<Mat4>,
}

impl Animator {
    /// Uses the first skin of the model. `None` if the model is not skinned.
    pub fn new(model: &ModelData) -> Option<Self> {
        if model.skins.is_empty() {
            return None;
        }
        let skeleton = Skeleton::from_model(model, 0);
        let pose = skeleton.rest.clone();
        Some(Self { tmp: pose.clone(), pose, skeleton, clips: model.animations.clone(), globals: Vec::new(), joints: Vec::new() })
    }

    pub fn clip(&self, name: &str) -> Option<usize> {
        self.clips.iter().position(|c| c.name == name)
    }

    pub fn joint_count(&self) -> usize {
        self.skeleton.joints.len()
    }

    /// Blend up to a handful of (clip, time, weight) layers; weights are normalised.
    pub fn evaluate(&mut self, layers: &[(usize, f32, f32)]) {
        let mut acc = 0.0;
        let mut first = true;
        for &(clip, time, w) in layers {
            if w <= 1e-4 {
                continue;
            }
            if first {
                self.pose.copy_from(&self.skeleton.rest);
                self.clips[clip].sample_looped(time, &mut self.pose);
                acc = w;
                first = false;
            } else {
                self.tmp.copy_from(&self.skeleton.rest);
                self.clips[clip].sample_looped(time, &mut self.tmp);
                acc += w;
                self.pose.blend_towards(&self.tmp, w / acc);
            }
        }
        if first {
            self.pose.copy_from(&self.skeleton.rest);
        }
        self.skeleton.joint_matrices(&self.pose, &mut self.globals, &mut self.joints);
    }

    /// Procedural aim on top of the evaluated pose: rotate each bone of `chain` (root → tip) so
    /// the next bone lies on the line to `target` (model space). `weight` blends it in.
    pub fn aim_chain(&mut self, chain: &[usize], target: glam::Vec3, weight: f32) {
        if chain.len() < 2 || weight <= 0.0 {
            return;
        }
        for k in 0..chain.len() - 1 {
            self.skeleton.globals(&self.pose, &mut self.globals);
            let (b, c) = (chain[k], chain[k + 1]);
            let pb = self.globals[b].w_axis.truncate();
            let pc = self.globals[c].w_axis.truncate();
            let cur = (pc - pb).normalize_or_zero();
            let want = (target - pb).normalize_or_zero();
            if cur == glam::Vec3::ZERO || want == glam::Vec3::ZERO {
                continue;
            }
            let delta = glam::Quat::IDENTITY.slerp(glam::Quat::from_rotation_arc(cur, want), weight.min(1.0));
            let (_, g_rot, _) = self.globals[b].to_scale_rotation_translation();
            let parent_rot = match self.skeleton.parents[b] {
                Some(p) => self.globals[p].to_scale_rotation_translation().1,
                None => glam::Quat::IDENTITY,
            };
            self.pose.rotation[b] = (parent_rot.inverse() * (delta * g_rot)).normalize();
        }
        self.skeleton.joint_matrices(&self.pose, &mut self.globals, &mut self.joints);
    }

    /// Extra rotation (model-space axis/angle) applied to a bone, e.g. leaning the spine to aim.
    pub fn rotate_bone(&mut self, bone: usize, rot: glam::Quat) {
        self.skeleton.globals(&self.pose, &mut self.globals);
        let (_, g_rot, _) = self.globals[bone].to_scale_rotation_translation();
        let parent_rot = match self.skeleton.parents[bone] {
            Some(p) => self.globals[p].to_scale_rotation_translation().1,
            None => glam::Quat::IDENTITY,
        };
        self.pose.rotation[bone] = (parent_rot.inverse() * (rot * g_rot)).normalize();
        self.skeleton.joint_matrices(&self.pose, &mut self.globals, &mut self.joints);
    }

    /// Two-bone IK in model space. 'pole' points into the desired bend plane.
    /// Reach is clamped inside the triangle limits to keep a stable elbow/knee.
    pub fn solve_limb(&mut self, chain: [usize; 3], target: glam::Vec3, pole: glam::Vec3) {
        use glam::Quat;
        let [a,b,c]=chain;
        let [root,mid,end]=chain.map(|id|self.node_global(id).w_axis.truncate());
        let upper=root.distance(mid);
        let lower=mid.distance(end);
        if upper.min(lower)<0.0005 {return;}
        let axis=(target-root).normalize_or((end-root).normalize_or(glam::Vec3::Y));
        let bend=(pole-axis*pole.dot(axis)).normalize_or(axis.any_orthonormal_vector());
        let length=target.distance(root).clamp((upper-lower).abs()+0.0001,upper+lower-0.0001);
        let along=(upper*upper+length*length-lower*lower)/(2.*length);
        let radius=(upper*upper-along*along).max(0.).sqrt();
        let elbow=axis*along+bend*radius;
        self.rotate_bone(a,Quat::from_rotation_arc((mid-root).normalize(),elbow.normalize()));
        let curr=(self.node_global(c).w_axis-self.node_global(b).w_axis).truncate();
        self.rotate_bone(b,Quat::from_rotation_arc(curr.normalize(),(axis*length-elbow).normalize()));
    }

    pub fn orient_bone(&mut self, bone:usize, model_rotation:glam::Quat) {
        let current=self.node_global(bone).to_scale_rotation_translation().1;
        self.rotate_bone(bone,(model_rotation*current.inverse()).normalize());
    }

    /// Blend a set of small local rotations relative to the bind pose in one hierarchy pass.
    pub fn rest_offsets(&mut self, changes:&[(usize,glam::Quat)]) {
        for &(id,q) in changes {
            self.pose.rotation[id]=(self.skeleton.rest.rotation[id]*q).normalize();
        }
        self.skeleton.joint_matrices(&self.pose, &mut self.globals, &mut self.joints);
    }

    /// Recompute globals from the current pose, replacing some nodes' model-space transforms
    /// (children of an overridden node follow it). Used by the ragdoll.
    pub fn pose_with_overrides(&mut self, overrides: &[(usize, Mat4)]) {
        let sk = &self.skeleton;
        self.globals.resize(sk.parents.len(), Mat4::IDENTITY);
        for &n in &sk.order {
            if let Some((_, m)) = overrides.iter().find(|(i, _)| *i == n) {
                self.globals[n] = *m;
                continue;
            }
            let local = Mat4::from_scale_rotation_translation(self.pose.scale[n], self.pose.rotation[n], self.pose.translation[n]);
            self.globals[n] = match sk.parents[n] {
                Some(p) => self.globals[p] * local,
                None => local,
            };
        }
        self.joints.clear();
        self.joints.extend(sk.joints.iter().zip(&sk.inverse_bind).map(|(&j, ib)| self.globals[j] * *ib));
    }

    /// Fast path when the IK graph supplies every skinned joint in model space.
    /// Supplemental skin transforms are already relative to bind pose.
    pub fn pose_skin(&mut self, nodes: &[(usize, Mat4)], supplemental: &[Mat4]) {
        let sk = &self.skeleton;
        debug_assert_eq!(nodes.len(), sk.joints.len());
        self.globals.resize(sk.parents.len(), Mat4::IDENTITY);
        for &(node, matrix) in nodes {
            self.globals[node] = matrix;
        }
        self.joints.clear();
        self.joints.reserve(nodes.len() + supplemental.len());
        self.joints.extend(sk.joints.iter().zip(&sk.inverse_bind).map(|(&j, ib)| self.globals[j] * *ib));
        self.joints.extend_from_slice(supplemental);
    }

    pub fn find_bone(&self, name: &str) -> Option<usize> {
        self.skeleton.find(name)
    }

    pub fn joint_matrices(&self) -> &[Mat4] {
        &self.joints
    }

    /// Model-space global matrix of a node after the last `evaluate` (e.g. hand bone for props).
    pub fn node_global(&self, node: usize) -> Mat4 {
        self.globals.get(node).copied().unwrap_or(Mat4::IDENTITY)
    }
}

/// Speed-driven locomotion blend space.
pub struct Locomotion {
    /// Clip indices: idle, walk, run, sprint.
    pub clips: [usize; 4],
    /// Natural ground speed of each clip (m/s) at playback rate 1. idle = 0.
    pub speeds: [f32; 4],
    pub phase: f32,
    pub idle_time: f32,
    /// Smoothed speed used for blending (avoids pops on sudden input).
    pub blend_speed: f32,
}

impl Locomotion {
    pub fn new(animator: &Animator, speeds: [f32; 3]) -> Option<Self> {
        Some(Self {
            clips: [animator.clip("idle")?, animator.clip("walk")?, animator.clip("run")?, animator.clip("sprint")?],
            speeds: [0.0, speeds[0], speeds[1], speeds[2]],
            phase: 0.0,
            idle_time: 0.0,
            blend_speed: 0.0,
        })
    }

    /// Advance and evaluate the pose for a character moving at `speed` m/s on the ground.
    pub fn update(&mut self, animator: &mut Animator, speed: f32, dt: f32) {
        self.blend_speed += (speed - self.blend_speed) * dirgon_core::damp_factor(10.0, dt);
        let s = self.blend_speed.max(0.0);
        let sp = self.speeds;
        // Segment and weight inside it.
        let (a, b, w) = if s <= sp[1] {
            (0, 1, (s / sp[1]).clamp(0.0, 1.0))
        } else if s <= sp[2] {
            (1, 2, (s - sp[1]) / (sp[2] - sp[1]))
        } else {
            (2, 3, ((s - sp[2]) / (sp[3] - sp[2])).clamp(0.0, 1.0))
        };
        let dur = |i: usize| animator.clips[self.clips[i]].duration.max(1e-3);
        self.idle_time += dt;
        if a == 0 {
            // idle ↔ walk: walk plays at a rate matched to the actual speed.
            let rate = (s / sp[1]).clamp(0.55, 1.3);
            self.phase = (self.phase + dt * rate / dur(1)).fract();
            let layers = [(self.clips[0], self.idle_time, 1.0 - w), (self.clips[1], self.phase * dur(1), w)];
            animator.evaluate(&layers);
        } else {
            let cycle = dur(a) + (dur(b) - dur(a)) * w;
            let natural = sp[a] + (sp[b] - sp[a]) * w;
            let rate = (s / natural.max(1e-3)).clamp(0.6, 1.5);
            self.phase = (self.phase + dt * rate / cycle).fract();
            let layers = [(self.clips[a], self.phase * dur(a), 1.0 - w), (self.clips[b], self.phase * dur(b), w)];
            animator.evaluate(&layers);
        }
    }
}
