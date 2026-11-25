//! Skeletal animation: clip sampling, pose blending and joint-matrix evaluation (CPU).

use glam::{Mat4, Quat, Vec3};

use crate::model::{ModelData, NodeData};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Interpolation {
    Step,
    Linear,
    /// Tangents are dropped at import; sampled as linear between the key values.
    CubicSpline,
}

#[derive(Debug, Clone)]
pub enum ChannelValues {
    Translation(Vec<Vec3>),
    Rotation(Vec<Quat>),
    Scale(Vec<Vec3>),
}

impl ChannelValues {
    /// Cubic-spline outputs are stored as (in-tangent, value, out-tangent) triplets.
    pub(crate) fn cubic_keep_values(self) -> Self {
        fn mid<T: Copy>(v: Vec<T>) -> Vec<T> {
            v.as_chunks::<3>().0.iter().map(|c| c[1]).collect()
        }
        match self {
            Self::Translation(v) => Self::Translation(mid(v)),
            Self::Rotation(v) => Self::Rotation(mid(v)),
            Self::Scale(v) => Self::Scale(mid(v)),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Channel {
    pub node: usize,
    pub times: Vec<f32>,
    pub values: ChannelValues,
    pub interpolation: Interpolation,
}

#[derive(Debug, Clone)]
pub struct AnimationClip {
    pub name: String,
    pub duration: f32,
    pub channels: Vec<Channel>,
}

/// Local TRS for every node of a model.
#[derive(Debug, Clone)]
pub struct Pose {
    pub translation: Vec<Vec3>,
    pub rotation: Vec<Quat>,
    pub scale: Vec<Vec3>,
}

impl Pose {
    pub fn rest(nodes: &[NodeData]) -> Self {
        Self {
            translation: nodes.iter().map(|n| n.translation).collect(),
            rotation: nodes.iter().map(|n| n.rotation).collect(),
            scale: nodes.iter().map(|n| n.scale).collect(),
        }
    }

    pub fn copy_from(&mut self, o: &Pose) {
        self.translation.copy_from_slice(&o.translation);
        self.rotation.copy_from_slice(&o.rotation);
        self.scale.copy_from_slice(&o.scale);
    }

    /// self = lerp(self, other, w)
    pub fn blend_towards(&mut self, other: &Pose, w: f32) {
        if w <= 0.0 {
            return;
        }
        if w >= 1.0 {
            self.copy_from(other);
            return;
        }
        for i in 0..self.translation.len() {
            self.translation[i] = self.translation[i].lerp(other.translation[i], w);
            let mut b = other.rotation[i];
            if self.rotation[i].dot(b) < 0.0 {
                b = -b;
            }
            self.rotation[i] = self.rotation[i].lerp(b, w).normalize();
            self.scale[i] = self.scale[i].lerp(other.scale[i], w);
        }
    }
}

fn key_index(times: &[f32], t: f32) -> (usize, usize, f32) {
    let n = times.len();
    if n == 1 || t <= times[0] {
        return (0, 0, 0.0);
    }
    if t >= times[n - 1] {
        return (n - 1, n - 1, 0.0);
    }
    let i = times.partition_point(|&k| k <= t).saturating_sub(1).min(n - 2);
    let span = (times[i + 1] - times[i]).max(1e-6);
    (i, i + 1, ((t - times[i]) / span).clamp(0.0, 1.0))
}

impl AnimationClip {
    /// Writes the clip's channels at `time` (seconds, not wrapped) into `pose`.
    pub fn sample(&self, time: f32, pose: &mut Pose) {
        for ch in &self.channels {
            if ch.times.is_empty() || ch.node >= pose.translation.len() {
                continue;
            }
            let (a, b, mut f) = key_index(&ch.times, time);
            if ch.interpolation == Interpolation::Step {
                f = 0.0;
            }
            match &ch.values {
                ChannelValues::Translation(v) => pose.translation[ch.node] = v[a].lerp(v[b], f),
                ChannelValues::Scale(v) => pose.scale[ch.node] = v[a].lerp(v[b], f),
                ChannelValues::Rotation(v) => {
                    let (qa, mut qb) = (v[a], v[b]);
                    if qa.dot(qb) < 0.0 {
                        qb = -qb;
                    }
                    pose.rotation[ch.node] = qa.slerp(qb, f).normalize();
                }
            }
        }
    }

    /// Samples with looping.
    pub fn sample_looped(&self, time: f32, pose: &mut Pose) {
        let t = if self.duration > 0.0 { time.rem_euclid(self.duration) } else { 0.0 };
        self.sample(t, pose);
    }
}

/// Node hierarchy + one skin, ready to turn poses into GPU joint matrices.
#[derive(Debug, Clone)]
pub struct Skeleton {
    pub parents: Vec<Option<usize>>,
    /// Parents always come before children.
    pub order: Vec<usize>,
    pub joints: Vec<usize>,
    pub inverse_bind: Vec<Mat4>,
    pub rest: Pose,
    pub names: Vec<String>,
}

impl Skeleton {
    pub fn from_model(model: &ModelData, skin: usize) -> Self {
        let parents: Vec<Option<usize>> = model.nodes.iter().map(|n| n.parent).collect();
        let mut order = Vec::with_capacity(model.nodes.len());
        let mut stack: Vec<usize> = model.roots.iter().rev().copied().collect();
        // Include orphan nodes not reachable from the scene roots too.
        for i in (0..model.nodes.len()).rev() {
            if parents[i].is_none() && !model.roots.contains(&i) {
                stack.push(i);
            }
        }
        while let Some(n) = stack.pop() {
            order.push(n);
            for &c in model.nodes[n].children.iter().rev() {
                stack.push(c);
            }
        }
        let s = &model.skins[skin];
        Self {
            parents,
            order,
            joints: s.joints.clone(),
            inverse_bind: s.inverse_bind.clone(),
            rest: Pose::rest(&model.nodes),
            names: model.nodes.iter().map(|n| n.name.clone()).collect(),
        }
    }

    pub fn find(&self, name: &str) -> Option<usize> {
        self.names.iter().position(|n| n == name)
    }

    pub fn globals(&self, pose: &Pose, out: &mut Vec<Mat4>) {
        out.resize(self.parents.len(), Mat4::IDENTITY);
        for &n in &self.order {
            let local = Mat4::from_scale_rotation_translation(pose.scale[n], pose.rotation[n], pose.translation[n]);
            out[n] = match self.parents[n] {
                Some(p) => out[p] * local,
                None => local,
            };
        }
    }

    /// Model-space skinning matrices (joint global * inverse bind).
    pub fn joint_matrices(&self, pose: &Pose, scratch: &mut Vec<Mat4>, out: &mut Vec<Mat4>) {
        self.globals(pose, scratch);
        out.clear();
        out.extend(self.joints.iter().zip(&self.inverse_bind).map(|(&j, ib)| scratch[j] * *ib));
    }
}
