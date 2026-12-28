//! Build only the shadow batches actually due on this frame.
use crate::{CASCADES, culling::Cascade};
use dirgon_assets::Aabb;
use glam::Mat4;

#[derive(Default, Clone, Copy)]
pub(super) struct ShadowMask(u8);

impl ShadowMask {
    pub fn updated(due: [bool; CASCADES]) -> Self {
        let mut bits = 0;
        for (i, update) in due.into_iter().enumerate() {
            bits |= (update as u8) << i;
        }
        Self(bits)
    }

    #[inline]
    pub fn intersecting(self, cascades: &[Cascade], bounds: &Aabb) -> Self {
        let mut hits = 0;
        for c in self {
            hits |= (cascades[c].intersects_caster(bounds) as u8) << c;
        }
        Self(hits)
    }

    pub fn near_only(self) -> Self {
        Self(self.0 & 0b11)
    }

    pub fn is_empty(self) -> bool {
        self.0 == 0
    }
}

impl Iterator for ShadowMask {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<usize> {
        if self.0 == 0 {
            return None;
        }
        let index = self.0.trailing_zeros() as usize;
        self.0 &= self.0 - 1;
        Some(index)
    }
}

// sqrt is monotone. Take it once, after choosing the longest axis.
#[inline]
pub(super) fn lod_scale(m: &Mat4) -> f32 {
    m.x_axis
        .truncate()
        .length_squared()
        .max(m.y_axis.truncate().length_squared())
        .max(m.z_axis.truncate().length_squared())
        .sqrt()
}

#[test]
fn shadow_masks_retain_the_original_cascade_indices() {
    for bits in 0..(1 << CASCADES) {
        let due = std::array::from_fn(|i| bits & (1 << i) != 0);
        let mask = ShadowMask::updated(due);
        assert!(mask.eq((0..CASCADES).filter(|&i| due[i])));
        assert!(mask.near_only().eq((0..2).filter(|&i| due[i])));
    }
}
