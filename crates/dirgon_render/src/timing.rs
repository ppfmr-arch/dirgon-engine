//! Optional encoder timestamps. Each submitted command buffer can complete several frames later.
use std::sync::{
    Arc,
    atomic::{AtomicU8, Ordering},
};
use wgpu::{Buffer, BufferUsages as Usage, CommandEncoder, Device, Features};

/// Cumulative times for completed GPU samples since renderer creation.
/// Sampling never waits for a buffer. Frames still in flight are not included.
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuTimings {
    pub samples: u64,
    pub total_ms: f64,
    pub max_ms: f64,
    /// All readback slots were busy.
    pub skipped: u64,
    /// Failed mappings or non-increasing timestamps.
    pub invalid: u64,
}

impl GpuTimings {
    fn record(&mut self, pair: Option<[u64; 2]>, ns_per_tick: f32) {
        let Some(delta) = pair.and_then(|[a, b]| b.checked_sub(a)).filter(|&d| d > 0) else {
            self.invalid += 1;
            return;
        };
        let ms = delta as f64 * ns_per_tick as f64 * 1e-6;
        self.samples += 1;
        self.total_ms += ms;
        self.max_ms = self.max_ms.max(ms);
    }
}

pub(super) fn features(enabled: bool, available: Features) -> Features {
    let required = Features::TIMESTAMP_QUERY | Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
    if enabled && available.contains(required) {
        required
    } else {
        Features::empty()
    }
}

const FREE: u8 = 0;
const PENDING: u8 = 1;
const READY: u8 = 2;
const FAILED: u8 = 3;
const SIZE: u64 = 2 * wgpu::QUERY_SIZE as u64;

pub(super) struct Timer {
    pub stats: GpuTimings,
    period: f32,
    queries: wgpu::QuerySet,
    resolve: Buffer,
    slots: [(Buffer, Arc<AtomicU8>); 4],
    active: Option<usize>,
}

impl Timer {
    pub fn new(device: &Device, period: f32) -> Option<Self> {
        if features(true, device.features()).is_empty() || !period.is_finite() || period <= 0. {
            return None;
        }
        let buffer = |usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("frame timestamps"),
                size: SIZE,
                usage,
                mapped_at_creation: false,
            })
        };
        Some(Self {
            stats: GpuTimings::default(),
            period,
            queries: device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("frame"),
                ty: wgpu::QueryType::Timestamp,
                count: 2,
            }),
            resolve: buffer(Usage::QUERY_RESOLVE | Usage::COPY_SRC),
            slots: std::array::from_fn(|_| {
                (
                    buffer(Usage::COPY_DST | Usage::MAP_READ),
                    Arc::new(AtomicU8::new(FREE)),
                )
            }),
            active: None,
        })
    }

    pub fn begin(&mut self, encoder: &mut CommandEncoder) {
        // Queue submissions drive map callbacks. Only read after the callback signalled success.
        for (i, (buffer, flag)) in self.slots.iter().enumerate() {
            match flag.load(Ordering::Acquire) {
                PENDING => continue,
                READY => {
                    let pair = buffer
                        .slice(..)
                        .get_mapped_range()
                        .ok()
                        .map(|bytes| bytemuck::pod_read_unaligned(&bytes));
                    buffer.unmap();
                    self.stats.record(pair, self.period);
                }
                FAILED => self.stats.invalid += 1,
                _ => {}
            }
            flag.store(FREE, Ordering::Relaxed);
            self.active.get_or_insert(i);
        }
        if self.active.is_some() {
            encoder.write_timestamp(&self.queries, 0);
        } else {
            self.stats.skipped += 1;
        }
    }

    pub fn end(&mut self, encoder: &mut CommandEncoder) {
        let Some(i) = self.active.take() else { return };
        let (readback, flag) = &self.slots[i];
        encoder.write_timestamp(&self.queries, 1);
        encoder.resolve_query_set(&self.queries, 0..2, &self.resolve, 0);
        encoder.copy_buffer_to_buffer(&self.resolve, 0, readback, 0, SIZE);
        flag.store(PENDING, Ordering::Relaxed);
        let done = Arc::clone(flag);
        encoder.map_buffer_on_submit(readback, wgpu::MapMode::Read, .., move |result| {
            done.store(
                if result.is_ok() { READY } else { FAILED },
                Ordering::Release,
            );
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn timing_requires_both_features_and_an_opt_in() {
        let both = Features::TIMESTAMP_QUERY | Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
        assert!(features(false, both).is_empty());
        assert!(features(true, Features::TIMESTAMP_QUERY).is_empty());
        assert_eq!(features(true, both), both);
    }
    #[test]
    fn only_increasing_samples_contribute_to_times() {
        let mut s = GpuTimings::default();
        for pair in [
            None,
            Some([1, 0]),
            Some([5, 5]),
            Some([0, 8_000_000]),
            Some([u64::MAX - 4_000_000, u64::MAX]),
        ] {
            s.record(pair, 0.25);
        }
        assert_eq!((s.samples, s.invalid, s.total_ms, s.max_ms), (2, 3, 3., 2.));
    }
}
