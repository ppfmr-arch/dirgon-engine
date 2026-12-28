//! Debug drawing and lightweight CPU profiling.

use std::collections::BTreeMap;
use std::time::Instant;

use dirgon_render::LineVertex;
use glam::Vec3;

#[derive(Default)]
pub struct DebugDraw {
    pub enabled: bool,
    pub lines: Vec<LineVertex>,
}

impl DebugDraw {
    pub fn line(&mut self, a: Vec3, b: Vec3, color: [f32; 4]) {
        if !self.enabled {
            return;
        }
        self.lines.push(LineVertex { position: a.to_array(), color });
        self.lines.push(LineVertex { position: b.to_array(), color });
    }

    pub fn cross(&mut self, p: Vec3, size: f32, color: [f32; 4]) {
        self.line(p - Vec3::X * size, p + Vec3::X * size, color);
        self.line(p - Vec3::Y * size, p + Vec3::Y * size, color);
        self.line(p - Vec3::Z * size, p + Vec3::Z * size, color);
    }

    pub fn circle(&mut self, c: Vec3, r: f32, color: [f32; 4]) {
        let n = 24;
        for i in 0..n {
            let a0 = i as f32 / n as f32 * std::f32::consts::TAU;
            let a1 = (i + 1) as f32 / n as f32 * std::f32::consts::TAU;
            self.line(c + Vec3::new(a0.cos(), 0.0, a0.sin()) * r, c + Vec3::new(a1.cos(), 0.0, a1.sin()) * r, color);
        }
    }

    pub fn clear(&mut self) {
        self.lines.clear();
    }
}

/// Named CPU timings averaged over a window, printed periodically.
pub struct Profiler {
    current: BTreeMap<&'static str, f64>,
    accum: BTreeMap<&'static str, f64>,
    frames: u32,
    last_report: Instant,
    pub report_every_s: f32,
    pub last_summary: String,
    /// Timings of the last finished frame (shown by the F3 overlay).
    pub last_frame: BTreeMap<&'static str, f64>,
}

impl Default for Profiler {
    fn default() -> Self {
        Self {
            current: BTreeMap::new(),
            accum: BTreeMap::new(),
            frames: 0,
            last_report: Instant::now(),
            report_every_s: 5.0,
            last_summary: String::new(),
            last_frame: BTreeMap::new(),
        }
    }
}

impl Profiler {
    pub fn scope<R>(&mut self, name: &'static str, f: impl FnOnce() -> R) -> R {
        let t = Instant::now();
        let r = f();
        *self.current.entry(name).or_default() += t.elapsed().as_secs_f64() * 1000.0;
        r
    }

    pub fn record(&mut self, name: &'static str, ms: f64) {
        *self.current.entry(name).or_default() += ms;
    }

    /// Returns a summary string when a report period elapsed.
    pub fn end_frame(&mut self) -> Option<String> {
        std::mem::swap(&mut self.last_frame, &mut self.current);
        self.current.clear();
        for (&k, &v) in &self.last_frame {
            *self.accum.entry(k).or_default() += v;
        }
        self.frames += 1;
        if self.last_report.elapsed().as_secs_f32() < self.report_every_s {
            return None;
        }
        let n = self.frames.max(1) as f64;
        let s = self.accum.iter().map(|(k, v)| format!("{k} {:.2}ms", v / n)).collect::<Vec<_>>().join(" | ");
        self.accum.clear();
        self.frames = 0;
        self.last_report = Instant::now();
        self.last_summary = s.clone();
        Some(s)
    }
}
