/// Frame timing. `dt` is clamped so a debugger pause or hitch never explodes the simulation.
#[derive(Debug, Clone, Copy)]
pub struct Time {
    pub dt: f32,
    pub raw_dt: f32,
    pub elapsed: f64,
    pub frame: u64,
    pub time_scale: f32,
}

impl Default for Time {
    fn default() -> Self {
        Self { dt: 1.0 / 60.0, raw_dt: 1.0 / 60.0, elapsed: 0.0, frame: 0, time_scale: 1.0 }
    }
}

impl Time {
    pub const MAX_DT: f32 = 1.0 / 15.0;

    pub fn advance(&mut self, raw_dt: f32) {
        self.raw_dt = raw_dt;
        self.dt = raw_dt.min(Self::MAX_DT) * self.time_scale;
        self.elapsed += self.dt as f64;
        self.frame += 1;
    }
}
