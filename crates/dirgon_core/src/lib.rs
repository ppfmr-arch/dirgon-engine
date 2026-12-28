//! Dirgon Engine core: input, time, transforms, logging and math re-exports.
//! Everything here is renderer- and platform-agnostic apart from the winit key codes.

pub mod input;
pub mod time;
pub mod transform;

pub use glam;
pub use input::{Input, KeyCode, MouseButton, TouchPhase, TouchEvent};
pub use time::Time;
pub use transform::Transform;

/// Initialise logging once (env `RUST_LOG` overrides the default `info`).
pub fn init_logging() {
    let _ = env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info,wgpu_core=warn,wgpu_hal=warn,naga=warn"))
        .format_timestamp_millis()
        .try_init();
}

/// Exponential smoothing factor that is frame-rate independent.
/// `rate` is "how much of the remaining distance is covered per second" expressed as a decay speed.
#[inline]
pub fn damp_factor(rate: f32, dt: f32) -> f32 {
    1.0 - (-rate * dt).exp()
}

/// Shortest signed angle difference `b - a` wrapped to [-PI, PI].
#[inline]
pub fn angle_diff(a: f32, b: f32) -> f32 {
    let mut d = (b - a) % std::f32::consts::TAU;
    if d > std::f32::consts::PI {
        d -= std::f32::consts::TAU;
    } else if d < -std::f32::consts::PI {
        d += std::f32::consts::TAU;
    }
    d
}
