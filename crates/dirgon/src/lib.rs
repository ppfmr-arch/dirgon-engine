//! Dirgon Engine — facade crate. Games depend on this one crate.
//!
//! * [`app`] — window + main loop, drives a [`Game`].
//! * [`scene`] — entities with typed components (mini ECS).
//! * [`anim`] — animation playback and blending on top of `dirgon_assets::animation`.
//! * [`debug`] — debug line drawing and a frame profiler.
//!
//! [`run`] opens with the engine intro (the 3D title "DIRGON ENGINE"); see [`AppConfig::intro`].

pub mod anim;
pub mod app;
pub mod debug;
mod intro;
pub mod ragdoll;
pub mod scene;

#[cfg(target_os = "android")]
pub use app::{AndroidApp, run_android};
pub use app::{AppConfig, Engine, Game, run};
pub use dirgon_assets as assets;
pub use dirgon_audio as audio;
pub use dirgon_core as core;
pub use dirgon_core::{Input, KeyCode, MouseButton, Time, TouchEvent, TouchPhase, Transform, glam};
pub use dirgon_net as net;
pub use dirgon_physics as physics;
pub use dirgon_render as render;
