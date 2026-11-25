//! Window, main loop and the `Engine` context handed to games.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
use dirgon_assets::AssetLoader;
use dirgon_core::{Input, KeyCode, Time, Transform};
use dirgon_render::{Camera, DrawInstance, FrameInput, Lighting, ModelId, PointLight, Renderer, RendererSettings, UiFrame};
use glam::{Mat4, Vec3};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{DeviceEvent, DeviceId, ElementState, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::PhysicalKey;
use winit::window::{CursorGrabMode, Fullscreen, Window, WindowId};

use crate::debug::{DebugDraw, Profiler};
use crate::scene::{MeshRenderer, Scene};

#[derive(Clone, Debug)]
pub struct AppConfig {
    pub title: String,
    pub width: u32,
    pub height: u32,
    pub renderer: RendererSettings,
    /// Save a screenshot at this frame, then keep running (or exit if `exit_after_frames`).
    pub screenshots: Vec<(u64, PathBuf)>,
    pub exit_after_frames: Option<u64>,
    /// Fixed simulation dt (deterministic captures). `None` = real time.
    pub fixed_dt: Option<f32>,
    /// Engine-managed mouse capture: grab on click, release on Escape. Games with menus
    /// turn this off and call [`Engine::set_cursor_captured`] themselves.
    pub auto_cursor: bool,
    /// Start in borderless fullscreen.
    pub fullscreen: bool,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            title: "Dirgon Engine".into(),
            width: 1600,
            height: 900,
            renderer: RendererSettings::default(),
            screenshots: Vec::new(),
            exit_after_frames: None,
            fixed_dt: None,
            auto_cursor: true,
            fullscreen: false,
        }
    }
}

pub struct Engine {
    pub window: Arc<Window>,
    pub renderer: Renderer,
    pub input: Input,
    pub time: Time,
    pub loader: AssetLoader,
    pub lighting: Lighting,
    pub debug: DebugDraw,
    pub profiler: Profiler,
    pub scene: Scene,
    pub camera: Camera,
    pub config: AppConfig,
    /// 2D overlay commands for this frame (HUD, menus).
    pub ui: UiFrame,
    /// Particles to draw this frame (the game owns simulation).
    pub particles: Vec<dirgon_render::Particle>,
    /// Particles drawn in the first-person overlay layer (muzzle flash on the weapon in hands).
    pub overlay_particles: Vec<dirgon_render::Particle>,
    /// Vertical field of view of the overlay layer (radians); independent of scope zoom.
    pub overlay_fov: f32,
    /// Point lights for this frame (cleared after rendering).
    pub lights: Vec<PointLight>,
    /// See [`AppConfig::auto_cursor`]; may be changed at runtime.
    pub auto_cursor: bool,
    draws: Vec<DrawInstance>,
    overlay: Vec<DrawInstance>,
    joints: Vec<Mat4>,
    quit: bool,
    cursor_captured: bool,
}

impl Engine {
    pub fn draw(&mut self, model: ModelId, transform: Mat4) {
        self.draws.push(DrawInstance::new(model, transform));
    }

    pub fn draw_skinned(&mut self, model: ModelId, transform: Mat4, joints: &[Mat4]) {
        let offset = self.joints.len() as u32;
        self.joints.extend_from_slice(joints);
        self.draws.push(DrawInstance { model, transform, joint_offset: offset });
    }

    /// Draw into the first-person overlay layer (depth cleared, `overlay_fov` projection).
    pub fn draw_overlay(&mut self, model: ModelId, transform: Mat4) {
        self.overlay.push(DrawInstance::new(model, transform));
    }

    pub fn light(&mut self, position: Vec3, range: f32, color: Vec3) {
        self.lights.push(PointLight { position, range, color });
    }

    pub fn quit(&mut self) {
        self.quit = true;
    }

    pub fn cursor_captured(&self) -> bool {
        self.cursor_captured
    }

    pub fn set_fullscreen(&mut self, on: bool) {
        self.window.set_fullscreen(on.then_some(Fullscreen::Borderless(None)));
    }

    pub fn is_fullscreen(&self) -> bool {
        self.window.fullscreen().is_some()
    }

    pub fn set_cursor_captured(&mut self, on: bool) {
        if on == self.cursor_captured {
            return;
        }
        if on {
            let ok = self
                .window
                .set_cursor_grab(CursorGrabMode::Locked)
                .or_else(|_| self.window.set_cursor_grab(CursorGrabMode::Confined))
                .is_ok();
            if !ok {
                log::warn!("cursor grab not supported; mouse look needs the window focused");
            }
            self.window.set_cursor_visible(false);
        } else {
            let _ = self.window.set_cursor_grab(CursorGrabMode::None);
            self.window.set_cursor_visible(true);
        }
        self.cursor_captured = on;
        self.input.cursor_captured = on;
    }

    pub fn screenshot(&mut self, path: impl Into<PathBuf>) {
        self.renderer.request_screenshot(path);
    }
}

pub trait Game: 'static {
    fn init(&mut self, engine: &mut Engine) -> Result<()>;
    fn update(&mut self, engine: &mut Engine);
    /// Called once per frame after `update`, for debug/UI strings shown in the title bar.
    fn status(&self) -> String {
        String::new()
    }
}

struct Runner<G: Game> {
    game: G,
    config: AppConfig,
    engine: Option<Engine>,
    last_frame: Instant,
    title_timer: f32,
    fps_frames: u32,
    failed: Option<anyhow::Error>,
}

impl<G: Game> Runner<G> {
    fn frame(&mut self, event_loop: &ActiveEventLoop) {
        let Some(e) = self.engine.as_mut() else { return };
        let now = Instant::now();
        let raw_dt = now.duration_since(self.last_frame).as_secs_f32();
        self.last_frame = now;
        e.time.advance(e.config.fixed_dt.unwrap_or(raw_dt));

        // Engine-level hotkeys.
        if e.auto_cursor && e.input.key_pressed(KeyCode::Escape) {
            e.set_cursor_captured(false);
        }
        if e.input.key_pressed(KeyCode::F3) {
            e.debug.enabled = !e.debug.enabled;
        }
        if e.input.key_pressed(KeyCode::F12) {
            let _ = std::fs::create_dir_all("screenshots");
            let name = format!("screenshots/dirgon_{}.png", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs());
            e.screenshot(name);
        }
        let frame_no = e.time.frame;
        for (f, path) in &e.config.screenshots {
            if *f == frame_no {
                e.renderer.request_screenshot(path.clone());
            }
        }

        let t_update = Instant::now();
        self.game.update(e);
        e.profiler.record("update", t_update.elapsed().as_secs_f64() * 1000.0);

        // Scene render system.
        let t_scene = Instant::now();
        let scene_draws: Vec<DrawInstance> = e
            .scene
            .query2::<MeshRenderer, Transform>()
            .filter(|(_, m, _)| m.visible)
            .map(|(_, m, t)| DrawInstance::new(m.model, t.matrix()))
            .collect();
        e.draws.extend(scene_draws);
        e.profiler.record("scene", t_scene.elapsed().as_secs_f64() * 1000.0);

        let input = FrameInput {
            camera: e.camera,
            draws: &e.draws,
            overlay: &e.overlay,
            overlay_particles: &e.overlay_particles,
            overlay_fov: e.overlay_fov,
            lights: &e.lights,
            joint_palette: &e.joints,
            lines: &e.debug.lines,
            lighting: &e.lighting,
            time: e.time.elapsed as f32,
            ui: &e.ui,
            particles: &e.particles,
        };
        let t_render = Instant::now();
        if let Err(err) = e.renderer.render(&input) {
            log::error!("render error: {err:#}");
        }
        e.profiler.record("render", t_render.elapsed().as_secs_f64() * 1000.0);
        e.draws.clear();
        e.overlay.clear();
        e.overlay_particles.clear();
        e.lights.clear();
        e.joints.clear();
        e.debug.clear();
        e.ui.clear();
        e.particles.clear();
        e.input.end_frame();
        if let Some(report) = e.profiler.end_frame() {
            let s = &e.renderer.stats;
            log::info!(
                "[profile] {report} | draws {} (+{} shadow) inst {} tris {:.2}M culled {} | tex {:.0} MB geo {:.0} MB",
                s.draw_calls,
                s.shadow_draw_calls,
                s.instances,
                s.triangles as f64 / 1e6,
                s.culled,
                s.texture_mb,
                s.geometry_mb
            );
        }

        self.fps_frames += 1;
        self.title_timer += raw_dt;
        if self.title_timer >= 0.5 {
            let fps = self.fps_frames as f32 / self.title_timer;
            let s = e.renderer.stats;
            e.window.set_title(&format!(
                "{} — {:.0} fps ({:.1} ms) | draws {} inst {} tris {:.1}M | {}",
                e.config.title,
                fps,
                1000.0 / fps.max(1e-3),
                s.draw_calls + s.shadow_draw_calls,
                s.instances,
                s.triangles as f64 / 1e6,
                self.game.status()
            ));
            self.title_timer = 0.0;
            self.fps_frames = 0;
        }

        if e.quit || e.config.exit_after_frames.is_some_and(|n| frame_no >= n) {
            event_loop.exit();
        }
    }
}

impl<G: Game> ApplicationHandler for Runner<G> {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.engine.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title(&self.config.title)
            .with_inner_size(LogicalSize::new(self.config.width, self.config.height))
            .with_fullscreen(self.config.fullscreen.then_some(Fullscreen::Borderless(None)));
        let window = match event_loop.create_window(attrs) {
            Ok(w) => Arc::new(w),
            Err(err) => {
                self.failed = Some(anyhow::anyhow!("creating window: {err}"));
                event_loop.exit();
                return;
            }
        };
        let renderer = match Renderer::new(window.clone(), self.config.renderer.clone()) {
            Ok(r) => r,
            Err(err) => {
                self.failed = Some(err);
                event_loop.exit();
                return;
            }
        };
        let mut engine = Engine {
            window,
            renderer,
            input: Input::default(),
            time: Time::default(),
            loader: AssetLoader::new(),
            lighting: Lighting::default(),
            debug: DebugDraw::default(),
            profiler: Profiler::default(),
            scene: Scene::new(),
            camera: Camera::look_at(Vec3::new(0.0, 2.0, 5.0), Vec3::ZERO, 60f32.to_radians()),
            config: self.config.clone(),
            ui: UiFrame::default(),
            particles: Vec::new(),
            overlay_particles: Vec::new(),
            overlay_fov: 62f32.to_radians(),
            lights: Vec::new(),
            auto_cursor: self.config.auto_cursor,
            draws: Vec::new(),
            overlay: Vec::new(),
            joints: Vec::new(),
            quit: false,
            cursor_captured: false,
        };
        let t = Instant::now();
        if let Err(err) = self.game.init(&mut engine) {
            self.failed = Some(err.context("game init"));
            event_loop.exit();
            return;
        }
        log::info!("game initialised in {:.2} s", t.elapsed().as_secs_f32());
        if engine.auto_cursor {
            engine.set_cursor_captured(true);
        }
        self.engine = Some(engine);
        self.last_frame = Instant::now();
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::RedrawRequested => self.frame(event_loop),
            _ => {}
        }
        let Some(e) = self.engine.as_mut() else { return };
        match event {
            WindowEvent::Resized(size) => e.renderer.resize(size.width, size.height),
            WindowEvent::Focused(f) => {
                e.input.window_focused = f;
                if !f {
                    e.input.release_all();
                    e.set_cursor_captured(false);
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                let pressed = event.state == ElementState::Pressed;
                if let PhysicalKey::Code(code) = event.physical_key {
                    if event.repeat {
                        if pressed {
                            e.input.on_key_repeat(code);
                        }
                    } else {
                        e.input.on_key(code, pressed);
                    }
                }
                if pressed
                    && let Some(t) = &event.text {
                        e.input.on_text(t);
                    }
            }
            WindowEvent::CursorMoved { position, .. } => {
                e.input.on_cursor_moved(position.x as f32, position.y as f32);
            }
            WindowEvent::MouseInput { state, button, .. } => {
                if e.auto_cursor && state == ElementState::Pressed && !e.cursor_captured {
                    e.set_cursor_captured(true);
                }
                e.input.on_mouse_button(button, state == ElementState::Pressed);
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let s = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32 / 40.0,
                };
                e.input.on_scroll(s);
            }
            _ => {}
        }
    }

    fn device_event(&mut self, _el: &ActiveEventLoop, _id: DeviceId, event: DeviceEvent) {
        if let (Some(e), DeviceEvent::MouseMotion { delta }) = (self.engine.as_mut(), event) {
            e.input.on_mouse_motion(delta.0 as f32, delta.1 as f32);
        }
    }

    fn about_to_wait(&mut self, _el: &ActiveEventLoop) {
        if let Some(e) = &self.engine {
            e.window.request_redraw();
        }
    }
}

/// Create the window and run `game` until the window closes.
pub fn run<G: Game>(config: AppConfig, game: G) -> Result<()> {
    let event_loop = EventLoop::new()?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut runner =
        Runner { game, config, engine: None, last_frame: Instant::now(), title_timer: 0.0, fps_frames: 0, failed: None };
    event_loop.run_app(&mut runner)?;
    match runner.failed {
        Some(e) => Err(e),
        None => Ok(()),
    }
}
