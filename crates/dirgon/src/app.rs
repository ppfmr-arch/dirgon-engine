//! Window, main loop and the `Engine` context handed to games.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
use dirgon_assets::AssetLoader;
use dirgon_core::{Input, KeyCode, Time, Transform};
use dirgon_render::{Camera, DrawInstance, FrameInput, Lighting, ModelId, PointLight, Renderer, RendererSettings, UiBlend, UiFrame};
use glam::{Mat4, Vec3};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{DeviceEvent, DeviceId, ElementState, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::PhysicalKey;
use winit::window::{CursorGrabMode, Fullscreen, Window, WindowId};

use crate::debug::{DebugDraw, Profiler};
use crate::intro::{GAME_FADE, Intro, Step};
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
    /// Play the engine intro ("DIRGON ENGINE", ~4.5 s, any key skips) before the game starts;
    /// `Game::init` runs while the finished logo is on screen. Never played in deterministic runs
    /// (`exit_after_frames`) or with `DIRGON_NO_INTRO=1`.
    pub intro: bool,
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
            intro: true,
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

    /// Replace the first-person layer, for example to preview loadout settings.
    pub fn clear_overlay(&mut self){
        self.overlay.clear();
        self.overlay_particles.clear();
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
    /// F3 overlay: frame rate of the last half second and its slowest frame (ms).
    shown_fps: f32,
    shown_worst_ms: f32,
    worst_ms: f32,
    overlay_font_tried: bool,
    /// Engine intro while it plays; the game is initialised at its `Step::Load`.
    intro: Option<Intro>,
    /// Seconds left of the fade from black into the game after the intro.
    game_fade: f32,
}

impl<G: Game> Runner<G> {
    /// Run `Game::init`; on failure stores the error and shuts down.
    fn init_game(&mut self, event_loop: &ActiveEventLoop) -> bool {
        let Some(e) = self.engine.as_mut() else { return false };
        let t = Instant::now();
        if let Err(err) = self.game.init(e) {
            self.failed = Some(err.context("game init"));
            self.engine = None;
            self.intro = None;
            event_loop.exit();
            return false;
        }
        log::info!("game initialised in {:.2} s", t.elapsed().as_secs_f32());
        true
    }

    /// The game takes over the window: grab the mouse if the engine manages it.
    fn start_game(&mut self) {
        if let Some(e) = self.engine.as_mut()
            && e.auto_cursor
        {
            e.set_cursor_captured(true);
        }
        self.last_frame = Instant::now();
    }

    fn intro_frame(&mut self, event_loop: &ActiveEventLoop) {
        let (Some(e), Some(intro)) = (self.engine.as_mut(), self.intro.as_mut()) else { return };
        let now = Instant::now();
        // Clamped so a hitch (or the blocking game init) never jumps over part of the animation.
        let dt = now.duration_since(self.last_frame).as_secs_f32().min(1.0 / 30.0);
        self.last_frame = now;
        if e.input.any_pressed() {
            intro.skip();
        }
        if e.input.key_pressed(KeyCode::F12) {
            e.screenshot(screenshot_name());
        }
        let step = intro.frame(dt, e.renderer.size(), &mut e.ui);
        let input = FrameInput {
            camera: e.camera,
            draws: &[],
            overlay: &[],
            overlay_particles: &[],
            overlay_fov: e.overlay_fov,
            lights: &[],
            joint_palette: &[],
            lines: &[],
            lighting: &e.lighting,
            time: 0.0,
            ui: &e.ui,
            particles: &[],
        };
        if let Err(err) = e.renderer.render(&input) {
            log::error!("render error: {err:#}");
        }
        e.ui.clear();
        e.input.end_frame();
        match step {
            Step::Play => {}
            Step::Load => {
                if self.init_game(event_loop) {
                    self.last_frame = Instant::now();
                }
            }
            Step::Done => {
                self.intro = None;
                self.game_fade = GAME_FADE;
                self.start_game();
            }
        }
    }

    fn frame(&mut self, event_loop: &ActiveEventLoop) {
        if self.intro.is_some() {
            self.intro_frame(event_loop);
            return;
        }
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
            e.screenshot(screenshot_name());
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
        if e.debug.enabled {
            if !self.overlay_font_tried && e.renderer.ui_font_count() == 0 {
                self.overlay_font_tried = true;
                match system_mono_font().map(|b| e.renderer.ui_add_font(&b)) {
                    Some(Ok(_)) => {}
                    other => log::warn!("debug overlay: no UI font ({:?})", other.map(|r| r.err())),
                }
            }
            debug_overlay(e, self.shown_fps, self.shown_worst_ms, &self.game.status());
        }
        if self.game_fade > 0.0 {
            let (w, h) = e.renderer.size();
            let a = (self.game_fade / GAME_FADE).clamp(0.0, 1.0);
            e.ui.set_blend(UiBlend::Alpha);
            e.ui.rect(glam::Vec2::ZERO, glam::Vec2::new(w as f32, h as f32), 0.0, [0.0, 0.0, 0.0, a * a * (3.0 - 2.0 * a)]);
            self.game_fade -= raw_dt.min(1.0 / 30.0);
        }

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
        self.worst_ms = self.worst_ms.max(raw_dt * 1000.0);
        if self.title_timer >= 0.5 {
            let fps = self.fps_frames as f32 / self.title_timer;
            (self.shown_fps, self.shown_worst_ms, self.worst_ms) = (fps, self.worst_ms, 0.0);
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

/// F3 panel: frame rate and time, CPU timings of the last frame, renderer statistics,
/// clock, camera and the game's `status()`.
fn debug_overlay(e: &mut Engine, fps: f32, worst_ms: f32, status: &str) {
    let s = e.renderer.stats;
    let (w, h) = e.renderer.size();
    let c = e.camera.position;
    let cpu = e.profiler.last_frame.iter().map(|(k, v)| format!("{k} {v:.2}")).collect::<Vec<_>>().join("  ");
    let mut lines = vec![
        format!("{fps:.0} fps   {:.2} ms   worst {worst_ms:.1} ms", 1000.0 / fps.max(1e-3)),
        format!("cpu ms   {cpu}   render cpu {:.2}", s.cpu_ms),
        format!("draws {} (+{} shadow)   inst {}   tris {:.2}M   culled {}", s.draw_calls, s.shadow_draw_calls, s.instances, s.triangles as f64 / 1e6, s.culled),
        format!("tex {:.0} MB   geo {:.0} MB   {w}x{h}", s.texture_mb, s.geometry_mb),
        format!("frame {}   t {:.1} s   dt {:.4}   scale {:.2}", e.time.frame, e.time.elapsed, e.time.dt, e.time.time_scale),
        format!("camera {:.2} {:.2} {:.2}   fov {:.0}", c.x, c.y, c.z, e.camera.fov_y.to_degrees()),
    ];
    lines.extend(status.split(['\n', '|']).map(str::trim).filter(|l| !l.is_empty()).map(str::to_owned));
    let k = (h as f32 / 1080.0).max(0.75);
    let (size, step) = (17.0 * k, 22.0 * k);
    e.ui.set_blend(UiBlend::Alpha);
    e.ui.rect(glam::Vec2::splat(8.0 * k), glam::Vec2::new(720.0 * k, step * lines.len() as f32 + 14.0 * k), 6.0 * k, [0.0, 0.0, 0.0, 0.62]);
    for (i, l) in lines.iter().enumerate() {
        let color = if i == 0 { [0.55, 1.0, 0.55, 1.0] } else { [1.0; 4] };
        e.ui.text(glam::Vec2::new(18.0 * k, 15.0 * k + step * i as f32), size, 0, l.as_str(), color, dirgon_render::Align::Left);
    }
}

fn screenshot_name() -> String {
    let _ = std::fs::create_dir_all("screenshots");
    format!("screenshots/dirgon_{}.png", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs())
}

/// A monospace system font for the overlay when the game loaded none.
fn system_mono_font() -> Option<Vec<u8>> {
    let matched = std::process::Command::new("fc-match").args(["--format=%{file}", "monospace"]).output().ok()
        .and_then(|o| String::from_utf8(o.stdout).ok());
    matched.into_iter().chain(["C:\\Windows\\Fonts\\consola.ttf".to_owned(), "/System/Library/Fonts/Menlo.ttc".to_owned()])
        .find_map(|p| std::fs::read(p.trim()).ok())
}

impl<G: Game> ApplicationHandler for Runner<G> {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.engine.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_visible(self.config.exit_after_frames.is_none())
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
        let engine = Engine {
            window,
            renderer,
            input: Input::default(),
            time: Time::default(),
            loader: AssetLoader::new(),
            lighting: Lighting::default(),
            // DIRGON_DEBUG=1 starts with the F3 overlay on.
            debug: DebugDraw { enabled: std::env::var_os("DIRGON_DEBUG").is_some_and(|v| v != "0"), ..Default::default() },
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
        self.engine = Some(engine);
        let intro = self.config.intro && self.config.exit_after_frames.is_none() && std::env::var_os("DIRGON_NO_INTRO").is_none_or(|v| v == "0");
        if intro {
            self.intro = Some(Intro::new());
            self.last_frame = Instant::now();
        } else if self.init_game(event_loop) {
            self.start_game();
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::RedrawRequested if self.config.exit_after_frames.is_none() => self.frame(event_loop),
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
                if e.auto_cursor && state == ElementState::Pressed && !e.cursor_captured && self.intro.is_none() {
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

    fn about_to_wait(&mut self, el: &ActiveEventLoop) {
        // Off-screen QA captures receive no redraw events on some window managers.
        if self.config.exit_after_frames.is_some() && self.engine.is_some() && !el.exiting() {
            self.frame(el);
            return;
        }
        if let Some(e) = &self.engine {
            e.window.request_redraw();
        }
    }
}

/// Create the window and run `game` until the window closes.
pub fn run<G: Game>(config: AppConfig, game: G) -> Result<()> {
    let event_loop = EventLoop::new()?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut runner = Runner {
        game,
        config,
        engine: None,
        last_frame: Instant::now(),
        title_timer: 0.0,
        fps_frames: 0,
        failed: None,
        shown_fps: 0.0,
        shown_worst_ms: 0.0,
        worst_ms: 0.0,
        overlay_font_tried: false,
        intro: None,
        game_fade: 0.0,
    };
    event_loop.run_app(&mut runner)?;
    match runner.failed {
        Some(e) => Err(e),
        None => Ok(()),
    }
}
