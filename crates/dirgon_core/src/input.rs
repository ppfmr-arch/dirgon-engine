use std::collections::HashSet;

use glam::Vec2;
pub use winit::event::MouseButton;
pub use winit::keyboard::KeyCode;

/// Polled input state. The platform layer feeds events in; game code reads it once per frame.
#[derive(Default, Debug)]
pub struct Input {
    down: HashSet<KeyCode>,
    pressed: HashSet<KeyCode>,
    released: HashSet<KeyCode>,
    mouse_down: HashSet<MouseButton>,
    mouse_pressed: HashSet<MouseButton>,
    mouse_delta: Vec2,
    scroll: f32,
    pub cursor_captured: bool,
    pub window_focused: bool,
}

impl Input {
    pub fn key(&self, k: KeyCode) -> bool {
        self.down.contains(&k)
    }
    pub fn key_pressed(&self, k: KeyCode) -> bool {
        self.pressed.contains(&k)
    }
    pub fn key_released(&self, k: KeyCode) -> bool {
        self.released.contains(&k)
    }
    pub fn mouse(&self, b: MouseButton) -> bool {
        self.mouse_down.contains(&b)
    }
    pub fn mouse_pressed(&self, b: MouseButton) -> bool {
        self.mouse_pressed.contains(&b)
    }
    /// Raw mouse motion accumulated this frame (only while the cursor is captured).
    pub fn mouse_delta(&self) -> Vec2 {
        self.mouse_delta
    }
    pub fn scroll(&self) -> f32 {
        self.scroll
    }
    /// -1..1 axis from two keys.
    pub fn axis(&self, neg: KeyCode, pos: KeyCode) -> f32 {
        (self.key(pos) as i32 - self.key(neg) as i32) as f32
    }

    // ---- platform side -------------------------------------------------
    pub fn on_key(&mut self, k: KeyCode, is_down: bool) {
        if is_down {
            if self.down.insert(k) {
                self.pressed.insert(k);
            }
        } else if self.down.remove(&k) {
            self.released.insert(k);
        }
    }
    pub fn on_mouse_button(&mut self, b: MouseButton, is_down: bool) {
        if is_down {
            if self.mouse_down.insert(b) {
                self.mouse_pressed.insert(b);
            }
        } else {
            self.mouse_down.remove(&b);
        }
    }
    pub fn on_mouse_motion(&mut self, dx: f32, dy: f32) {
        if self.cursor_captured {
            self.mouse_delta += Vec2::new(dx, dy);
        }
    }
    pub fn on_scroll(&mut self, s: f32) {
        self.scroll += s;
    }
    /// Inject a synthetic mouse delta (autopilot / tests).
    pub fn inject_mouse_delta(&mut self, d: Vec2) {
        self.mouse_delta += d;
    }
    pub fn release_all(&mut self) {
        self.down.clear();
        self.mouse_down.clear();
    }
    pub fn end_frame(&mut self) {
        self.pressed.clear();
        self.released.clear();
        self.mouse_pressed.clear();
        self.mouse_delta = Vec2::ZERO;
        self.scroll = 0.0;
    }
}
