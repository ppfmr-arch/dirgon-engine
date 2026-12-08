use std::collections::HashSet;

use glam::Vec2;
pub use winit::event::MouseButton;
pub use winit::keyboard::KeyCode;

/// Polled input state. The platform layer feeds events in; game code reads it once per frame.
#[derive(Default, Debug)]
pub struct Input {
    down: HashSet<KeyCode>,
    pressed: HashSet<KeyCode>,
    /// Pressed this frame, including OS key-repeat events (text editing, menu navigation).
    repeated: HashSet<KeyCode>,
    released: HashSet<KeyCode>,
    mouse_down: HashSet<MouseButton>,
    mouse_pressed: HashSet<MouseButton>,
    mouse_released: HashSet<MouseButton>,
    mouse_delta: Vec2,
    scroll: f32,
    cursor: Vec2,
    text: String,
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
    /// Like [`Input::key_pressed`] but also true on OS auto-repeat (backspace in a text field).
    pub fn key_pressed_repeat(&self, k: KeyCode) -> bool {
        self.pressed.contains(&k) || self.repeated.contains(&k)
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
    pub fn mouse_released(&self, b: MouseButton) -> bool {
        self.mouse_released.contains(&b)
    }
    /// Raw mouse motion accumulated this frame (only while the cursor is captured).
    pub fn mouse_delta(&self) -> Vec2 {
        self.mouse_delta
    }
    pub fn scroll(&self) -> f32 {
        self.scroll
    }
    /// Cursor position in physical window pixels (top-left origin), same space as the UI.
    pub fn cursor_pos(&self) -> Vec2 {
        self.cursor
    }
    /// Printable text typed this frame (layout aware, already composed by the OS).
    pub fn text_input(&self) -> &str {
        &self.text
    }
    /// Any key or mouse button went down this frame ("press any key").
    pub fn any_pressed(&self) -> bool {
        !self.pressed.is_empty() || !self.mouse_pressed.is_empty()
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
    /// OS key-repeat event for a key that is already held.
    pub fn on_key_repeat(&mut self, k: KeyCode) {
        self.repeated.insert(k);
    }
    pub fn on_mouse_button(&mut self, b: MouseButton, is_down: bool) {
        if is_down {
            if self.mouse_down.insert(b) {
                self.mouse_pressed.insert(b);
            }
        } else if self.mouse_down.remove(&b) {
            self.mouse_released.insert(b);
        }
    }
    pub fn on_mouse_motion(&mut self, dx: f32, dy: f32) {
        if self.cursor_captured {
            self.mouse_delta += Vec2::new(dx, dy);
        }
    }
    pub fn on_cursor_moved(&mut self, x: f32, y: f32) {
        self.cursor = Vec2::new(x, y);
    }
    /// Characters produced by a key press; control characters are dropped.
    pub fn on_text(&mut self, s: &str) {
        self.text.extend(s.chars().filter(|c| !c.is_control()));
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
        self.repeated.clear();
        self.released.clear();
        self.mouse_pressed.clear();
        self.mouse_released.clear();
        self.mouse_delta = Vec2::ZERO;
        self.scroll = 0.0;
        self.text.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_and_repeat_are_per_frame() {
        let mut i = Input::default();
        i.on_key(KeyCode::Backspace, true);
        i.on_text("a\u{8}б");
        assert!(i.key_pressed_repeat(KeyCode::Backspace));
        assert_eq!(i.text_input(), "aб");
        i.end_frame();
        assert!(!i.key_pressed_repeat(KeyCode::Backspace));
        i.on_key_repeat(KeyCode::Backspace);
        assert!(i.key_pressed_repeat(KeyCode::Backspace) && !i.key_pressed(KeyCode::Backspace));
        assert!(i.text_input().is_empty());
    }

    #[test]
    fn mouse_release_edge() {
        let mut i = Input::default();
        i.on_mouse_button(MouseButton::Left, true);
        i.end_frame();
        i.on_mouse_button(MouseButton::Left, false);
        assert!(i.mouse_released(MouseButton::Left) && !i.mouse(MouseButton::Left));
    }
}
