//! Minimal Dirgon app: opens a window with the default sky. Esc quits.
//! `cargo run --release --example hello`

use dirgon::{AppConfig, Engine, Game, KeyCode};

struct Hello;

impl Game for Hello {
    fn init(&mut self, _engine: &mut Engine) -> anyhow::Result<()> {
        Ok(())
    }

    fn update(&mut self, engine: &mut Engine) {
        if engine.input.key_pressed(KeyCode::Escape) {
            engine.quit();
        }
    }
}

fn main() -> anyhow::Result<()> {
    dirgon::core::init_logging();
    let frames = std::env::args().skip_while(|a| a != "--frames").nth(1).and_then(|n| n.parse().ok());
    dirgon::run(AppConfig { title: "Hello Dirgon".into(), exit_after_frames: frames, ..Default::default() }, Hello)
}
