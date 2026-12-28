//! Save the deterministic opening to a directory, without opening an audio device.
//! cargo run --release --example ident -- frames [width height fps]
use dirgon::{AppConfig, Engine, Game, render::Ident};
use std::path::PathBuf;

struct Capture {
    output: PathBuf,
    fps: u32,
    title: Option<Ident>,
}
impl Game for Capture {
    fn init(&mut self, e: &mut Engine) -> anyhow::Result<()> {
        self.title = Some(Ident::new(&e.renderer));
        Ok(())
    }
    fn update(&mut self, e: &mut Engine) {
        let i = e.time.frame - 1;
        e.screenshot(self.output.join(format!("{i:04}.png")));
        self.title
            .as_ref()
            .unwrap()
            .draw(&mut e.renderer, i as f32 / self.fps as f32)
            .expect("drawing the title");
        e.present_frame = false;
    }
}
fn main() -> anyhow::Result<()> {
    dirgon::core::init_logging();
    let mut args = std::env::args().skip(1);
    let output = PathBuf::from(args.next().unwrap_or_else(|| "frames".into()));
    let mut number = |fallback: u32| args.next().map_or(Ok(fallback), |s| s.parse());
    let (width, height, fps) = (number(1600)?, number(900)?, number(30)?);
    anyhow::ensure!(
        width > 0 && height > 0 && (1..=240).contains(&fps),
        "invalid frame size or frame rate"
    );
    std::fs::create_dir_all(&output)?;
    anyhow::ensure!(
        std::fs::read_dir(&output)?.next().is_none(),
        "choose an empty directory"
    );
    let mut config = AppConfig {
        width,
        height,
        auto_cursor: false,
        fixed_dt: Some(1. / fps as f32),
        exit_after_frames: Some((Ident::DURATION * fps as f32).round() as u64),
        ..Default::default()
    };
    config.renderer.shadow_resolution = 256;
    config.renderer.vsync = false;
    dirgon::run(
        config,
        Capture {
            output,
            fps,
            title: None,
        },
    )
}
