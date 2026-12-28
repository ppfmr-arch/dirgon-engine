//! GPU regression check. Run with DIRGON_NO_AUDIO=1 cargo run --example frame_snapshot.
use dirgon::{AppConfig, Engine, Game, glam::Vec2};
use std::fs;

struct Check;

impl Game for Check {
    fn init(&mut self, e: &mut Engine) -> anyhow::Result<()> {
        assert_eq!(e.renderer.frame_snapshot(), None);
        assert!(e.renderer.gpu_timings().is_none());
        Ok(())
    }

    fn update(&mut self, e: &mut Engine) {
        let (w, h) = e.renderer.size();
        let size = Vec2::new(w as f32, h as f32);
        let frame = e.time.frame;
        let bg = if frame == 1 {
            [1., 0., 0., 1.]
        } else {
            [0., 0., 1., 1.]
        };
        e.ui.rect(Vec2::ZERO, size, 0., bg);
        match frame {
            1 => e.renderer.request_frame_snapshot(),
            2..=4 => {
                let slot = e.renderer.frame_snapshot().expect("previous frame");
                let alpha = if frame == 2 { 0.5 } else { 1. };
                let uv = [Vec2::ZERO, Vec2::X, Vec2::ONE, Vec2::Y];
                e.ui.image(slot, uv.map(|p| p * size), uv, [1., 1., 1., alpha], None);
                if frame == 2 {
                    // Read the first image while capturing the blend in its place.
                    e.renderer.request_frame_snapshot();
                } else if frame == 4 {
                    // Cancel the request and invalidate the queued UI draw too.
                    e.renderer.request_frame_snapshot();
                    e.renderer.clear_frame_snapshot();
                }
            }
            5 => {
                assert_eq!(e.renderer.frame_snapshot(), None);
                e.renderer.request_frame_snapshot();
            }
            6 => {
                assert!(e.renderer.frame_snapshot().is_some());
                e.renderer.resize(w, h);
                assert!(e.renderer.frame_snapshot().is_some());
                e.renderer.resize(w + 4, h);
                assert_eq!(e.renderer.frame_snapshot(), None);
            }
            _ => {}
        }
    }
}

fn main() -> anyhow::Result<()> {
    let dir = std::env::temp_dir().join(format!("dirgon-frame-{}", std::process::id()));
    fs::create_dir(&dir)?;
    let path = |frame| dir.join(format!("{frame}.png"));
    let cfg = AppConfig {
        width: 320,
        height: 180,
        fixed_dt: Some(1. / 60.),
        exit_after_frames: Some(6),
        screenshots: (2..=4).map(|n| (n, path(n))).collect(),
        ..Default::default()
    };
    dirgon::run(cfg, Check)?;
    for n in 2..=4 {
        let img = image::open(path(n))?.to_rgb8();
        let rgb = img.get_pixel(img.width() / 2, img.height() / 2).0;
        // A half-linear blend encodes as sRGB 188.
        let expected = if n == 4 { [0, 0, 255] } else { [188, 0, 188] };
        assert!(
            rgb.iter().zip(expected).all(|(v, e)| v.abs_diff(e) <= 2),
            "frame {n}: {rgb:?}"
        );
        println!("frame {n} {rgb:?}");
        fs::remove_file(path(n))?;
    }
    fs::remove_dir(dir)?;
    Ok(())
}
