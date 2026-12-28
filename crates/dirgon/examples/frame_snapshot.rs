//! GPU regression check. Run with DIRGON_NO_AUDIO=1 cargo run --example frame_snapshot.
use dirgon::{AppConfig, Engine, Game, glam::Vec2, render::FrameSlot::Secondary};
use std::fs;

#[derive(Default)]
struct Check {
    shared_mb: f32,
}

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
            1 => {
                e.renderer.request_frame_snapshot();
                e.renderer.request_frame_snapshot_at(Secondary);
            }
            2..=4 => {
                let slot = e.renderer.frame_snapshot().expect("previous frame");
                let second = e.renderer.frame_snapshot_at(Secondary).unwrap();
                assert_ne!(second, slot);
                let alpha = if frame == 2 { 0.5 } else { 1. };
                let uv = [Vec2::ZERO, Vec2::X, Vec2::ONE, Vec2::Y];
                if frame == 4 {
                    e.ui.image(second, uv.map(|p| p * size), uv, [1.; 4], None);
                }
                e.ui.image(slot, uv.map(|p| p * size), uv, [1., 1., 1., alpha], None);
                if frame == 2 {
                    self.shared_mb = e.renderer.stats.texture_mb;
                    // Read the first image while capturing the blend in its place.
                    e.renderer.request_frame_snapshot();
                } else if frame == 3 {
                    let delta = e.renderer.stats.texture_mb - self.shared_mb;
                    assert!((delta - (w * h * 4) as f32 / 1e6).abs() < 1e-5);
                } else {
                    // Cancel the request and invalidate the queued UI draw too.
                    e.renderer.request_frame_snapshot();
                    e.renderer.clear_frame_snapshot();
                }
            }
            5 => {
                assert_eq!(e.renderer.frame_snapshot(), None);
                assert_eq!(self.shared_mb, e.renderer.stats.texture_mb);
                assert!(e.renderer.frame_snapshot_at(Secondary).is_some());
                e.renderer.clear_frame_snapshot_at(Secondary);
                e.renderer.request_frame_snapshot();
                e.renderer.request_frame_snapshot_at(Secondary);
            }
            6 => {
                assert!(e.renderer.frame_snapshot().is_some());
                e.renderer.resize(w, h);
                assert!(e.renderer.frame_snapshot().is_some());
                e.renderer.resize(w + 4, h);
                assert_eq!(e.renderer.frame_snapshot(), None);
                assert_eq!(e.renderer.frame_snapshot_at(Secondary), None);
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
        screenshots: (2..=5).map(|n| (n, path(n))).collect(),
        ..Default::default()
    };
    dirgon::run(cfg, Check::default())?;
    for n in 2..=5 {
        let img = image::open(path(n))?.to_rgb8();
        let rgb = img.get_pixel(img.width() / 2, img.height() / 2).0;
        // A half-linear blend encodes as sRGB 188.
        let expected = match n {
            4 => [255, 0, 0],
            5 => [0, 0, 255],
            _ => [188, 0, 188],
        };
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
