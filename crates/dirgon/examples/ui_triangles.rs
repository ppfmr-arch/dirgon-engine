//! GPU check for vertex opacity and sampler changes while reusing one texture.
use dirgon::{
    AppConfig, Engine, Game,
    assets::{TexKind, TextureData},
    glam::Vec2,
    render::TextureId,
};

struct Check(Option<TextureId>);

impl Game for Check {
    fn init(&mut self, e: &mut Engine) -> anyhow::Result<()> {
        self.0 = Some(e.renderer.upload_texture(&TextureData::from_rgba8(
            "red-blue",
            2,
            1,
            vec![255, 0, 0, 255, 0, 0, 255, 255],
            TexKind::Srgb,
        )));
        Ok(())
    }

    fn update(&mut self, e: &mut Engine) {
        let (w, h) = e.renderer.size();
        let size = Vec2::new(w as f32, h as f32);
        e.ui.rect(Vec2::ZERO, size, 0., [0., 0., 0., 1.]);
        for i in 0..3 {
            let points = [Vec2::ZERO, Vec2::X, Vec2::Y]
                .map(|v| (v + Vec2::X * i as f32) * Vec2::new(1. / 3., 1.) * size);
            let mut tint = [[1.; 4]; 3];
            let u = if i == 0 {
                tint[0][3] = 0.;
                tint[2][3] = 0.;
                0.25
            } else {
                1.25
            };
            e.ui.image_triangle(
                self.0.unwrap(),
                points,
                [Vec2::new(u, 0.5); 3],
                tint,
                i == 1,
            );
        }
    }
}

fn main() -> anyhow::Result<()> {
    let path = std::env::temp_dir().join(format!("dirgon-triangle-{}.png", std::process::id()));
    anyhow::ensure!(!path.exists(), "test image already exists");
    dirgon::run(
        AppConfig {
            width: 384,
            height: 128,
            fixed_dt: Some(1. / 60.),
            exit_after_frames: Some(2),
            screenshots: vec![(2, path.clone())],
            ..Default::default()
        },
        Check(None),
    )?;
    let img = image::open(&path)?.to_rgb8();
    for (i, expected) in [[188, 0, 0], [255, 0, 0], [0, 0, 255]]
        .into_iter()
        .enumerate()
    {
        let x = img.width() * (2 * i as u32 + 1) / 6;
        let actual = img.get_pixel(x, img.height() / 4).0;
        assert!(
            actual
                .into_iter()
                .zip(expected)
                .all(|(a, b)| a.abs_diff(b) <= 2),
            "{i}: {actual:?}"
        );
        assert_eq!(img.get_pixel(x, img.height() * 3 / 4).0, [0, 0, 0]);
        println!("triangle {i} {actual:?}");
    }
    std::fs::remove_file(path)?;
    Ok(())
}
