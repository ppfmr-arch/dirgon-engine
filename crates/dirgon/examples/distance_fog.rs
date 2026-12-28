//! Four-frame GPU check of the near, middle, far and disabled states.
use dirgon::{
    AppConfig, Engine, Game,
    assets::procedural::MeshBuilder,
    glam::{Mat4, Vec3},
    render::{Camera, DistanceFog, MaterialDesc, ModelId},
};

#[derive(Default)]
struct Test {
    model: Option<ModelId>,
    frame: usize,
}

impl Game for Test {
    fn init(&mut self, e: &mut Engine) -> anyhow::Result<()> {
        let mut shape = MeshBuilder::new();
        shape.centered_box(Vec3::new(1., 1., 0.2), 1.);
        let mesh = e.renderer.upload_mesh(&shape.finish());
        let mat = e.renderer.create_material(&MaterialDesc {
            emissive: [1., 0., 0.],
            ..Default::default()
        });
        self.model = Some(
            e.renderer
                .create_model("test", vec![(mesh, mat, Mat4::IDENTITY)]),
        );
        e.lighting.ibl_intensity = 0.;
        e.lighting.sun_intensity = 0.;
        e.lighting.bloom_strength = 0.;
        e.lighting.fog_density = 0.;
        e.camera = Camera::look_at(Vec3::ZERO, Vec3::NEG_Z, 60f32.to_radians());
        e.renderer.distance_fog = Some(DistanceFog::new(1.5, 2.5, [0., 0., 1.], 1.).unwrap());
        Ok(())
    }
    fn update(&mut self, e: &mut Engine) {
        self.frame += 1;
        if self.frame >= 4 {
            e.renderer.distance_fog = None;
        }
        let depth = self.frame.min(3) as f32 + 0.2;
        e.draw(
            self.model.unwrap(),
            Mat4::from_translation(Vec3::NEG_Z * depth),
        );
    }
}
fn main() -> anyhow::Result<()> {
    let paths = (1..=4)
        .map(|n| {
            (
                n,
                std::env::temp_dir().join(format!("distance-fog-{}-{n}.png", std::process::id())),
            )
        })
        .collect::<Vec<_>>();
    anyhow::ensure!(
        paths.iter().all(|(_, p)| !p.exists()),
        "test output already exists"
    );
    dirgon::run(
        AppConfig {
            width: 192,
            height: 192,
            exit_after_frames: Some(4),
            fixed_dt: Some(1. / 60.),
            screenshots: paths.clone(),
            ..Default::default()
        },
        Test::default(),
    )?;
    let mut pixels = Vec::new();
    for (_, p) in paths {
        let img = image::open(&p)?.to_rgb8();
        pixels.push(img.get_pixel(img.width() / 2, img.height() / 2).0);
        std::fs::remove_file(p)?;
    }
    println!("near/mid/far/restored {pixels:?}");
    let [near, mid, far, restored] = pixels[..] else {
        unreachable!()
    };
    assert!(near[0] > near[2].saturating_add(80) && far[2] > far[0].saturating_add(80));
    assert!(mid[0] > far[0] && mid[2] > near[2] && mid[0].abs_diff(mid[2]) < 45);
    assert!(near.iter().zip(restored).all(|(&a, b)| a.abs_diff(b) <= 3));
    Ok(())
}
