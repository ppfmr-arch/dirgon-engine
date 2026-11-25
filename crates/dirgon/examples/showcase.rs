//! Showcase of the shooter-oriented features: procedural solids, point lights, the first-person
//! overlay layer and UI lines. `cargo run --release --example showcase` (Esc quits).

use dirgon::assets::procedural::MeshBuilder;
use dirgon::glam::{Mat4, Quat, Vec2, Vec3};
use dirgon::render::{Camera, MaterialDesc, ModelId};
use dirgon::{AppConfig, Engine, Game, KeyCode};

#[derive(Default)]
struct Showcase {
    floor: Option<ModelId>,
    orb: Option<ModelId>,
    gun: Option<ModelId>,
}

fn model(e: &mut Engine, color: [f32; 4], rough: f32, metal: f32, emissive: [f32; 3], f: impl FnOnce(&mut MeshBuilder)) -> ModelId {
    let mut b = MeshBuilder::new();
    f(&mut b);
    let mesh = e.renderer.upload_mesh(&b.finish());
    let mat = e.renderer.create_material(&MaterialDesc { base_color: color, roughness: rough, metallic: metal, emissive, ..Default::default() });
    e.renderer.create_model("showcase", vec![(mesh, mat, Mat4::IDENTITY)])
}

impl Game for Showcase {
    fn init(&mut self, e: &mut Engine) -> anyhow::Result<()> {
        self.floor = Some(model(e, [0.85, 0.9, 0.92, 1.0], 0.4, 0.0, [0.0; 3], |m| m.plane_xz(Vec2::splat(-20.0), Vec2::splat(20.0), 0.0, 2.0, false)));
        self.orb = Some(model(e, [0.95, 0.96, 0.97, 1.0], 0.08, 1.0, [0.0; 3], |m| {
            m.torus(1.0, 0.18, 48, 12);
            m.with(Mat4::from_translation(Vec3::Y * 0.2), |s| s.sphere(0.5, 32, 16));
            m.with(Mat4::from_translation(Vec3::new(2.5, 0.0, 0.0)), |s| s.rounded_box(Vec3::new(0.6, 0.6, 0.6), 0.2, 4, 1.0));
            m.with(Mat4::from_translation(Vec3::new(-2.5, -0.6, 0.0)), |s| s.capsule(0.35, 0.8, 24, 8));
        }));
        self.gun = Some(model(e, [0.9, 0.93, 0.96, 1.0], 0.2, 0.0, [0.0; 3], |m| {
            m.rounded_box(Vec3::new(0.03, 0.05, 0.22), 0.02, 3, 1.0);
            m.with(Mat4::from_rotation_translation(Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2), Vec3::new(0.0, 0.02, -0.2)), |c| c.cylinder(0.015, 0.012, 0.25, 16, true));
        }));
        Ok(())
    }

    fn update(&mut self, e: &mut Engine) {
        if e.input.key_pressed(KeyCode::Escape) {
            e.quit();
        }
        let t = e.time.elapsed as f32;
        let eye = Vec3::new((t * 0.3).sin() * 6.0, 2.0, (t * 0.3).cos() * 6.0);
        e.camera = Camera::look_at(eye, Vec3::new(0.0, 1.0, 0.0), 60f32.to_radians());
        e.draw(self.floor.unwrap(), Mat4::IDENTITY);
        e.draw(self.orb.unwrap(), Mat4::from_translation(Vec3::Y * 1.2) * Mat4::from_rotation_y(t * 0.5));
        e.light(Vec3::new((t * 1.3).sin() * 2.0, 0.6, (t * 1.3).cos() * 2.0), 6.0, Vec3::new(4.0, 10.0, 12.0));
        // First-person layer: stays in front of the camera, never clips into the scene.
        let cam = e.camera.view.inverse();
        e.draw_overlay(self.gun.unwrap(), cam * Mat4::from_translation(Vec3::new(0.15, -0.14, -0.35)));
        let (w, h) = e.renderer.size();
        let c = Vec2::new(w as f32 * 0.5, h as f32 * 0.5);
        for d in [Vec2::X, Vec2::Y, -Vec2::X, -Vec2::Y] {
            e.ui.line(c + d * 6.0, c + d * 16.0, 2.0, [0.4, 1.0, 1.0, 1.0]);
        }
    }
}

fn main() -> anyhow::Result<()> {
    dirgon::core::init_logging();
    let frames = std::env::args().skip_while(|a| a != "--frames").nth(1).and_then(|n| n.parse().ok());
    dirgon::run(AppConfig { title: "Dirgon showcase".into(), exit_after_frames: frames, ..Default::default() }, Showcase::default())
}
