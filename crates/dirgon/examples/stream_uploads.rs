//! GPU regression check for loading and retiring a scene with shared textures.
use dirgon::{
    AppConfig, Engine, Game,
    assets::{
        MaterialData, MeshData, ModelData, NodeData, TexKind, TexRef, TextureData,
        procedural::MeshBuilder,
    },
    glam::{Mat4, Quat, Vec2, Vec3},
    render::{MaterialId, MeshId, ModelId, Renderer, TextureId, UploadGroup},
};
use std::fs;

fn cube(pixel: [u8; 4]) -> ModelData {
    let mut b = MeshBuilder::new();
    b.centered_box(Vec3::splat(0.5), 1.);
    let mut primitive = b.finish();
    primitive.material = Some(0);
    ModelData {
        meshes: vec![MeshData {
            name: "cube".into(),
            primitives: vec![primitive],
        }],
        materials: vec![MaterialData {
            base_color_tex: Some(TexRef::new(0)),
            ..Default::default()
        }],
        textures: vec![TextureData::from_rgba8(
            "solid",
            16,
            16,
            pixel.repeat(256),
            TexKind::Srgb,
        )],
        roots: vec![0],
        nodes: vec![NodeData {
            name: "root".into(),
            translation: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
            parent: None,
            children: vec![],
            mesh: Some(0),
            skin: None,
        }],
        ..Default::default()
    }
}

type Slots = (ModelId, MeshId, MaterialId, TextureId);

fn upload(r: &mut Renderer, data: &ModelData) -> (Slots, UploadGroup) {
    r.upload_group(|r| {
        let model = r.upload_model(data);
        let part = &r.model(model).parts[0];
        let tex = r.material_desc(part.material).base_color_tex.unwrap();
        Ok((model, part.mesh, part.material, tex))
    })
    .unwrap()
}

#[derive(Default)]
struct Check {
    base: (f32, f32),
    live: Option<(Slots, UploadGroup)>,
}

impl Game for Check {
    fn init(&mut self, _: &mut Engine) -> anyhow::Result<()> {
        Ok(())
    }

    fn update(&mut self, e: &mut Engine) {
        let r = &mut e.renderer;
        let measured = (r.stats.texture_mb, r.stats.geometry_mb);
        match e.time.frame {
            2 => {
                self.base = measured;
                self.live = Some(upload(r, &cube([255, 0, 0, 255])));
            }
            3 => {
                assert!(measured.0 > self.base.0 && measured.1 > self.base.1);
                let (ids, mut first) = self.live.take().unwrap();
                let (_, mut child) = r
                    .upload_group(|r| {
                        Ok(r.create_model("instance", vec![(ids.1, ids.2, Mat4::IDENTITY)]))
                    })
                    .unwrap();
                assert!(r.release_uploads(&mut first).is_err());
                r.release_uploads(&mut child).unwrap();
                let (_, mut tint) = r
                    .upload_group(|r| Ok(r.create_material_variant(ids.2, [0.5; 4])))
                    .unwrap();
                assert!(r.release_uploads(&mut first).is_err());
                assert_eq!(r.model(ids.0).parts.len(), 1);
                r.release_uploads(&mut tint).unwrap();
                r.release_uploads(&mut first).unwrap();
                let data = cube([0, 0, 255, 255]);
                let result = r.upload_group::<()>(|r| {
                    r.upload_model(&data);
                    anyhow::bail!("synthetic load error")
                });
                assert!(result.is_err());
                for _ in 0..32 {
                    let (next, mut temp) = upload(r, &data);
                    assert_eq!(next, ids);
                    r.release_uploads(&mut temp).unwrap();
                }
                self.live = Some(upload(r, &data));
                r.release_uploads(&mut first).unwrap();
            }
            4 => {
                let (_, mut group) = self.live.take().unwrap();
                r.release_uploads(&mut group).unwrap();
            }
            5 => {
                assert_eq!(self.base, measured);
                println!("texture and geometry MB after release {measured:?}");
            }
            32 => match r.gpu_timings() {
                Some(t) => {
                    assert!(t.samples > 0 && t.samples <= r.presented_frames);
                    assert!(t.total_ms >= t.max_ms && t.max_ms > 0.0 && t.total_ms.is_finite());
                    assert_eq!(t.invalid, 0);
                    println!("completed GPU samples {t:?}");
                }
                None => println!("encoder timestamps unavailable"),
            },
            _ => {}
        }
        if let Some((ids, _)) = &self.live {
            let (w, h) = r.size();
            let uv = [Vec2::ZERO, Vec2::X, Vec2::ONE, Vec2::Y];
            e.draw(ids.0, Mat4::IDENTITY);
            e.ui.image(
                ids.3,
                uv.map(|v| v * Vec2::new(w as f32, h as f32)),
                uv,
                [1.; 4],
                None,
            );
        }
    }
}

fn main() -> anyhow::Result<()> {
    let dir = std::env::temp_dir().join(format!("dirgon-uploads-{}", std::process::id()));
    fs::create_dir(&dir)?;
    let path = |n| dir.join(format!("{n}.png"));
    dirgon::run(
        AppConfig {
            width: 320,
            height: 180,
            renderer: dirgon_render::RendererSettings {
                gpu_timing: true,
                ..Default::default()
            },
            exit_after_frames: Some(32),
            screenshots: vec![(2, path(2)), (3, path(3))],
            ..Default::default()
        },
        Check::default(),
    )?;
    for (n, color) in [(2, [255, 0, 0]), (3, [0, 0, 255])] {
        let img = image::open(path(n))?.to_rgb8();
        assert_eq!(img.get_pixel(img.width() / 2, img.height() / 2).0, color);
        fs::remove_file(path(n))?;
    }
    fs::remove_dir(dir)?;
    Ok(())
}
