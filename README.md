# Dirgon Engine

Небольшой 3D-движок на Rust для open-world игр: рендер на wgpu 30 (Vulkan), импорт glTF, анимации и
рагдолл, физика персонажа и машин, 3D-звук. Без внешних игровых фреймворков — только wgpu, winit,
glam, gltf, image и cpal.

## Крейты

| Крейт | Назначение |
|---|---|
| `dirgon` | фасад, от него зависит игра: цикл приложения (`Game`, `run`), сцена (мини-ECS) с записью групп, аниматор + locomotion, IK прицеливания, рагдолл (Verlet, 16 частиц, ограничения суставов), отладочные линии и профайлер |
| `dirgon_core` | ввод, время, трансформы, логирование |
| `dirgon_assets` | импорт glTF/GLB (PBR, скины, анимации), текстуры с мипами, HDR-окружение (SH9 + извлечение солнца), авто-LOD (meshoptimizer), процедурные меши, асинхронный загрузчик |
| `dirgon_render` | PBR GGX, reverse-Z, 4×MSAA HDR, 4 каскада теней, IBL, высотный туман, bloom, тонмапперы, инстансинг, LOD, частицы и декали, UI (SDF-прямоугольники, дуги, градиенты, мягкие тени, текст), освобождение мешей/моделей и группы ресурсов для стриминга |
| `dirgon_physics` | статический мир (боксы с поворотом по Y в сетке, добавление/удаление), рейкасты, контроллер персонажа (ступеньки, прилипание к земле, скольжение), машины (raycast-подвеска, заднеприводная трансмиссия, круг трения, ручник, SAT-столкновения) |
| `dirgon_audio` | программный микшер на cpal: 3D-панорама и затухание, высота тона, лупы, до 96 голосов; без устройства вывода API работает вхолостую |

## Сборка

Нужны Rust 1.90+ и GPU с Vulkan.

```bash
cargo build --release
cargo test --workspace                     # в т.ч. валидация всех WGSL-шейдеров через naga
cargo run --release --example hello        # пустое окно с небом, Esc — выход
```

На NixOS: `nix-shell` (даёт `alsa-lib` для сборки и `libvulkan`/`wayland`/`xkbcommon`/`X11` для запуска).

## Использование

```toml
[dependencies]
dirgon = { git = "https://github.com/ppfmr-arch/dirgon-engine" }
```

```rust
use dirgon::{AppConfig, Engine, Game, KeyCode};

struct MyGame;

impl Game for MyGame {
    fn init(&mut self, engine: &mut Engine) -> anyhow::Result<()> {
        // загрузка моделей: engine.loader, engine.renderer.upload_model(...)
        Ok(())
    }

    fn update(&mut self, engine: &mut Engine) {
        // логика кадра: engine.input, engine.time, engine.camera, engine.scene, engine.draw(...)
        if engine.input.key_pressed(KeyCode::Escape) {
            engine.quit();
        }
    }
}

fn main() -> anyhow::Result<()> {
    dirgon::core::init_logging();
    dirgon::run(AppConfig { title: "My Game".into(), ..Default::default() }, MyGame)
}
```

`AppConfig` умеет детерминированные прогоны для тестов: `fixed_dt`, `exit_after_frames`, `screenshots`
(кадр → PNG).

## Лицензия

MIT OR Apache-2.0.
