# Dirgon Engine

Небольшой 3D-движок на Rust для open-world игр и шутеров: рендер на wgpu 30 (Vulkan), импорт glTF,
анимации и рагдолл, физика персонажа и машин, 3D-звук, сеть по UDP. Без внешних игровых фреймворков —
только wgpu, winit, glam, gltf, image и cpal.

## Крейты

| Крейт | Назначение |
|---|---|
| `dirgon` | фасад, от него зависит игра: цикл приложения (`Game`, `run`) с интро движка, сцена (мини-ECS) с записью групп, аниматор + locomotion, IK прицеливания, рагдолл (Verlet, 16 частиц, ограничения суставов), отладочные линии и профайлер; слой от первого лица (`draw_overlay`), точечные источники (`light`), полноэкранный режим, ручное управление курсором (`AppConfig::auto_cursor`) |
| `dirgon_core` | ввод (клавиши с автоповтором, позиция курсора, ввод текста с учётом раскладки, отпускание кнопок мыши), время, трансформы, логирование |
| `dirgon_assets` | импорт glTF/GLB (PBR, скины, анимации), текстуры с мипами, HDR-окружение (SH9 + извлечение солнца, фон неба из памяти), авто-LOD (meshoptimizer), процедурные меши (бокс, скруглённый бокс, цилиндр/конус, сфера, капсула, тор, тело вращения, экструзия многоугольника с триангуляцией, объединение под произвольной матрицей), асинхронный загрузчик |
| `dirgon_render` | PBR GGX, reverse-Z, 4×MSAA HDR, 4 каскада теней, IBL, высотный туман, bloom, тонмапперы, инстансинг, LOD, частицы и декали, до 16 динамических точечных источников, отдельный проход «оружие в руках» (свой FOV, очищенная глубина — не проходит сквозь стены, не зумится прицелом), изменение параметров материала на лету (UV-скролл, свечение), UI (SDF-прямоугольники, линии, дуги, градиенты, мягкие тени, текст; режимы смешивания: обычный, аддитивный, «осветление»), освобождение мешей/моделей и группы ресурсов для стриминга |
| `dirgon_physics` | статический мир (боксы с поворотом по Y в сетке, добавление/удаление), рейкасты по миру, сферам и капсулам (хитбоксы), проверка свободного места (вставание из приседа), контроллер персонажа (ступеньки, прилипание к земле, скольжение), машины (raycast-подвеска, заднеприводная трансмиссия, круг трения, ручник, SAT-столкновения) |
| `dirgon_audio` | программный микшер на cpal: 3D-панорама и затухание, высота тона, лупы, шины громкости (эффекты/музыка/UI), фильтр НЧ для приглушённых звуков, PCM из памяти (процедурный звук), до 96 голосов; без устройства вывода API работает вхолостую |
| `dirgon_net` | UDP клиент/сервер без зависимостей: рукопожатие с токеном сессии, надёжный упорядоченный канал (подтверждения, перепосылка по RTT, фрагментация до ~280 КБ) и ненадёжный канал для снапшотов, keep-alive, таймауты, отказ при другой версии протокола или закрытом лобби, RTT; `Writer`/`Reader` для безопасного разбора пакетов |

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

### Интро

При запуске `dirgon::run` показывает чёрно-белое интро «DIRGON ENGINE» (~4,5 с): конструкционные линии,
прорисовка букв пером, рывок к жирному начертанию с ударной волной, проявление «ENGINE» и схлопывание
в линию, как у выключенного кинескопа. `Game::init` выполняется, пока на экране готовый логотип, затем
игра проявляется из чёрного. Любая клавиша или клик пропускают интро; отключение —
`AppConfig { intro: false, .. }` или `DIRGON_NO_INTRO=1`. В прогонах с `exit_after_frames` интро не играет.

### Шутер от первого лица

```rust
// Оружие в руках: свой FOV, глубина очищается — модель не уходит в стены.
engine.overlay_fov = 52f32.to_radians();
engine.draw_overlay(gun_model, camera_matrix * gun_offset);
// Вспышка выстрела освещает окружение.
engine.light(muzzle_pos, 6.0, glam::Vec3::new(2.5, 6.0, 7.0));
// Хитбоксы игроков.
let hit = dirgon::physics::ray_capsule(eye, dir, feet, head, 0.25, 150.0);
```

### Сеть

```rust
use dirgon::net::{Channel, Host, NetConfig, NetEvent, SERVER_PEER};

let mut server = Host::server(27015, NetConfig::default())?;
let mut client = Host::client("127.0.0.1:27015", NetConfig::default())?;
// Каждый кадр: poll() принимает пакеты, обслуживает таймеры и отправляет очередь.
for ev in client.poll() {
    if let NetEvent::Connected(_) = ev {
        client.send(SERVER_PEER, Channel::Reliable, b"hello");
    }
}
```

Пример со всеми новыми возможностями (слой оружия, точечный свет, процедурные тела):
`cargo run --release --example showcase`.

## Лицензия

MIT OR Apache-2.0.
