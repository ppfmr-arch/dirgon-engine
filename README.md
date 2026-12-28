# Dirgon Engine

3D-движок на Rust для игр с открытым миром. В основе рендера лежит wgpu 30. Окна и ввод
обрабатывает winit. Приложение реализует `Game` и зависит от одного крейта `dirgon`.

## Крейты

| Крейт | Назначение |
|---|---|
| `dirgon` | Цикл приложения, заставка, сцена, смешивание анимации, IK, рагдолл, отладочная графика, профилирование и управление частотой кадров |
| `dirgon_core` | Время, трансформации, клавиатура, текст, мышь и мультитач |
| `dirgon_assets` | glTF и GLB, материалы, скелеты, HDR-окружение, мип-уровни, LOD, процедурные меши и фоновая загрузка |
| `dirgon_render` | PBR, HDR, reverse-Z, MSAA, четыре каскада теней, инстансинг, отсечение объектов, растительность, вода, прицел, отдельный проход оружия, частицы, декали и интерфейс |
| `dirgon_physics` | Пространственная сетка, боксы и вертикальные призмы, лучи, сферы, капсулы, контроллер персонажа и физика транспорта |
| `dirgon_audio` | Пространственный микшер cpal, звуковые шины, зацикливание, PCM и QOA, автономное сведение через `Audio::offline` |
| `dirgon_net` | UDP и транспорт через `Relay`, надёжная доставка с фрагментацией, снапшоты, обработка таймаутов, проверка версии и сериализация пакетов |

## Сборка

Нужны Rust 1.90+ и GPU с Vulkan.

```bash
cargo build --release
cargo test --workspace                     # в т.ч. валидация всех WGSL-шейдеров через naga
cargo run --release --example hello        # пустое окно с небом, Esc — выход
```

На NixOS запустите `nix-shell` перед сборкой. Окружение включает ALSA, Vulkan, Wayland, X11 и Xvfb.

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

Для переходов между сценами вызовите `renderer.request_frame_snapshot()`.
После следующего показа кадра `renderer.frame_snapshot()` возвращает слот для
`UiFrame::image`. Он содержит изображение после тональной компрессии вместе с UI.
При замене можно рисовать предыдущий снимок до конца кадра. Без запроса PNG
чтения на CPU нет. `clear_frame_snapshot()` освобождает основной слот и отменяет запрос.

Для двух пересекающихся переходов можно независимо вызвать
`request_frame_snapshot_at(FrameSlot::Secondary)`, `frame_snapshot_at`
и `clear_frame_snapshot_at`. Обычные методы работают с `FrameSlot::Primary`.
Один показ создаёт одну текстуру на все запросы. Счётчик texture_mb учитывает
её один раз. В памяти остаётся до двух RGBA8-снимков в размере окна, при
замене временно нужен ещё один. Изменение размера сбрасывает оба слота.

Проверка смешивания, замены, сохранения и сброса на GPU требует дисплея
и запускается командой `DIRGON_NO_AUDIO=1 cargo run --example frame_snapshot`.

### Ресурсы сменяемой сцены

```rust
let (model, mut group) = renderer.upload_group(|r| Ok(r.upload_model(&data)))?;
// Удалите экземпляры, использующие model, и прекратите отправку команд с его ресурсами.
renderer.release_uploads(&mut group)?;
```

Группа учитывает созданные внутри неё модели, сетки, материалы и текстуры,
включая вложенные загрузки. Если функция загрузки вернула ошибку, выделенные
слоты освобождаются. Не вкладывайте группы друг в друга и не смешивайте их
с ручным `begin_tracking`. При внешних ссылках из материалов или моделей
`release_uploads` вернёт ошибку и сохранит группу. Сначала освободите зависимости.
После успешного освобождения идентификаторы могут использоваться повторно.
Ссылки в игровой логике, сцене и отложенных командах UI удаляет вызывающий код.
Пример `DIRGON_NO_AUDIO=1 cargo run --example stream_uploads` проверяет смену
текстуры в UI, защиту общих ресурсов, повторную загрузку и счётчики памяти.

### Время на GPU

Включите `config.renderer.gpu_timing = true` до запуска. Вызов
`e.renderer.gpu_timings()` возвращает накопленные `samples`, `total_ms`,
`max_ms`, число пропусков занятого буфера `skipped` и ошибок `invalid`.
Среднее равно `total_ms / samples` только при ненулевом числе измерений.
По умолчанию измерение выключено. На устройствах без двух необходимых
возможностей wgpu результат также равен `None`.

Метки ограничивают команды от проходов сцены до UI. Копирование снимка
на CPU, вывод на монитор и подготовка данных на CPU в интервал не входят.
Порядок выполнения внутри интервала зависит от драйвера. Период задаёт
[очередь wgpu](https://docs.rs/wgpu/latest/wgpu/struct.Queue.html#method.get_timestamp_period).
Четыре асинхронных буфера читаются по мере готовности, поэтому последние
кадры могут ещё отсутствовать в статистике. Пример `stream_uploads` проверяет
поступление замеров при наличии поддержки.

### Заставка

По умолчанию игра запускается сразу. Чтобы показать объёмную надпись **DIRGON ENGINE**,
задайте `AppConfig { intro: true, ..Default::default() }`. Движок строит
геометрию букв с фасками и внутренними контурами, ведёт камеру вдоль металла и отъезжает к общему
плану. Рендер использует HDR и bloom. Встроенная голосовая дорожка и звуковые эффекты
хранятся в `opening.s16le` (стерео PCM, 24 кГц, 16 бит, little-endian).

Анимация занимает 5,2 секунды. Пока выполняется `Game::init`, время останавливается на собранной
надписи. Клавиша, щелчок или касание пропускают заставку. F12 сохраняет кадр. Событие пропуска
не передаётся первому игровому кадру.

- `Game::intro_volume()` задаёт громкость от 0 до 1. При нулевой громкости заставка не открывает аудиоустройство.
- `DIRGON_NO_AUDIO=1` отключает звуковой вывод движка.
- `DIRGON_NO_INTRO=1` отключает заставку даже при включённом `intro`.
- В прогонах с `exit_after_frames` нумерация кадров начинается сразу с игры.

Для покадровой проверки создайте серию PNG в новом или пустом каталоге. Пример использует
тот же `render::Ident`, что и встроенная заставка, и не открывает аудиоустройство.

```bash
cargo run --locked --release --example ident -- frames 1920 1080 60
```

### Android

Из точки входа `android_main` вызовите `dirgon::run_android(config, game, app)`.
Тип `dirgon::AndroidApp` экспортируется из той же версии winit, с которой собран движок.
Хосту нужны библиотека `cdylib`, Android NDK и `NativeActivity` в манифесте.
Для каждой новой сессии winit 0.30 нужен свежий процесс. При временном уходе в фон
движок освобождает поверхность окна, сохраняет ресурсы и восстанавливает поверхность при возврате.
Обработчик `Game::suspended(paused)` позволяет приостановить звуки игры.

`engine.input.touches()` возвращает события текущего кадра в порядке поступления. У каждого
пальца есть `id`, фаза `TouchPhase` и позиция в физических пикселях окна. Разрешение мира можно
менять через `Renderer::world_resolution(percent, shadows, sharpen)`. Рендерер масштабирует
трёхмерную сцену в пределах 40–100%, сохраняя исходное разрешение текста и координат ввода.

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

Пример `cargo run --release --example showcase` демонстрирует слой оружия, точечный свет и процедурные меши.

## Лицензия

MIT OR Apache-2.0.
