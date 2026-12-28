//! Startup owns a short-lived 3D scene and audio device. No host resources
//! are touched until the last pose is on screen.
use dirgon_audio::{Audio, Play};
use dirgon_render::{Ident, Renderer};

pub(crate) const GAME_FADE: f32 = 0.30;
const HOLD: f32 = 4.56;
const TRACK: &[u8] = include_bytes!("opening.s16le");
const RATE: u32 = 24000;

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub(crate) enum Step {
    Play,
    Load,
    Done,
}

#[derive(Default)]
struct Timeline {
    time: f32,
    loaded: bool,
}
impl Timeline {
    fn tick(&mut self, dt: f32, skip: bool) -> Step {
        if skip {
            self.time = Ident::DURATION;
        } else {
            self.time += dt.max(0.);
        }
        if !self.loaded && self.time >= HOLD {
            self.loaded = true;
            if !skip {
                self.time = HOLD;
            }
            return Step::Load;
        }
        if self.time >= Ident::DURATION {
            Step::Done
        } else {
            Step::Play
        }
    }
}

pub(crate) struct Intro {
    scene: Ident,
    clock: Timeline,
    audio: Option<Audio>,
    started: bool,
}

fn prepare(mut audio: Audio, volume: f32) -> Option<Audio> {
    if !audio.enabled() {
        return None;
    }
    let pcm = TRACK
        .chunks_exact(2)
        .map(|p| i16::from_le_bytes([p[0], p[1]]) as f32 / 32768.)
        .collect();
    audio.load_pcm_channels("opening", pcm, 2, RATE);
    audio.set_master(volume.clamp(0., 1.));
    Some(audio)
}

impl Intro {
    pub(crate) fn new(renderer: &Renderer, volume: f32) -> Self {
        Self {
            scene: Ident::new(renderer),
            clock: Timeline::default(),
            audio: if volume > 0. {
                prepare(Audio::new(), volume)
            } else {
                None
            },
            started: false,
        }
    }
    #[cfg(target_os = "android")]
    pub(crate) fn silence(&mut self) {
        self.audio = None;
    }

    pub(crate) fn frame(
        &mut self,
        dt: f32,
        renderer: &mut Renderer,
        skip: bool,
    ) -> anyhow::Result<Step> {
        let step = self.clock.tick(if self.started { dt } else { 0. }, skip);
        if step != Step::Play {
            self.audio = None;
        }
        self.scene.draw(renderer, self.clock.time)?;
        Ok(step)
    }
    // Warm up the graphics pipelines before starting the wall and audio clocks.
    pub(crate) fn start(&mut self) -> bool {
        if self.started {
            return false;
        }
        self.started = true;
        if let Some(a) = &mut self.audio {
            a.play("opening", Play::default());
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn load_once_even_when_skipped_or_late() {
        for dt in [1. / 120., 1. / 30., 0.3, 9.] {
            for press in [None, Some(0.), Some(1.5), Some(4.75)] {
                let mut clock = Timeline::default();
                let mut loads = 0;
                let mut done = false;
                for _ in 0..1000 {
                    let skip = press.is_some_and(|p| clock.time >= p);
                    match clock.tick(dt, skip) {
                        Step::Play => {}
                        Step::Load => {
                            assert!(skip || clock.time == HOLD);
                            loads += 1;
                        }
                        Step::Done => {
                            done = true;
                            break;
                        }
                    }
                }
                assert!(done);
                assert_eq!(loads, 1);
            }
        }
    }

    #[test]
    fn signature_plays_offline_and_decays_before_loading() {
        assert_eq!(
            TRACK.len(),
            (Ident::DURATION * RATE as f32).round() as usize * 4
        );
        let (a, mix) = Audio::offline();
        let mut a = prepare(a, 1.).unwrap();
        a.play("opening", Play::default()).unwrap();
        let mut buffer = vec![0.; 48000 * 2 * 6];
        mix(&mut buffer);
        let peak = |a: &[f32]| a.iter().map(|s| s.abs()).fold(0., f32::max);
        assert!(peak(&buffer[..14400]) < 0.001);
        assert!((0.15..0.98).contains(&peak(&buffer)));
        assert!(peak(&buffer[220800..360000]) > 0.06);
        assert!(peak(&buffer[(HOLD * 96000.) as usize..]) < 0.005);
    }
}
