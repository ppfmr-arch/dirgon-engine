//! Dirgon audio: a small software mixer on top of cpal. Sounds are mono or stereo PCM; voices can be 2D
//! or positioned in 3D (distance attenuation + stereo pan relative to the listener), pitched,
//! looped and updated every frame. Sounds come from WAV files or from PCM generated in memory
//! (procedural sound design). Voices are routed to buses (SFX, music, UI) with their own gain,
//! and can be muffled with a one-pole low-pass. If no output device exists the API is a no-op.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use glam::Vec3;

pub mod qoa;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VoiceId(u64);

/// Mixer bus a voice is routed to; each bus has its own volume.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Bus {
    #[default]
    Sfx = 0,
    Music = 1,
    Ui = 2,
    Ambience = 3,
    Footsteps = 4,
}

const BUSES: usize = 5;

#[derive(Clone, Copy, Debug)]
pub struct Play {
    pub gain: f32,
    pub pitch: f32,
    pub looped: bool,
    /// `None` = 2D (UI, music), otherwise world position.
    pub pos: Option<Vec3>,
    /// Distance at which the voice starts to attenuate.
    pub min_dist: f32,
    pub bus: Bus,
    /// One-pole low-pass coefficient in (0, 1]; 1 = unfiltered, ~0.1 = heavily muffled
    /// (occluded or far away sounds).
    pub lowpass: f32,
    /// Start offset into the sound in seconds.
    pub start_sec: f32,
}

impl Default for Play {
    fn default() -> Self {
        Self { gain: 1.0, pitch: 1.0, looped: false, pos: None, min_dist: 3.0, bus: Bus::Sfx, lowpass: 1.0, start_sec: 0.0 }
    }
}

struct Sound {
    /// Interleaved samples, `channels` (1 or 2) per frame.
    data: Arc<Vec<f32>>,
    rate: f32,
    channels: usize,
}

enum Source {
    Pcm(Arc<Vec<f32>>),
    Qoa {
        bytes: Arc<[u8]>,
        total_samples: usize,
        cached_frame: usize,
        buf: Box<[f32; qoa::FRAME_LEN]>,
    },
}

impl Source {
    fn len(&self, ch: usize) -> usize {
        match self {
            Self::Pcm(data) => data.len() / ch,
            Self::Qoa { total_samples, .. } => *total_samples,
        }
    }

    fn pair(&mut self, i: usize, next: Option<usize>, ch: usize) -> ([f32; 2], [f32; 2]) {
        match self {
            Self::Pcm(data) => {
                let mut a = [0.0f32; 2];
                let mut b = [0.0f32; 2];
                for c in 0..ch {
                    a[c] = data[i * ch + c];
                    b[c] = next.map_or(0.0, |j| data[j * ch + c]);
                }
                (a, b)
            }
            Self::Qoa {
                bytes,
                total_samples,
                cached_frame,
                buf,
            } => {
                let f = i / qoa::FRAME_LEN;
                if f != *cached_frame {
                    qoa::decode_frame(bytes, *total_samples, f, buf);
                    *cached_frame = f;
                }
                let a = buf[i - f * qoa::FRAME_LEN];
                let b = match next {
                    Some(n) if n / qoa::FRAME_LEN == f => buf[n - f * qoa::FRAME_LEN],
                    Some(n) => qoa::first_sample(bytes, *total_samples, n / qoa::FRAME_LEN),
                    None => 0.0,
                };
                ([a, a], [b, b])
            }
        }
    }
}

struct Voice {
    id: u64,
    source: Source,
    rate: f32,
    channels: usize,
    bus: usize,
    lowpass: f32,
    lp_state: [f32; 2],
    pos: f64,
    step: f64,
    gain_l: f32,
    gain_r: f32,
    target_l: f32,
    target_r: f32,
    looped: bool,
    fading: bool,
    done: bool,
}

#[derive(Default)]
struct Mixer {
    voices: Vec<Voice>,
    master: f32,
    bus_gain: [f32; BUSES],
}

impl Mixer {
    fn render(&mut self, out: &mut [f32], channels: usize) {
        out.fill(0.0);
        let frames = out.len() / channels;
        for v in &mut self.voices {
            let ch = v.channels;
            let len = v.source.len(ch);
            let n = len as f64;
            if len == 0 {
                v.done = true;
                continue;
            }
            // Keep inaudible ambience in time without mixing every sample.
            if v.looped && v.gain_l.abs() + v.gain_r.abs() + v.target_l.abs() + v.target_r.abs() < 1e-6 {
                v.pos = (v.pos + frames as f64 * v.step).rem_euclid(n);
                v.lp_state = [0.; 2];
                continue;
            }
            for f in 0..frames {
                if v.pos >= n {
                    if v.looped {
                        v.pos %= n;
                    } else {
                        v.done = true;
                        break;
                    }
                }
                let i = v.pos as usize;
                let t = (v.pos - i as f64) as f32;
                let next = if i + 1 < len { Some(i + 1) } else if v.looped { Some(0) } else { None };
                let (a, b) = v.source.pair(i, next, ch);
                // Left, and right (= left for mono sounds).
                let mut s = [0.0f32; 2];
                for (c, out_s) in s.iter_mut().enumerate().take(ch) {
                    *out_s = a[c] + (b[c] - a[c]) * t;
                    if v.lowpass < 1.0 {
                        v.lp_state[c] += (*out_s - v.lp_state[c]) * v.lowpass;
                        *out_s = v.lp_state[c];
                    }
                    *out_s *= self.bus_gain[v.bus];
                }
                if ch == 1 {
                    s[1] = s[0];
                }
                // De-zipper gain changes.
                v.gain_l += (v.target_l - v.gain_l) * 0.002;
                v.gain_r += (v.target_r - v.gain_r) * 0.002;
                if v.fading && v.gain_l.abs() + v.gain_r.abs() < 1e-4 {
                    v.done = true;
                    break;
                }
                if channels == 1 {
                    out[f] += (s[0] * v.gain_l + s[1] * v.gain_r) * 0.5;
                } else {
                    out[f * channels] += s[0] * v.gain_l;
                    out[f * channels + 1] += s[1] * v.gain_r;
                }
                v.pos += v.step;
            }
        }
        self.voices.retain(|v| !v.done);
        for s in out.iter_mut() {
            // Soft clip.
            let x = *s * self.master;
            *s = x / (1.0 + x.abs() * 0.3);
        }
    }
}

pub struct Audio {
    sounds: HashMap<String, Sound>,
    mixer: Arc<Mutex<Mixer>>,
    _stream: Option<cpal::Stream>,
    out_rate: f32,
    next: u64,
    listener: (Vec3, Vec3),
    params: HashMap<u64, Play>,
}

impl Audio {
    pub fn silent() -> Self {
        let mixer = Arc::new(Mutex::new(Mixer { voices: Vec::new(), master: 0.8, bus_gain: [1.0; BUSES] }));
        Self { sounds: HashMap::new(), mixer, _stream: None, out_rate: 0., next: 1, listener: (Vec3::ZERO, Vec3::X), params: HashMap::new() }
    }

    /// Deterministic stereo output for replays and sound checks, interleaved at 48 kHz.
    pub fn offline() -> (Self, impl Fn(&mut [f32])) {
        let mut audio = Self::silent();
        audio.out_rate = 48000.;
        let mixer = audio.mixer.clone();
        (audio, move |out| mixer.lock().unwrap().render(out, 2))
    }

    /// Opens the default output device; on failure audio is silently disabled.
    pub fn new() -> Self {
        let mut audio = Self::silent();
        if std::env::var_os("DIRGON_NO_AUDIO").is_some_and(|v| v != "0") {
            return audio;
        }
        match Self::open(audio.mixer.clone()) {
            Ok((stream, rate)) => { audio._stream = stream; audio.out_rate = rate; }
            Err(e) => log::warn!("audio disabled: {e:#}"),
        }
        audio
    }

    fn open(mixer: Arc<Mutex<Mixer>>) -> Result<(Option<cpal::Stream>, f32)> {
        let host = cpal::default_host();
        let device = host.default_output_device().context("no output device")?;
        let cfg = device.default_output_config().context("no output config")?;
        let channels = cfg.channels() as usize;
        let rate = cfg.sample_rate().0 as f32;
        let config: cpal::StreamConfig = cfg.clone().into();
        let stream = match cfg.sample_format() {
            cpal::SampleFormat::F32 => device.build_output_stream(
                &config,
                move |data: &mut [f32], _| {
                    if let Ok(mut m) = mixer.lock() {
                        m.render(data, channels);
                    }
                },
                |e| log::warn!("audio stream error: {e}"),
                None,
            )?,
            cpal::SampleFormat::I16 => {
                let mut buf = Vec::new();
                device.build_output_stream(
                    &config,
                    move |data: &mut [i16], _| {
                        buf.resize(data.len(), 0.0f32);
                        if let Ok(mut m) = mixer.lock() {
                            m.render(&mut buf, channels);
                        }
                        for (o, s) in data.iter_mut().zip(&buf) {
                            *o = (s.clamp(-1.0, 1.0) * 32767.0) as i16;
                        }
                    },
                    |e| log::warn!("audio stream error: {e}"),
                    None,
                )?
            }
            f => anyhow::bail!("unsupported sample format {f:?}"),
        };
        stream.play()?;
        log::info!("audio: {} @ {} Hz, {} ch", device.name().unwrap_or_default(), rate, channels);
        Ok((Some(stream), rate))
    }

    pub fn enabled(&self) -> bool {
        self.out_rate > 0.
    }

    /// Load a 16-bit/float WAV file (mono or stereo, any rate) under `name`.
    pub fn load_wav(&mut self, name: &str, path: impl AsRef<Path>) -> Result<()> {
        let mut r = hound::WavReader::open(path.as_ref()).with_context(|| format!("{}", path.as_ref().display()))?;
        let spec = r.spec();
        let ch = spec.channels as usize;
        let samples: Vec<f32> = match spec.sample_format {
            hound::SampleFormat::Int => {
                let scale = 1.0 / (1i64 << (spec.bits_per_sample - 1)) as f32;
                r.samples::<i32>().map(|s| s.unwrap_or(0) as f32 * scale).collect()
            }
            hound::SampleFormat::Float => r.samples::<f32>().map(|s| s.unwrap_or(0.0)).collect(),
        };
        let data: Vec<f32> = if ch == 2 { samples } else { samples.chunks(ch).map(|c| c.iter().sum::<f32>() / ch as f32).collect() };
        self.sounds.insert(name.to_string(), Sound { data: Arc::new(data), rate: spec.sample_rate as f32, channels: if ch == 2 { 2 } else { 1 } });
        Ok(())
    }

    /// Register mono PCM samples (-1..1) generated or decoded by the game under `name`.
    pub fn load_pcm(&mut self, name: &str, samples: Vec<f32>, sample_rate: u32) {
        self.load_pcm_channels(name, samples, 1, sample_rate);
    }

    /// Register interleaved PCM (-1..1): stereo stays stereo, more channels are averaged to mono.
    pub fn load_pcm_channels(&mut self, name: &str, samples: Vec<f32>, channels: usize, sample_rate: u32) {
        let (data, channels) = match channels {
            0 | 1 => (samples, 1),
            2 => (samples, 2),
            n => (samples.chunks(n).map(|c| c.iter().sum::<f32>() / n as f32).collect(), 1),
        };
        self.sounds.insert(name.to_string(), Sound { data: Arc::new(data), rate: sample_rate as f32, channels });
    }

    /// Duration of a loaded sound in seconds.
    pub fn duration(&self, name: &str) -> Option<f32> {
        self.sounds.get(name).map(|s| (s.data.len() / s.channels) as f32 / s.rate)
    }

    pub fn has(&self, name: &str) -> bool {
        self.sounds.contains_key(name)
    }

    pub fn set_listener(&mut self, pos: Vec3, right: Vec3) {
        self.listener = (pos, right.normalize_or(Vec3::X));
    }

    fn gains(&self, p: &Play) -> (f32, f32) {
        match p.pos {
            None => (p.gain, p.gain),
            Some(pos) => {
                let d = pos - self.listener.0;
                let dist = d.length();
                let att = (p.min_dist / dist.max(p.min_dist)).powf(1.1) * (1.0 - (dist / 220.0).min(1.0));
                let pan = if dist > 0.01 { d.dot(self.listener.1) / dist } else { 0.0 };
                let l = ((1.0 - pan) * 0.5).sqrt() * std::f32::consts::SQRT_2;
                let r = ((1.0 + pan) * 0.5).sqrt() * std::f32::consts::SQRT_2;
                (p.gain * att * l.min(1.2), p.gain * att * r.min(1.2))
            }
        }
    }

    pub fn play(&mut self, name: &str, p: Play) -> Option<VoiceId> {
        if !self.enabled() {
            return None;
        }
        let s = self.sounds.get(name)?;
        let len = s.data.len() / s.channels;
        if len == 0 {
            return None;
        }
        let n = len as f64;
        let mut pos = (p.start_sec.max(0.0) as f64) * s.rate as f64;
        if p.looped {
            pos = pos.rem_euclid(n);
        } else if pos >= n {
            return None;
        }
        let (l, r) = self.gains(&p);
        if !p.looped && l + r < 0.002 {
            return None;
        }
        let id = self.next;
        self.next += 1;
        let v = Voice {
            id,
            source: Source::Pcm(s.data.clone()),
            rate: s.rate,
            channels: s.channels,
            bus: p.bus as usize,
            lowpass: p.lowpass.clamp(0.001, 1.0),
            lp_state: [0.0; 2],
            pos,
            step: (s.rate / self.out_rate * p.pitch) as f64,
            gain_l: l,
            gain_r: r,
            target_l: l,
            target_r: r,
            looped: p.looped,
            fading: false,
            done: false,
        };
        if let Ok(mut m) = self.mixer.lock() {
            if m.voices.len() > 96 {
                // Drop the oldest non-music one-shot to stay within budget.
                if let Some(i) = m
                    .voices
                    .iter()
                    .position(|v| !v.looped && v.bus != Bus::Music as usize)
                    .or_else(|| m.voices.iter().position(|v| !v.looped))
                {
                    m.voices.remove(i);
                }
            }
            m.voices.push(v);
        }
        if p.looped {
            self.params.insert(id, p);
        }
        Some(VoiceId(id))
    }

    /// Stream a compressed mono QOA track, decoding one frame at a time inside the mixer.
    pub fn play_qoa(&mut self, bytes: Arc<[u8]>, total_samples: usize, rate: u32, p: Play) -> Option<VoiceId> {
        if !self.enabled() || total_samples == 0 || rate == 0 || bytes.len() != qoa::encoded_len(total_samples) {
            return None;
        }
        let rate_f = rate as f32;
        let n = total_samples as f64;
        let mut pos = (p.start_sec.max(0.0) as f64) * rate_f as f64;
        if p.looped {
            pos = pos.rem_euclid(n);
        } else if pos >= n {
            return None;
        }
        let (l, r) = self.gains(&p);
        let start_frame = (pos as usize) / qoa::FRAME_LEN;
        let mut buf = Box::new([0.0f32; qoa::FRAME_LEN]);
        qoa::decode_frame(&bytes, total_samples, start_frame, &mut buf);
        let (gain_l, gain_r) = if p.start_sec > 0.01 { (0.0, 0.0) } else { (l, r) };
        let id = self.next;
        self.next += 1;
        let v = Voice {
            id,
            source: Source::Qoa {
                bytes,
                total_samples,
                cached_frame: start_frame,
                buf,
            },
            rate: rate_f,
            channels: 1,
            bus: p.bus as usize,
            lowpass: p.lowpass.clamp(0.001, 1.0),
            lp_state: [0.0; 2],
            pos,
            step: (rate_f / self.out_rate * p.pitch) as f64,
            gain_l,
            gain_r,
            target_l: l,
            target_r: r,
            looped: p.looped,
            fading: false,
            done: false,
        };
        if let Ok(mut m) = self.mixer.lock() {
            let live: Vec<u64> = m.voices.iter().map(|v| v.id).collect();
            self.params.retain(|k, _| live.contains(k));
            if m.voices.len() > 96 {
                if let Some(i) = m
                    .voices
                    .iter()
                    .position(|v| !v.looped && v.bus != Bus::Music as usize)
                    .or_else(|| m.voices.iter().position(|v| !v.looped))
                {
                    let dropped = m.voices.remove(i).id;
                    self.params.remove(&dropped);
                }
            }
            m.voices.push(v);
        }
        self.params.insert(id, p);
        Some(VoiceId(id))
    }

    /// Update a looping voice (e.g. engine pitch, siren position).
    pub fn update(&mut self, id: VoiceId, gain: f32, pitch: f32, pos: Option<Vec3>) {
        let Some(p) = self.params.get_mut(&id.0) else { return };
        p.gain = gain;
        p.pitch = pitch;
        p.pos = pos;
        let p = *p;
        let (l, r) = self.gains(&p);
        let rate = self.out_rate;
        if let Ok(mut m) = self.mixer.lock()
            && let Some(v) = m.voices.iter_mut().find(|v| v.id == id.0) {
                v.target_l = l;
                v.target_r = r;
                v.step = (v.rate / rate * pitch) as f64;
            }
    }

    /// Change the low-pass of a looping voice (e.g. muffle music under a menu).
    pub fn set_lowpass(&mut self, id: VoiceId, lowpass: f32) {
        if let Ok(mut m) = self.mixer.lock()
            && let Some(v) = m.voices.iter_mut().find(|v| v.id == id.0) {
                v.lowpass = lowpass.clamp(0.001, 1.0);
            }
    }

    pub fn is_playing(&self, id: VoiceId) -> bool {
        self.mixer.lock().map(|m| m.voices.iter().any(|v| v.id == id.0)).unwrap_or(false)
    }

    /// Stop every voice (e.g. when leaving a match).
    pub fn stop_all(&mut self) {
        self.params.clear();
        if let Ok(mut m) = self.mixer.lock() {
            m.voices.clear();
        }
    }

    pub fn stop_one_shots(&mut self) {
        if let Ok(mut m) = self.mixer.lock() {
            m.voices.retain(|v| v.looped);
            let live: Vec<u64> = m.voices.iter().map(|v| v.id).collect();
            self.params.retain(|k, _| live.contains(k));
        }
    }

    /// Smoothly fade a voice to silence and remove it.
    pub fn fade_out(&mut self, id: VoiceId) {
        self.params.remove(&id.0);
        if let Ok(mut m) = self.mixer.lock()
            && let Some(v) = m.voices.iter_mut().find(|v| v.id == id.0)
        {
            v.target_l = 0.0;
            v.target_r = 0.0;
            v.fading = true;
            v.looped = false;
        }
    }

    /// Volume of a bus (0..1+); applies to playing voices immediately.
    pub fn set_bus_gain(&mut self, bus: Bus, gain: f32) {
        if let Ok(mut m) = self.mixer.lock() {
            m.bus_gain[bus as usize] = gain.max(0.0);
        }
    }

    pub fn stop(&mut self, id: VoiceId) {
        self.params.remove(&id.0);
        if let Ok(mut m) = self.mixer.lock() {
            m.voices.retain(|v| v.id != id.0);
        }
    }

    pub fn set_master(&mut self, v: f32) {
        if let Ok(mut m) = self.mixer.lock() {
            m.master = v;
        }
    }
}

impl Default for Audio {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixer_applies_bus_gain_and_lowpass() {
        let data = Arc::new(vec![1.0f32; 64]);
        let mk = |bus: usize, lowpass: f32| Voice {
            id: 1,
            source: Source::Pcm(data.clone()),
            rate: 48000.0,
            channels: 1,
            bus,
            lowpass,
            lp_state: [0.0; 2],
            pos: 0.0,
            step: 1.0,
            gain_l: 1.0,
            gain_r: 1.0,
            target_l: 1.0,
            target_r: 1.0,
            looped: false,
            fading: false,
            done: false,
        };
        let mut m = Mixer { voices: vec![mk(1, 1.0)], master: 1.0, bus_gain: [1.0; BUSES] };
        m.bus_gain[Bus::Music as usize] = 0.;
        let mut out = vec![0.0; 16];
        m.render(&mut out, 2);
        assert!(out.iter().all(|s| *s == 0.0), "muted music bus");
        let mut m = Mixer { voices: vec![mk(0, 0.1)], master: 1.0, bus_gain: [1.0; BUSES] };
        m.render(&mut out, 2);
        assert!(out[0] < out[14] && out[14] < 1.0, "low-pass ramps up: {:?}", out);
    }

    #[test]
    fn stereo_voice_keeps_its_sides() {
        // Left channel 1.0, right channel -1.0.
        let data = Arc::new([1.0f32, -1.0].repeat(32));
        let v = Voice { id: 1, source: Source::Pcm(data), rate: 48000.0, channels: 2, bus: 0, lowpass: 1.0, lp_state: [0.0; 2], pos: 0.0, step: 1.0,
            gain_l: 1.0, gain_r: 1.0, target_l: 1.0, target_r: 1.0, looped: false, fading: false, done: false };
        let mut m = Mixer { voices: vec![v], master: 1.0, bus_gain: [1.0; BUSES] };
        let mut out = vec![0.0; 8];
        m.render(&mut out, 2);
        assert!(out[0] > 0.5 && out[1] < -0.5, "{out:?}");
        let mut a = Audio::silent();
        a.load_pcm_channels("st", vec![0.0; 96000], 2, 48000);
        assert_eq!(a.duration("st"), Some(1.0));
    }

    #[test]
    fn muted_loop_keeps_its_phase() {
        let (mut a, render) = Audio::offline();
        a.load_pcm("loop", vec![0., 1., -1.], 48000);
        let id = a.play("loop", Play { looped: true, gain: 0., ..Play::default() }).unwrap();
        let mut stereo = [1.; 14];
        render(&mut stereo);
        assert_eq!(stereo, [0.; 14]);
        a.update(id, 1., 1., None);
        render(&mut stereo);
        assert!(stereo[0] > 0. && stereo[2] < 0.);
    }
    #[test]
    fn pcm_registration_without_device() {
        let mut a = Audio::silent();
        a.load_pcm("beep", vec![0.0; 24000], 48000);
        assert!(a.has("beep"));
        assert_eq!(a.duration("beep"), Some(0.5));
        assert!(a.play("beep", Play::default()).is_none(), "no device: silent no-op");
    }

    #[test]
    fn qoa_streaming_matches_pcm_across_frames_loops_and_seeks() {
        let len = qoa::FRAME_LEN + 370;
        let samples: Vec<i16> = (0..len)
            .map(|i| {
                let t = i as f32 / 24000.0;
                ((0.5 * (std::f32::consts::TAU * 330.0 * t).sin()) * 24000.0) as i16
            })
            .collect();
        let bytes: Arc<[u8]> = qoa::encode(&samples).into();
        let pcm = qoa::decode_all(&bytes, len);

        let (mut a1, r1) = Audio::offline();
        let (mut a2, r2) = Audio::offline();
        a1.load_pcm("full", pcm, 24000);
        // First compare starting at 0 across the frame boundary and loop seam.
        a1.play("full", Play { looped: true, bus: Bus::Music, ..Play::default() }).unwrap();
        a2.play_qoa(bytes.clone(), len, 24000, Play { looped: true, bus: Bus::Music, ..Play::default() }).unwrap();
        let mut o1 = vec![0.0f32; 28000];
        let mut o2 = vec![0.0f32; 28000];
        r1(&mut o1);
        r2(&mut o2);
        let max_diff = o1.iter().zip(&o2).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 1e-6, "max_diff={max_diff}");

        // Compare seek start_sec = 0.213 (past frame 0 into frame 1: 0.213*24000 = 5112, crosses into frame 1 at sample 5120).
        a1.stop_all();
        a2.stop_all();
        a1.play("full", Play { looped: true, bus: Bus::Music, start_sec: 0.213, ..Play::default() }).unwrap();
        a2.play_qoa(bytes, len, 24000, Play { looped: true, bus: Bus::Music, start_sec: 0.213, ..Play::default() }).unwrap();
        // Skip first 4000 frames (~83 ms) so start_sec fade-in has settled, wait: compare PCM ramp-free after noting QOA fades in from 0.
        let mut s1 = vec![0.0f32; 20000];
        let mut s2 = vec![0.0f32; 20000];
        r1(&mut s1);
        r2(&mut s2);
        assert!(s2[0].abs() < 0.01, "seek should fade in smoothly: {}", s2[0]);
        let tail_diff = s1[18000..].iter().zip(&s2[18000..]).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(tail_diff < 1e-4, "tail_diff={tail_diff}");
    }

    #[test]
    fn fade_out_silences_and_removes_voice() {
        let len = 4800;
        let samples: Vec<i16> = vec![16000; len];
        let bytes: Arc<[u8]> = qoa::encode(&samples).into();
        let (mut a, render) = Audio::offline();
        let id = a.play_qoa(bytes, len, 24000, Play { looped: true, bus: Bus::Music, gain: 0.5, ..Play::default() }).unwrap();
        let mut out = vec![0.0f32; 1024];
        render(&mut out);
        assert!(out.iter().any(|&x| x.abs() > 0.1));
        assert!(a.is_playing(id));
        a.fade_out(id);
        for _ in 0..20 {
            render(&mut out);
        }
        assert!(!a.is_playing(id));
        assert!(out.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn non_looped_qoa_voice_updates_3d_position() {
        let len = 24000;
        let samples: Vec<i16> = (0..len)
            .map(|i| ((0.5 * (std::f32::consts::TAU * 440.0 * i as f32 / 24000.0).sin()) * 24000.0) as i16)
            .collect();
        let bytes: Arc<[u8]> = qoa::encode(&samples).into();
        let (mut a, render) = Audio::offline();
        a.set_listener(Vec3::ZERO, Vec3::X);
        let id = a.play_qoa(
            bytes,
            len,
            24000,
            Play { looped: false, bus: Bus::Music, pos: Some(Vec3::X * -8.0), min_dist: 4.0, gain: 0.6, ..Play::default() },
        ).unwrap();
        let mut out = vec![0.0f32; 4800];
        render(&mut out);
        let energy = |buf: &[f32], ch: usize| buf.iter().skip(ch).step_by(2).map(|x| x * x).sum::<f32>();
        assert!(energy(&out, 0) > 4.0 * energy(&out, 1), "expected left pan");

        a.update(id, 0.6, 1.0, Some(Vec3::X * 8.0));
        // Advance past de-zippering
        render(&mut out);
        render(&mut out);
        assert!(energy(&out, 1) > 4.0 * energy(&out, 0), "expected right pan");
    }
}
