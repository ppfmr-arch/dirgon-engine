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

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VoiceId(u64);

/// Mixer bus a voice is routed to; each bus has its own volume.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Bus {
    #[default]
    Sfx = 0,
    Music = 1,
    Ui = 2,
}

const BUSES: usize = 3;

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
}

impl Default for Play {
    fn default() -> Self {
        Self { gain: 1.0, pitch: 1.0, looped: false, pos: None, min_dist: 3.0, bus: Bus::Sfx, lowpass: 1.0 }
    }
}

struct Sound {
    /// Interleaved samples, `channels` (1 or 2) per frame.
    data: Arc<Vec<f32>>,
    rate: f32,
    channels: usize,
}

struct Voice {
    id: u64,
    data: Arc<Vec<f32>>,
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
            let len = v.data.len() / ch;
            let n = len as f64;
            for f in 0..frames {
                if v.pos >= n {
                    if v.looped {
                        v.pos -= n;
                    } else {
                        v.done = true;
                        break;
                    }
                }
                let i = v.pos as usize;
                let t = (v.pos - i as f64) as f32;
                let next = if i + 1 < len { Some(i + 1) } else if v.looped { Some(0) } else { None };
                // Left, and right (= left for mono sounds).
                let mut s = [0.0f32; 2];
                for (c, out_s) in s.iter_mut().enumerate().take(ch) {
                    let a = v.data[i * ch + c];
                    let b = next.map_or(0.0, |j| v.data[j * ch + c]);
                    *out_s = a + (b - a) * t;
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
    /// Opens the default output device; on failure audio is silently disabled.
    pub fn new() -> Self {
        let mixer = Arc::new(Mutex::new(Mixer { voices: Vec::new(), master: 0.8, bus_gain: [1.0; BUSES] }));
        let (stream, rate) = match Self::open(mixer.clone()) {
            Ok(v) => v,
            Err(e) => {
                log::warn!("audio disabled: {e:#}");
                (None, 48000.0)
            }
        };
        Self { sounds: HashMap::new(), mixer, _stream: stream, out_rate: rate, next: 1, listener: (Vec3::ZERO, Vec3::X), params: HashMap::new() }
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
        self._stream.is_some()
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
        let (l, r) = self.gains(&p);
        if !p.looped && l + r < 0.002 {
            return None;
        }
        let id = self.next;
        self.next += 1;
        let v = Voice {
            id,
            data: s.data.clone(),
            rate: s.rate,
            channels: s.channels,
            bus: p.bus as usize,
            lowpass: p.lowpass.clamp(0.001, 1.0),
            lp_state: [0.0; 2],
            pos: 0.0,
            step: (s.rate / self.out_rate * p.pitch) as f64,
            gain_l: l,
            gain_r: r,
            target_l: l,
            target_r: r,
            looped: p.looped,
            done: false,
        };
        if let Ok(mut m) = self.mixer.lock() {
            if m.voices.len() > 96 {
                // Drop the oldest one-shot to stay within budget.
                if let Some(i) = m.voices.iter().position(|v| !v.looped) {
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
            data: data.clone(),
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
            done: false,
        };
        let mut m = Mixer { voices: vec![mk(1, 1.0)], master: 1.0, bus_gain: [1.0, 0.0, 1.0] };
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
        let v = Voice { id: 1, data, rate: 48000.0, channels: 2, bus: 0, lowpass: 1.0, lp_state: [0.0; 2], pos: 0.0, step: 1.0,
            gain_l: 1.0, gain_r: 1.0, target_l: 1.0, target_r: 1.0, looped: false, done: false };
        let mut m = Mixer { voices: vec![v], master: 1.0, bus_gain: [1.0; BUSES] };
        let mut out = vec![0.0; 8];
        m.render(&mut out, 2);
        assert!(out[0] > 0.5 && out[1] < -0.5, "{out:?}");
        let mut a = Audio { sounds: HashMap::new(), mixer: Arc::new(Mutex::new(Mixer::default())), _stream: None, out_rate: 48000.0, next: 1, listener: (Vec3::ZERO, Vec3::X), params: HashMap::new() };
        a.load_pcm_channels("st", vec![0.0; 96000], 2, 48000);
        assert_eq!(a.duration("st"), Some(1.0));
    }

    #[test]
    fn pcm_registration_without_device() {
        let mut a = Audio { sounds: HashMap::new(), mixer: Arc::new(Mutex::new(Mixer::default())), _stream: None, out_rate: 48000.0, next: 1, listener: (Vec3::ZERO, Vec3::X), params: HashMap::new() };
        a.load_pcm("beep", vec![0.0; 24000], 48000);
        assert!(a.has("beep"));
        assert_eq!(a.duration("beep"), Some(0.5));
        assert!(a.play("beep", Play::default()).is_none(), "no device: silent no-op");
    }
}
