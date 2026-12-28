//! Pure-Rust mono QOA (Quite OK Audio) codec for streaming emote music.
//! Frames hold up to [`FRAME_LEN`] (5,120) mono samples at 24 kHz in 2,064 bytes.

pub const SLICE_LEN: usize = 20;
pub const SLICES_PER_FRAME: usize = 256;
pub const FRAME_LEN: usize = SLICE_LEN * SLICES_PER_FRAME;
pub const FRAME_HEADER_BYTES: usize = 16;
pub const FRAME_BYTES: usize = FRAME_HEADER_BYTES + SLICES_PER_FRAME * 8;

const QUANT_TAB: [i32; 17] = [7, 7, 7, 5, 5, 3, 3, 1, 0, 0, 2, 2, 4, 4, 6, 6, 6];

const RECIPROCAL_TAB: [i32; 16] = [
    65536, 9363, 3121, 1457, 781, 475, 311, 216, 156, 117, 90, 71, 57, 47, 39, 32,
];

const DEQUANT: [[i32; 8]; 16] = [
    [1, -1, 3, -3, 5, -5, 7, -7],
    [5, -5, 18, -18, 32, -32, 49, -49],
    [16, -16, 53, -53, 95, -95, 147, -147],
    [34, -34, 113, -113, 203, -203, 315, -315],
    [63, -63, 210, -210, 378, -378, 588, -588],
    [104, -104, 345, -345, 621, -621, 966, -966],
    [158, -158, 528, -528, 950, -950, 1477, -1477],
    [228, -228, 760, -760, 1368, -1368, 2128, -2128],
    [316, -316, 1053, -1053, 1895, -1895, 2947, -2947],
    [422, -422, 1405, -1405, 2529, -2529, 3934, -3934],
    [548, -548, 1828, -1828, 3290, -3290, 5117, -5117],
    [696, -696, 2320, -2320, 4176, -4176, 6496, -6496],
    [868, -868, 2893, -2893, 5207, -5207, 8099, -8099],
    [1064, -1064, 3548, -3548, 6386, -6386, 9933, -9933],
    [1286, -1286, 4288, -4288, 7718, -7718, 12005, -12005],
    [1536, -1536, 5120, -5120, 9216, -9216, 14336, -14336],
];

#[derive(Clone, Copy, Debug)]
struct Lms {
    history: [i32; 4],
    weights: [i32; 4],
}

impl Lms {
    fn new() -> Self {
        Self {
            history: [0; 4],
            weights: [0, 0, -(1 << 13), 1 << 14],
        }
    }

    fn from_header(bytes: &[u8]) -> Self {
        let rd = |i: usize| i16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]) as i32;
        Self {
            history: [rd(0), rd(1), rd(2), rd(3)],
            weights: [rd(4), rd(5), rd(6), rd(7)],
        }
    }

    fn write_header(&mut self, out: &mut Vec<u8>) {
        for h in &mut self.history {
            *h = (*h).clamp(i16::MIN as i32, i16::MAX as i32);
            out.extend_from_slice(&(*h as i16).to_le_bytes());
        }
        for w in &mut self.weights {
            *w = (*w).clamp(i16::MIN as i32, i16::MAX as i32);
            out.extend_from_slice(&(*w as i16).to_le_bytes());
        }
    }

    fn predict(&self) -> i32 {
        let sum = self.weights[0] as i64 * self.history[0] as i64
            + self.weights[1] as i64 * self.history[1] as i64
            + self.weights[2] as i64 * self.history[2] as i64
            + self.weights[3] as i64 * self.history[3] as i64;
        (sum >> 13) as i32
    }

    fn update(&mut self, sample: i32, residual: i32) {
        let delta = residual >> 4;
        for i in 0..4 {
            self.weights[i] += if self.history[i] < 0 { -delta } else { delta };
        }
        self.history[0] = self.history[1];
        self.history[1] = self.history[2];
        self.history[2] = self.history[3];
        self.history[3] = sample;
    }

    fn weights_penalty(&self) -> i64 {
        let sum_sq = self.weights[0] as i64 * self.weights[0] as i64
            + self.weights[1] as i64 * self.weights[1] as i64
            + self.weights[2] as i64 * self.weights[2] as i64
            + self.weights[3] as i64 * self.weights[3] as i64;
        let penalty = (sum_sq >> 18) - 0x8ff;
        if penalty > 0 { penalty * penalty } else { 0 }
    }
}

#[inline]
fn qoa_div(v: i32, sf: usize) -> i32 {
    let reciprocal = RECIPROCAL_TAB[sf] as i64;
    let n = (v as i64 * reciprocal + (1 << 15)) >> 16;
    let n = n + ((v > 0) as i64 - (v < 0) as i64) - ((n > 0) as i64 - (n < 0) as i64);
    n as i32
}

#[inline]
fn clamp_i16(v: i32) -> i32 {
    v.clamp(i16::MIN as i32, i16::MAX as i32)
}

pub fn encoded_len(total_samples: usize) -> usize {
    let full = total_samples / FRAME_LEN;
    let rem = total_samples % FRAME_LEN;
    full * FRAME_BYTES
        + if rem > 0 {
            FRAME_HEADER_BYTES + rem.div_ceil(SLICE_LEN) * 8
        } else {
            0
        }
}

pub fn encode(samples: &[i16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(encoded_len(samples.len()));
    let mut lms = Lms::new();
    let mut prev_sf = 0usize;

    for frame in samples.chunks(FRAME_LEN) {
        lms.write_header(&mut out);
        for slice in frame.chunks(SLICE_LEN) {
            let mut best_rank = i64::MAX;
            let mut best_slice = 0u64;
            let mut best_lms = lms;
            let mut best_sf = prev_sf;

            for sfi in 0..16 {
                let sf = (prev_sf + sfi) & 15;
                let mut cur = lms;
                let mut packed = (sf as u64) << 60;
                let mut rank = 0i64;
                let mut shift = 57u32;

                for &sample in slice {
                    let s = sample as i32;
                    let predicted = cur.predict();
                    let residual = s - predicted;
                    let scaled = qoa_div(residual, sf);
                    let clamped = scaled.clamp(-8, 8);
                    let quantized = QUANT_TAB[(clamped + 8) as usize] as usize;
                    let dequantized = DEQUANT[sf][quantized];
                    let reconstructed = clamp_i16(predicted + dequantized);

                    let penalty = cur.weights_penalty();
                    let err = (s - reconstructed) as i64;
                    let err_sq = err * err;
                    rank += err_sq + penalty;
                    if rank > best_rank {
                        break;
                    }

                    cur.update(reconstructed, dequantized);
                    packed |= (quantized as u64) << shift;
                    shift = shift.saturating_sub(3);
                }

                if rank < best_rank {
                    best_rank = rank;
                    best_slice = packed;
                    best_lms = cur;
                    best_sf = sf;
                }
            }

            lms = best_lms;
            prev_sf = best_sf;
            out.extend_from_slice(&best_slice.to_le_bytes());
        }
    }

    debug_assert_eq!(out.len(), encoded_len(samples.len()));
    out
}

pub fn decode_frame(
    bytes: &[u8],
    total_samples: usize,
    frame_index: usize,
    out: &mut [f32; FRAME_LEN],
) -> usize {
    let start_sample = match frame_index.checked_mul(FRAME_LEN) {
        Some(s) if s < total_samples => s,
        _ => return 0,
    };
    let count = (total_samples - start_sample).min(FRAME_LEN);
    let slices = count.div_ceil(SLICE_LEN);
    let offset = match frame_index.checked_mul(FRAME_BYTES) {
        Some(o) => o,
        None => return 0,
    };
    let end = match offset
        .checked_add(FRAME_HEADER_BYTES)
        .and_then(|o| o.checked_add(slices * 8))
    {
        Some(e) if e <= bytes.len() => e,
        _ => return 0,
    };

    let frame = &bytes[offset..end];
    let mut lms = Lms::from_header(&frame[..FRAME_HEADER_BYTES]);
    let mut pos = FRAME_HEADER_BYTES;
    let mut written = 0usize;

    for _ in 0..slices {
        let packed = u64::from_le_bytes(frame[pos..pos + 8].try_into().unwrap());
        pos += 8;
        let sf = ((packed >> 60) & 0xf) as usize;
        let take = (count - written).min(SLICE_LEN);
        for j in 0..take {
            let quantized = ((packed >> (57 - 3 * j)) & 0x7) as usize;
            let predicted = lms.predict();
            let dequantized = DEQUANT[sf][quantized];
            let reconstructed = clamp_i16(predicted + dequantized);
            lms.update(reconstructed, dequantized);
            out[written + j] = reconstructed as f32 * (1.0 / 32768.0);
        }
        written += take;
    }

    written
}

pub fn first_sample(bytes: &[u8], total_samples: usize, frame_index: usize) -> f32 {
    let start_sample = match frame_index.checked_mul(FRAME_LEN) {
        Some(s) if s < total_samples => s,
        _ => return 0.0,
    };
    let offset = match frame_index.checked_mul(FRAME_BYTES) {
        Some(o) => o,
        None => return 0.0,
    };
    let end = match offset.checked_add(FRAME_HEADER_BYTES + 8) {
        Some(e) if e <= bytes.len() => e,
        _ => return 0.0,
    };
    let lms = Lms::from_header(&bytes[offset..offset + FRAME_HEADER_BYTES]);
    let packed = u64::from_le_bytes(
        bytes[offset + FRAME_HEADER_BYTES..end]
            .try_into()
            .unwrap(),
    );
    let sf = ((packed >> 60) & 0xf) as usize;
    let q0 = ((packed >> 57) & 0x7) as usize;
    let reconstructed = clamp_i16(lms.predict() + DEQUANT[sf][q0]);
    let _ = start_sample;
    reconstructed as f32 * (1.0 / 32768.0)
}

pub fn decode_all(bytes: &[u8], total_samples: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(total_samples);
    let frames = total_samples.div_ceil(FRAME_LEN);
    let mut buf = [0.0f32; FRAME_LEN];
    for frame_index in 0..frames {
        let count = decode_frame(bytes, total_samples, frame_index, &mut buf);
        if count == 0 {
            break;
        }
        out.extend_from_slice(&buf[..count]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    fn signal(len: usize) -> Vec<i16> {
        (0..len)
            .map(|i| {
                let t = i as f32 / 24000.0;
                let s = 0.45 * (TAU * 220.0 * t).sin()
                    + 0.25 * (TAU * 440.0 * t + 0.3).sin()
                    + 0.15 * (TAU * 880.0 * t + 1.1).sin();
                (s * 24000.0).round().clamp(-32768.0, 32767.0) as i16
            })
            .collect()
    }

    #[test]
    fn round_trip_lengths_snr_and_random_access() {
        for len in [0, 1, 19, 20, 21, 5120, 5121, 12347] {
            let src = signal(len);
            let encoded = encode(&src);
            assert_eq!(encoded.len(), encoded_len(len), "len={len}");

            let decoded = decode_all(&encoded, len);
            assert_eq!(decoded.len(), len, "len={len}");
            assert!(decoded.iter().all(|&s| s.is_finite() && (-1.0..=1.0).contains(&s)));

            let frames = len.div_ceil(FRAME_LEN);
            let mut buf = [0.0f32; FRAME_LEN];
            for f in 0..frames {
                let n = decode_frame(&encoded, len, f, &mut buf);
                assert_eq!(&buf[..n], &decoded[f * FRAME_LEN..f * FRAME_LEN + n]);
                assert_eq!(first_sample(&encoded, len, f), decoded[f * FRAME_LEN]);
            }

            if len >= 256 {
                let sig_e: f64 = src.iter().map(|&x| (x as f64 / 32768.0).powi(2)).sum();
                let err_e: f64 = src
                    .iter()
                    .zip(&decoded)
                    .map(|(&a, &b)| (a as f64 / 32768.0 - b as f64).powi(2))
                    .sum();
                let snr = 10.0 * (sig_e / err_e.max(1e-18)).log10();
                assert!(snr > 35.0, "len={len} snr={snr:.2} dB");
            }
        }
    }
}
