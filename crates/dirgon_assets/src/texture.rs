use anyhow::{Context, Result};
use rayon::prelude::*;
use std::path::Path;

/// How texel values should be interpreted (drives GPU format and mip filtering).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TexKind {
    /// Colour data stored in sRGB (base colour, emissive).
    Srgb,
    /// Linear data (roughness/metal/AO, masks).
    Linear,
    /// Tangent-space normal map (renormalised while building mips).
    Normal,
}

/// RGBA8 texture with a full CPU-built mip chain.
#[derive(Clone)]
pub struct TextureData {
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub kind: TexKind,
    /// mips[0] is full resolution, each level is RGBA8 tightly packed.
    pub mips: Vec<Vec<u8>>,
}

impl std::fmt::Debug for TextureData {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "TextureData({} {}x{} {:?} mips={})", self.name, self.width, self.height, self.kind, self.mips.len())
    }
}

impl TextureData {
    pub fn solid(name: &str, rgba: [u8; 4], kind: TexKind) -> Self {
        Self { name: name.into(), width: 1, height: 1, kind, mips: vec![rgba.to_vec()] }
    }

    pub fn from_rgba8(name: &str, width: u32, height: u32, rgba: Vec<u8>, kind: TexKind) -> Self {
        let mips = build_mips(rgba, width, height, kind);
        Self { name: name.into(), width, height, kind, mips }
    }

    pub fn decode(name: &str, bytes: &[u8], kind: TexKind) -> Result<Self> {
        let img = image::load_from_memory(bytes).with_context(|| format!("decoding image {name}"))?;
        let rgba = img.to_rgba8();
        let (w, h) = rgba.dimensions();
        Ok(Self::from_rgba8(name, w, h, rgba.into_raw(), kind))
    }

    pub fn load(path: impl AsRef<Path>, kind: TexKind) -> Result<Self> {
        let path = path.as_ref();
        let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        Self::decode(&path.display().to_string(), &bytes, kind)
    }

    pub fn byte_size(&self) -> usize {
        self.mips.iter().map(|m| m.len()).sum()
    }
}

fn srgb_to_linear_lut() -> &'static [f32; 256] {
    use std::sync::OnceLock;
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut t = [0.0; 256];
        for (i, v) in t.iter_mut().enumerate() {
            let c = i as f32 / 255.0;
            *v = if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) };
        }
        t
    })
}

pub fn linear_to_srgb_u8(l: f32) -> u8 {
    use std::sync::OnceLock;
    static LUT: OnceLock<Vec<u8>> = OnceLock::new();
    let lut = LUT.get_or_init(|| {
        (0..4096)
            .map(|i| {
                let l = i as f32 / 4095.0;
                let s = if l <= 0.0031308 { l * 12.92 } else { 1.055 * l.powf(1.0 / 2.4) - 0.055 };
                (s * 255.0 + 0.5).clamp(0.0, 255.0) as u8
            })
            .collect()
    });
    lut[(l.clamp(0.0, 1.0) * 4095.0 + 0.5) as usize]
}

/// Box-filtered mip chain. sRGB data is filtered in linear space, normals are renormalised.
pub fn build_mips(base: Vec<u8>, width: u32, height: u32, kind: TexKind) -> Vec<Vec<u8>> {
    let mut mips = vec![base];
    let (mut w, mut h) = (width as usize, height as usize);
    let lut = srgb_to_linear_lut();
    while w > 1 || h > 1 {
        let nw = (w / 2).max(1);
        let nh = (h / 2).max(1);
        let src = mips.last().unwrap();
        let mut dst = vec![0u8; nw * nh * 4];
        let rows = dst.par_chunks_mut(nw * 4).with_min_len((16384 / nw).max(1));
        rows.enumerate().for_each(|(y, row)| {
            let y0 = (y * 2).min(h - 1);
            let y1 = (y * 2 + 1).min(h - 1);
            for x in 0..nw {
                let x0 = (x * 2).min(w - 1);
                let x1 = (x * 2 + 1).min(w - 1);
                let idx = [(y0 * w + x0) * 4, (y0 * w + x1) * 4, (y1 * w + x0) * 4, (y1 * w + x1) * 4];
                let o = x * 4;
                match kind {
                    TexKind::Srgb => {
                        for c in 0..3 {
                            let s: f32 = idx.iter().map(|&i| lut[src[i + c] as usize]).sum::<f32>() * 0.25;
                            row[o + c] = linear_to_srgb_u8(s);
                        }
                        let a: u32 = idx.iter().map(|&i| src[i + 3] as u32).sum();
                        row[o + 3] = ((a + 2) / 4) as u8;
                    }
                    TexKind::Linear => {
                        for c in 0..4 {
                            let s: u32 = idx.iter().map(|&i| src[i + c] as u32).sum();
                            row[o + c] = ((s + 2) / 4) as u8;
                        }
                    }
                    TexKind::Normal => {
                        let mut n = [0.0f32; 3];
                        for &i in &idx {
                            for c in 0..3 {
                                n[c] += src[i + c] as f32 / 127.5 - 1.0;
                            }
                        }
                        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-6);
                        for c in 0..3 {
                            row[o + c] = ((n[c] / len * 0.5 + 0.5) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                        }
                        row[o + 3] = 255;
                    }
                }
            }
        });
        mips.push(dst);
        w = nw;
        h = nh;
    }
    mips
}

#[test]
fn mip_rows_stay_in_order() {
    let pixels = (0..512).flat_map(|y| vec![(y / 2) as u8; 512 * 4]).collect();
    let levels = build_mips(pixels, 512, 512, TexKind::Linear);
    for (y, row) in levels[1].chunks_exact(256 * 4).enumerate() {
        assert!(row.iter().all(|&v| v == y as u8));
    }
    assert_eq!(levels.last().unwrap(), &[128; 4]);
}
