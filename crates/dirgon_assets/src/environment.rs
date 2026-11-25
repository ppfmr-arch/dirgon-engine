//! HDR environment (equirectangular .hdr) → sky texture, lighting texture with mips,
//! SH9 diffuse irradiance and an analytic sun extracted from the image.

use std::path::Path;

use anyhow::{Context, Result};
use glam::Vec3;
use half::f16;

pub struct EnvironmentData {
    pub name: String,
    /// Unclamped sky for the background (RGBA f16, single level).
    pub sky_width: u32,
    pub sky_height: u32,
    pub sky: Vec<f16>,
    /// Sun-removed environment used for image-based lighting, full mip chain (RGBA f16).
    pub env_width: u32,
    pub env_height: u32,
    pub env_mips: Vec<Vec<f16>>,
    /// SH9 coefficients of irradiance/PI (cosine-convolved), RGB.
    pub sh: [[f32; 3]; 9],
    /// Direction *towards* the sun (world space, Y up).
    pub sun_direction: Vec3,
    /// Irradiance of the sun on a surface facing it (linear RGB, same units as the HDR).
    pub sun_irradiance: Vec3,
    /// Average luminance of the clamped sky (for auto exposure seeding).
    pub average_luminance: f32,
}

/// Direction for equirect texel centre (u,v in 0..1). Must match `equirect_uv` in the shaders.
pub fn equirect_dir(u: f32, v: f32) -> Vec3 {
    let phi = (u - 0.5) * std::f32::consts::TAU;
    let theta = v * std::f32::consts::PI;
    Vec3::new(theta.sin() * phi.cos(), theta.cos(), theta.sin() * phi.sin())
}

pub fn equirect_uv(d: Vec3) -> (f32, f32) {
    let u = d.z.atan2(d.x) / std::f32::consts::TAU + 0.5;
    let v = d.y.clamp(-1.0, 1.0).acos() / std::f32::consts::PI;
    (u, v)
}

fn luminance(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

fn sh_basis(d: Vec3) -> [f32; 9] {
    let (x, y, z) = (d.x, d.y, d.z);
    [
        0.282095,
        0.488603 * y,
        0.488603 * z,
        0.488603 * x,
        1.092548 * x * y,
        1.092548 * y * z,
        0.315392 * (3.0 * z * z - 1.0),
        1.092548 * x * z,
        0.546274 * (x * x - y * y),
    ]
}

impl EnvironmentData {
    pub fn load_hdr(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let t0 = std::time::Instant::now();
        let img = image::open(path).with_context(|| format!("opening HDR {}", path.display()))?;
        let rgb = img.to_rgb32f();
        let (w, h) = rgb.dimensions();
        let px: Vec<[f32; 3]> = rgb.pixels().map(|p| [p.0[0], p.0[1], p.0[2]]).collect();
        let mut env = Self::from_rgb(&path.display().to_string(), w, h, &px);
        log::info!(
            "environment {} {}x{} in {:.0} ms: sun dir {:?}, sun E {:?}, avg L {:.3}",
            path.display(),
            w,
            h,
            t0.elapsed().as_secs_f64() * 1000.0,
            env.sun_direction,
            env.sun_irradiance,
            env.average_luminance
        );
        env.name = path.display().to_string();
        Ok(env)
    }

    pub fn from_rgb(name: &str, w: u32, h: u32, px: &[[f32; 3]]) -> Self {
        let (wu, hu) = (w as usize, h as usize);
        // --- sun extraction ---------------------------------------------------------------
        let mut lum_samples: Vec<f32> = px.iter().step_by(7).map(|&c| luminance(c)).collect();
        lum_samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let median = lum_samples[lum_samples.len() / 2].max(1e-4);
        let threshold = median * 60.0;
        let d_omega_base = (std::f32::consts::TAU / w as f32) * (std::f32::consts::PI / h as f32);

        let mut clamped = px.to_vec();
        let mut sun_e = Vec3::ZERO;
        let mut sun_dir_acc = Vec3::ZERO;
        let mut sh = [[0.0f32; 3]; 9];
        let mut lum_acc = 0.0f64;
        let mut w_acc = 0.0f64;
        for y in 0..hu {
            let v = (y as f32 + 0.5) / h as f32;
            let sin_t = (v * std::f32::consts::PI).sin();
            let d_omega = d_omega_base * sin_t;
            for x in 0..wu {
                let u = (x as f32 + 0.5) / w as f32;
                let i = y * wu + x;
                let c = px[i];
                let l = luminance(c);
                let dir = equirect_dir(u, v);
                if l > threshold {
                    let k = threshold / l;
                    let cl = [c[0] * k, c[1] * k, c[2] * k];
                    let removed = Vec3::new(c[0] - cl[0], c[1] - cl[1], c[2] - cl[2]);
                    // Irradiance on a surface facing the sun ≈ radiance * solid angle.
                    sun_e += removed * d_omega;
                    sun_dir_acc += dir * luminance(removed.to_array()) * d_omega;
                    clamped[i] = cl;
                }
                let c = clamped[i];
                let basis = sh_basis(dir);
                for (k, b) in basis.iter().enumerate() {
                    for ch in 0..3 {
                        sh[k][ch] += c[ch] * b * d_omega;
                    }
                }
                lum_acc += (luminance(c) * d_omega) as f64;
                w_acc += d_omega as f64;
            }
        }
        // Cosine-lobe convolution (Ramamoorthi & Hanrahan) and divide by PI for Lambert.
        let band = [
            std::f32::consts::PI,
            2.0 * std::f32::consts::PI / 3.0,
            2.0 * std::f32::consts::PI / 3.0,
            2.0 * std::f32::consts::PI / 3.0,
            std::f32::consts::PI / 4.0,
            std::f32::consts::PI / 4.0,
            std::f32::consts::PI / 4.0,
            std::f32::consts::PI / 4.0,
            std::f32::consts::PI / 4.0,
        ];
        for k in 0..9 {
            for ch in 0..3 {
                sh[k][ch] *= band[k] / std::f32::consts::PI;
            }
        }
        let sun_direction = if sun_dir_acc.length_squared() > 0.0 {
            sun_dir_acc.normalize()
        } else {
            Vec3::new(0.3, 0.8, 0.4).normalize()
        };

        let to_f16 = |src: &[[f32; 3]]| -> Vec<f16> {
            let mut out = Vec::with_capacity(src.len() * 4);
            for c in src {
                out.push(f16::from_f32(c[0].min(65000.0)));
                out.push(f16::from_f32(c[1].min(65000.0)));
                out.push(f16::from_f32(c[2].min(65000.0)));
                out.push(f16::ONE);
            }
            out
        };

        // --- lighting env mip chain (box filter, f32 then f16) ---------------------------
        let mut env_mips = vec![to_f16(&clamped)];
        let (mut cw, mut chh) = (wu, hu);
        let mut cur = clamped;
        while cw > 1 || chh > 1 {
            let nw = (cw / 2).max(1);
            let nh = (chh / 2).max(1);
            let mut next = vec![[0.0f32; 3]; nw * nh];
            for y in 0..nh {
                for x in 0..nw {
                    let mut s = [0.0f32; 3];
                    for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                        let sx = (x * 2 + dx).min(cw - 1);
                        let sy = (y * 2 + dy).min(chh - 1);
                        let c = cur[sy * cw + sx];
                        for k in 0..3 {
                            s[k] += c[k] * 0.25;
                        }
                    }
                    next[y * nw + x] = s;
                }
            }
            env_mips.push(to_f16(&next));
            cur = next;
            cw = nw;
            chh = nh;
        }

        Self {
            name: name.into(),
            sky_width: w,
            sky_height: h,
            sky: to_f16(px),
            env_width: w,
            env_height: h,
            env_mips,
            sh,
            sun_direction,
            sun_irradiance: sun_e,
            average_luminance: (lum_acc / w_acc.max(1e-9)) as f32,
        }
    }

    /// Replace the background with a higher resolution image (lighting stays from the base one).
    pub fn with_sky_from(mut self, path: impl AsRef<Path>) -> Result<Self> {
        let img = image::open(path.as_ref()).with_context(|| format!("opening HDR {}", path.as_ref().display()))?;
        let rgb = img.to_rgb32f();
        let (w, h) = rgb.dimensions();
        let mut out = Vec::with_capacity((w * h * 4) as usize);
        for p in rgb.pixels() {
            out.extend_from_slice(&[
                f16::from_f32(p.0[0].min(65000.0)),
                f16::from_f32(p.0[1].min(65000.0)),
                f16::from_f32(p.0[2].min(65000.0)),
                f16::ONE,
            ]);
        }
        self.sky = out;
        self.sky_width = w;
        self.sky_height = h;
        Ok(self)
    }

    /// Replace the background with in-memory linear RGB (e.g. a procedurally generated sky at a
    /// higher resolution than the lighting map). Values are clamped to the f16 range.
    pub fn with_sky_rgb(mut self, w: u32, h: u32, px: &[[f32; 3]]) -> Self {
        assert_eq!(px.len(), (w * h) as usize, "sky size mismatch");
        let mut out = Vec::with_capacity(px.len() * 4);
        for p in px {
            out.extend_from_slice(&[f16::from_f32(p[0].min(65000.0)), f16::from_f32(p[1].min(65000.0)), f16::from_f32(p[2].min(65000.0)), f16::ONE]);
        }
        self.sky = out;
        self.sky_width = w;
        self.sky_height = h;
        self
    }

    /// A procedural fallback (gradient sky + sun) when no HDR file is present.
    pub fn procedural() -> Self {
        let (w, h) = (256u32, 128u32);
        let sun = Vec3::new(0.4, 0.6, 0.5).normalize();
        let mut px = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            for x in 0..w {
                let d = equirect_dir((x as f32 + 0.5) / w as f32, (y as f32 + 0.5) / h as f32);
                let t = d.y.max(0.0);
                let sky = Vec3::new(0.35, 0.55, 1.0).lerp(Vec3::new(0.08, 0.2, 0.6), t.sqrt()) * 2.0;
                let ground = Vec3::splat(0.25);
                let mut c = if d.y > 0.0 { sky } else { ground };
                if d.dot(sun) > 0.999 {
                    c = Vec3::splat(40000.0);
                }
                px.push(c.to_array());
            }
        }
        Self::from_rgb("procedural", w, h, &px)
    }
}
