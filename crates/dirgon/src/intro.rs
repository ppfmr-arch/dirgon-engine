//! Engine intro played by [`crate::run`] before the game starts. The "DIRGON ENGINE" wordmark is
//! built on screen in black and white: construction lines and circles, a hairline pen tracing the
//! letters, a snap to full weight with a shock ring and debris, the spaced-out subtitle — then the
//! logo collapses into a line and a dot like a switched-off CRT. The game is initialised while the
//! finished logo is on screen; any key or click skips the intro.

use std::f32::consts::{FRAC_PI_2, FRAC_PI_4, PI, TAU};

use dirgon_render::{UiBlend, UiFrame};
use glam::Vec2;

// ---- timeline (seconds) ----
const GUIDES: f32 = 0.05;
const TRACE: f32 = 0.55;
const TRACE_STAGGER: f32 = 0.1;
const TRACE_LEN: f32 = 0.85;
const BOLD: f32 = 1.95;
const SUBTITLE: f32 = 2.2;
const OUT: f32 = 4.0;
const OUT_LEN: f32 = 0.7;
/// Fade from black into the game's first frames.
pub(crate) const GAME_FADE: f32 = 0.45;

// ---- wordmark: cap height 1, y down; strokes are lines and circle arcs ----

#[derive(Clone, Copy)]
enum Seg {
    Line(Vec2, Vec2),
    /// Centre, radius, start and end angle (0 = up, clockwise; end < start runs counter-clockwise).
    Arc(Vec2, f32, f32, f32),
}

const fn line(x0: f32, y0: f32, x1: f32, y1: f32) -> Seg {
    Seg::Line(Vec2::new(x0, y0), Vec2::new(x1, y1))
}

const fn arc(cx: f32, cy: f32, r: f32, a0: f32, a1: f32) -> Seg {
    Seg::Arc(Vec2::new(cx, cy), r, a0, a1)
}

/// (advance width, strokes in drawing order) for D I R G O N E.
const GLYPHS: [(f32, &[&[Seg]]); 7] = [
    (0.8, &[&[line(0.0, 1.0, 0.0, 0.0), line(0.0, 0.0, 0.3, 0.0), arc(0.3, 0.5, 0.5, 0.0, PI), line(0.3, 1.0, 0.0, 1.0)]]),
    (0.0, &[&[line(0.0, 0.0, 0.0, 1.0)]]),
    (
        0.62,
        &[
            &[line(0.0, 1.0, 0.0, 0.0), line(0.0, 0.0, 0.3, 0.0), arc(0.3, 0.26, 0.26, 0.0, PI), line(0.3, 0.52, 0.0, 0.52)],
            &[line(0.3, 0.52, 0.62, 1.0)],
        ],
    ),
    (1.0, &[&[arc(0.5, 0.5, 0.5, TAU + FRAC_PI_4, FRAC_PI_2), line(1.0, 0.5, 0.58, 0.5)]]),
    (1.0, &[&[arc(0.5, 0.5, 0.5, 0.0, TAU)]]),
    (0.72, &[&[line(0.0, 1.0, 0.0, 0.0), line(0.0, 0.0, 0.72, 1.0), line(0.72, 1.0, 0.72, 0.0)]]),
    (0.6, &[&[line(0.6, 0.0, 0.0, 0.0), line(0.0, 0.0, 0.0, 1.0), line(0.0, 1.0, 0.6, 1.0)], &[line(0.0, 0.5, 0.48, 0.5)]]),
];
const WORD: [usize; 6] = [0, 1, 2, 3, 4, 5]; // DIRGON
const SUBWORD: [usize; 6] = [6, 5, 3, 1, 5, 6]; // ENGINE
const WORD_GAP: f32 = 0.36;

fn on_circle(c: Vec2, r: f32, a: f32) -> Vec2 {
    c + r * Vec2::new(a.sin(), -a.cos())
}

/// A glyph flattened to polylines.
struct Glyph {
    width: f32,
    strokes: Vec<Vec<Vec2>>,
    length: f32,
    /// Construction circles (centre, radius) of its arcs.
    circles: Vec<(Vec2, f32)>,
}

impl Glyph {
    fn new(width: f32, segs: &[&[Seg]]) -> Self {
        let mut circles = Vec::new();
        let strokes: Vec<Vec<Vec2>> = segs
            .iter()
            .map(|stroke| {
                let mut pts: Vec<Vec2> = Vec::new();
                let mut push = |p: Vec2| {
                    if pts.last().is_none_or(|q| q.distance(p) > 1e-4) {
                        pts.push(p);
                    }
                };
                for seg in *stroke {
                    match *seg {
                        Seg::Line(a, b) => {
                            push(a);
                            push(b);
                        }
                        Seg::Arc(c, r, a0, a1) => {
                            circles.push((c, r));
                            let n = ((a1 - a0).abs() / (PI / 40.0)).ceil().max(2.0) as usize;
                            for i in 0..=n {
                                push(on_circle(c, r, a0 + (a1 - a0) * i as f32 / n as f32));
                            }
                        }
                    }
                }
                pts
            })
            .collect();
        let length = strokes.iter().flat_map(|s| s.windows(2)).map(|w| w[0].distance(w[1])).sum();
        Self { width, strokes, length, circles }
    }

    /// Calls `seg` for the part of the outline within distance `s` of its start (strokes in
    /// order) and returns where the pen is, or `None` once the outline is complete.
    fn trace(&self, mut s: f32, mut seg: impl FnMut(Vec2, Vec2)) -> Option<Vec2> {
        for stroke in &self.strokes {
            for w in stroke.windows(2) {
                let len = w[0].distance(w[1]);
                if s >= len {
                    seg(w[0], w[1]);
                    s -= len;
                } else {
                    let tip = w[0].lerp(w[1], (s / len).max(0.0));
                    if s > 0.0 {
                        seg(w[0], tip);
                    }
                    return Some(tip);
                }
            }
        }
        None
    }

    fn point_at(&self, s: f32) -> Vec2 {
        self.trace(s, |_, _| {}).unwrap_or_else(|| self.strokes.last().and_then(|s| s.last()).copied().unwrap_or_default())
    }
}

/// Screen placement for the current window size.
struct Layout {
    /// Pixel scale (1 at 1080p).
    k: f32,
    size: Vec2,
    /// Zoom / collapse pivot: middle of the whole logo.
    center: Vec2,
    /// "DIRGON": cap height (px), top-left of every letter, horizontal extent.
    cap: f32,
    word: [Vec2; 6],
    word_left: f32,
    word_right: f32,
    word_top: f32,
    /// "ENGINE": cap height, top, final letter gap (in its cap heights) and summed glyph widths.
    sub_cap: f32,
    sub_top: f32,
    sub_gap: f32,
    sub_units: f32,
}

impl Layout {
    fn new(glyphs: &[Glyph], w: f32, h: f32) -> Self {
        let units = WORD.iter().map(|&g| glyphs[g].width).sum::<f32>() + WORD_GAP * (WORD.len() - 1) as f32;
        let cap = (0.15 * h).min(0.62 * w / units);
        let sub_cap = 0.28 * cap;
        let center = Vec2::new(w * 0.5, h * 0.5);
        let word_top = center.y - cap * (1.5 + 0.28) * 0.5;
        let word_w = units * cap;
        let word_left = center.x - word_w * 0.5;
        let mut x = word_left;
        let word = std::array::from_fn(|i| {
            let p = Vec2::new(x, word_top);
            x += (glyphs[WORD[i]].width + WORD_GAP) * cap;
            p
        });
        let sub_units: f32 = SUBWORD.iter().map(|&g| glyphs[g].width).sum();
        let sub_gap = ((0.6 * word_w / sub_cap - sub_units) / (SUBWORD.len() - 1) as f32).clamp(0.5, 2.2);
        Self {
            k: h / 1080.0,
            size: Vec2::new(w, h),
            center,
            cap,
            word,
            word_left,
            word_right: word_left + word_w,
            word_top,
            sub_cap,
            sub_top: word_top + 1.5 * cap,
            sub_gap,
            sub_units,
        }
    }
}

struct Shard {
    pos: Vec2,
    vel: Vec2,
    angle: f32,
    spin: f32,
    len: f32,
    age: f32,
    life: f32,
}

/// What the runner does after presenting an intro frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Step {
    Play,
    /// The finished logo is on screen: initialise the game now.
    Load,
    /// The intro is over (screen is black): start the game.
    Done,
}

pub(crate) struct Intro {
    t: f32,
    out_start: f32,
    loaded: bool,
    glyphs: Vec<Glyph>,
    shards: Vec<Shard>,
    burst: bool,
    seed: u32,
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn ease_out_cubic(x: f32) -> f32 {
    1.0 - (1.0 - x.clamp(0.0, 1.0)).powi(3)
}

fn ease_in_cubic(x: f32) -> f32 {
    x.clamp(0.0, 1.0).powi(3)
}

fn ease_in_out(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    if x < 0.5 { 4.0 * x * x * x } else { 1.0 - (2.0 - 2.0 * x).powi(3) * 0.5 }
}

/// Overshoots by ~10 % before settling.
fn ease_out_back(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0) - 1.0;
    let c = 1.70158;
    1.0 + (c + 1.0) * x * x * x + c * x * x
}

fn white(a: f32) -> [f32; 4] {
    [1.0, 1.0, 1.0, a.clamp(0.0, 1.0)]
}

impl Intro {
    pub(crate) fn new() -> Self {
        Self {
            t: 0.0,
            out_start: OUT,
            loaded: false,
            glyphs: GLYPHS.iter().map(|(w, s)| Glyph::new(*w, s)).collect(),
            shards: Vec::new(),
            burst: false,
            seed: 0x9E37_79B9,
        }
    }

    /// Jump to the outro (the game loads first if it has not yet).
    pub(crate) fn skip(&mut self) {
        self.out_start = self.out_start.min(self.t);
    }

    fn rand(&mut self) -> f32 {
        self.seed ^= self.seed << 13;
        self.seed ^= self.seed >> 17;
        self.seed ^= self.seed << 5;
        (self.seed >> 8) as f32 / (1u32 << 24) as f32
    }

    /// Advance by `dt` and record this frame into `ui` (which the intro owns completely).
    pub(crate) fn frame(&mut self, dt: f32, size: (u32, u32), ui: &mut UiFrame) -> Step {
        self.t += dt;
        let lay = Layout::new(&self.glyphs, size.0.max(1) as f32, size.1.max(1) as f32);
        self.draw(&lay, dt, ui);
        if !self.loaded && self.t >= self.out_start {
            self.loaded = true;
            return Step::Load;
        }
        if self.t >= self.out_start + OUT_LEN { Step::Done } else { Step::Play }
    }

    fn draw(&mut self, lay: &Layout, dt: f32, ui: &mut UiFrame) {
        let t = self.t;
        let (k, cap) = (lay.k, lay.cap);
        let hair = (1.6 * k).max(1.2);
        let fine = k.max(1.0);

        // Outro: squash into a horizontal line, then shrink the line into a dot.
        let u = ((t - self.out_start) / OUT_LEN).clamp(0.0, 1.0);
        let squash = ease_in_cubic(u / 0.45);
        let shrink = ease_in_cubic((u - 0.45) / 0.35);
        let zoom = 1.0 + 0.03 * smoothstep(0.0, OUT, t);
        let scale = Vec2::new(zoom * (1.0 + 0.1 * squash) * (1.0 - shrink), zoom * (1.0 - 0.985 * squash));
        let thin = (1.0 - 0.985 * squash).max(0.12);
        let since_bold = t - BOLD;
        let shake = if since_bold > 0.0 { Vec2::new((t * 97.0).sin(), (t * 71.0).cos()) * 7.0 * k * (-since_bold * 11.0).exp() } else { Vec2::ZERO };
        let center = lay.center;
        let view = |p: Vec2| center + (p - center) * scale + shake;

        ui.set_blend(UiBlend::Alpha);
        ui.rect(Vec2::ZERO, lay.size, 0.0, [0.0, 0.0, 0.0, 1.0]);
        // Faint light behind the logo: a dark grey at full alpha, so the falloff reaches zero
        // smoothly instead of being cut where a nearly transparent white would be discarded.
        let haze = smoothstep(0.0, 0.8, t) * (1.0 - u);
        let half = Vec2::new(lay.size.x * 0.18, lay.size.y * 0.03);
        ui.soft_rect(center - half, half * 2.0, half.y, [0.1, 0.1, 0.1, haze], lay.size.y * 0.6);
        // Everything is white on black: "lighten" keeps overlapping strokes seamless.
        ui.set_blend(UiBlend::Lighten);

        // ---- construction lines ----
        let guide = smoothstep(GUIDES, GUIDES + 0.3, t) * (1.0 - smoothstep(BOLD, BOLD + 0.55, t));
        if guide > 0.0 {
            let col = white(0.32 * guide);
            let reach = (lay.word_right - lay.word_left) * 0.5 + 0.7 * cap;
            let spread = smoothstep(BOLD, BOLD + 0.55, t) * lay.size.x * 0.5;
            for (j, y) in [0.0, 0.5, 1.0].map(|f| lay.word_top + f * cap).into_iter().enumerate() {
                let g = ease_out_cubic((t - GUIDES - j as f32 * 0.07) / 0.6);
                if g <= 0.0 {
                    continue;
                }
                let half = g * reach + spread;
                ui.line(view(Vec2::new(center.x - half, y)), view(Vec2::new(center.x + half, y)), fine, col);
                for x in [center.x - half, center.x + half] {
                    ui.line(view(Vec2::new(x, y - 0.05 * cap)), view(Vec2::new(x, y + 0.05 * cap)), fine, col);
                }
            }
            for (i, &gi) in WORD.iter().enumerate() {
                let g = &self.glyphs[gi];
                let o = lay.word[i];
                let v = ease_out_cubic((t - GUIDES - 0.15 - i as f32 * 0.05) / 0.45);
                if v > 0.0 {
                    let mid = o.y + 0.5 * cap;
                    let half = v * 0.7 * cap;
                    let edges: &[f32] = if g.width > 0.0 { &[0.0, g.width] } else { &[0.0] };
                    for &x in edges {
                        let x = o.x + x * cap;
                        ui.line(view(Vec2::new(x, mid - half)), view(Vec2::new(x, mid + half)), fine, col);
                    }
                }
                for (ci, &(c, r)) in g.circles.iter().enumerate() {
                    let sweep = ease_in_out((t - 0.3 - i as f32 * 0.08 - ci as f32 * 0.1) / 0.6);
                    if sweep <= 0.0 {
                        continue;
                    }
                    let (c, r) = (o + c * cap, r * cap);
                    let n = (72.0 * sweep).ceil().max(1.0) as usize;
                    let mut prev = view(on_circle(c, r, 0.0));
                    for s in 1..=n {
                        let p = view(on_circle(c, r, TAU * sweep * s as f32 / n as f32));
                        ui.line(prev, p, fine, col);
                        prev = p;
                    }
                    let m = 0.05 * cap;
                    ui.line(view(c - Vec2::X * m), view(c + Vec2::X * m), fine, col);
                    ui.line(view(c - Vec2::Y * m), view(c + Vec2::Y * m), fine, col);
                }
            }
        }

        // ---- DIRGON: hairline tracing, then a snap to full weight ----
        let weight = ease_out_back((t - BOLD) / 0.32);
        let th = (hair + (0.1 * cap - hair) * weight) * thin;
        let mut pens = Vec::new();
        for (i, &gi) in WORD.iter().enumerate() {
            let p = ease_in_out((t - TRACE - i as f32 * TRACE_STAGGER) / TRACE_LEN);
            if p <= 0.0 {
                continue;
            }
            let g = &self.glyphs[gi];
            let o = lay.word[i];
            let tip = g.trace(p * g.length, |a, b| ui.line(view(o + a * cap), view(o + b * cap), th, white(1.0)));
            if let (true, Some(tip)) = (p < 1.0, tip) {
                pens.push(o + tip * cap);
            }
        }
        // Pen: a dot with a faint crosshair across the construction area.
        for pen in pens {
            let col = white(0.22);
            ui.line(view(Vec2::new(lay.word_left - 0.7 * cap, pen.y)), view(Vec2::new(lay.word_right + 0.7 * cap, pen.y)), fine, col);
            ui.line(view(Vec2::new(pen.x, lay.word_top - 0.2 * cap)), view(Vec2::new(pen.x, lay.word_top + 1.2 * cap)), fine, col);
            ui.circle(view(pen), 3.2 * k, white(1.0));
        }

        // ---- the snap: flash, shock rings, debris ----
        if since_bold >= 0.0 && !self.burst {
            self.burst = true;
            for _ in 0..120 {
                let (ri, rs, rj, rv, ra, rspin, rlen, rlife) =
                    (self.rand(), self.rand(), self.rand(), self.rand(), self.rand(), self.rand(), self.rand(), self.rand());
                let i = ((ri * WORD.len() as f32) as usize).min(WORD.len() - 1);
                let g = &self.glyphs[WORD[i]];
                let pos = lay.word[i] + g.point_at(rs * g.length) * cap;
                let word_mid = Vec2::new(center.x, lay.word_top + 0.5 * cap);
                let dir = ((pos - word_mid) / cap + Vec2::from_angle(rj * TAU) * 0.6).normalize_or(Vec2::Y);
                self.shards.push(Shard {
                    pos,
                    vel: dir * (140.0 + 560.0 * rv * rv) * k,
                    angle: ra * TAU,
                    spin: (rspin - 0.5) * 24.0,
                    len: (3.0 + 10.0 * rlen) * k,
                    age: 0.0,
                    life: 0.5 + 0.7 * rlife,
                });
            }
        }
        if since_bold >= 0.0 {
            let ring_c = Vec2::new(center.x, lay.word_top + 0.5 * cap) + shake;
            for (delay, w) in [(0.0, 1.0), (0.09, 0.55)] {
                let v = (since_bold - delay) / 0.9;
                if (0.0..1.0).contains(&v) {
                    let r = 0.5 * cap + ease_out_cubic(v) * lay.size.x * 0.6;
                    ui.arc(ring_c, r, (3.0 * (1.0 - v) + 0.6) * k * w, 0.0, TAU, white(0.6 * w * (1.0 - v).powi(2)));
                }
            }
            ui.rect(Vec2::ZERO, lay.size, 0.0, white(0.1 * (-since_bold * 18.0).exp()));
        }
        let drag = (-2.2 * dt).exp();
        self.shards.retain_mut(|s| {
            s.vel = s.vel * drag + Vec2::Y * 160.0 * k * dt;
            s.pos += s.vel * dt;
            s.angle += s.spin * dt;
            s.age += dt;
            s.age < s.life
        });
        for s in &self.shards {
            let d = Vec2::from_angle(s.angle) * s.len * 0.5;
            ui.line(s.pos - d, s.pos + d, (1.6 * k).max(1.0), white((1.0 - s.age / s.life).powf(1.5)));
        }

        // ---- ENGINE: letters rise in while the tracking closes ----
        let sub_t = t - SUBTITLE;
        if sub_t > 0.0 {
            let sc = lay.sub_cap;
            let gap = lay.sub_gap * (1.0 + 1.3 * (1.0 - ease_out_cubic(sub_t / 1.1)));
            let width = (lay.sub_units + gap * (SUBWORD.len() - 1) as f32) * sc;
            let sub_th = (0.12 * sc).max(1.5) * thin;
            let mut x = center.x - width * 0.5;
            for (i, &gi) in SUBWORD.iter().enumerate() {
                let g = &self.glyphs[gi];
                let local = sub_t - i as f32 * 0.06;
                let a = smoothstep(0.0, 0.5, local);
                if a > 0.0 {
                    let o = Vec2::new(x, lay.sub_top + (1.0 - ease_out_cubic(local / 0.6)) * 0.5 * sc);
                    g.trace(g.length, |p, q| ui.line(view(o + p * sc), view(o + q * sc), sub_th, white(a)));
                }
                x += (g.width + gap) * sc;
            }
            // Rules on both sides, growing outwards to the width of the word above.
            let grow = ease_out_cubic((sub_t - 0.35) / 0.7);
            let inner = (lay.sub_units + lay.sub_gap * (SUBWORD.len() - 1) as f32) * sc * 0.5 + 0.9 * sc;
            let outer = (lay.word_right - lay.word_left) * 0.5;
            if grow > 0.0 && outer > inner {
                let y = lay.sub_top + 0.5 * sc;
                let len = (outer - inner) * grow;
                for side in [-1.0, 1.0] {
                    let a = Vec2::new(center.x + side * inner, y);
                    ui.line(view(a), view(a + Vec2::X * side * len), (1.3 * k).max(1.0) * thin, white(0.75));
                }
            }
        }

        // ---- outro: the collapsed logo becomes one line, then a dot ----
        if u > 0.0 {
            let line_a = smoothstep(0.32, 0.45, u) * (1.0 - smoothstep(0.8, 0.9, u));
            let half = ((lay.word_right - lay.word_left) * 0.5 + 0.3 * cap) * scale.x;
            if line_a > 0.0 {
                ui.line(center - Vec2::X * half, center + Vec2::X * half, 2.0 * fine, white(line_a));
            }
            let dot = smoothstep(0.72, 0.8, u) * (1.0 - smoothstep(0.85, 1.0, u));
            if dot > 0.0 {
                ui.circle(center, 3.5 * k, white(dot));
            }
        }
        ui.set_blend(UiBlend::Alpha);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glyphs_trace_to_completion() {
        let intro = Intro::new();
        for g in &intro.glyphs {
            assert!(g.length > 0.9, "every glyph has an outline");
            let mut drawn = 0.0;
            assert!(g.trace(g.length + 1e-3, |a, b| drawn += a.distance(b)).is_none());
            assert!((drawn - g.length).abs() < 1e-3);
            let tip = g.trace(g.length * 0.5, |_, _| {}).expect("half-way the pen is still down");
            assert!(tip.x >= -1e-3 && tip.x <= g.width + 1e-3 && (-1e-3..=1.0 + 1e-3).contains(&tip.y), "pen stays inside the glyph box");
        }
    }

    #[test]
    fn timeline_loads_once_then_finishes() {
        let mut intro = Intro::new();
        let mut ui = UiFrame::default();
        let mut steps = Vec::new();
        for _ in 0..400 {
            ui.clear();
            let s = intro.frame(1.0 / 60.0, (1600, 900), &mut ui);
            assert!(!ui.cmds.is_empty());
            if s != Step::Play {
                steps.push((s, intro.t));
            }
            if s == Step::Done {
                break;
            }
        }
        assert_eq!(steps.len(), 2);
        assert_eq!(steps[0].0, Step::Load);
        assert!((steps[0].1 - OUT).abs() < 0.02);
        assert_eq!(steps[1].0, Step::Done);
    }

    #[test]
    fn skip_goes_straight_to_the_outro() {
        let mut intro = Intro::new();
        let mut ui = UiFrame::default();
        intro.frame(0.5, (1280, 720), &mut ui);
        intro.skip();
        assert_eq!(intro.frame(1.0 / 60.0, (1280, 720), &mut ui), Step::Load);
        let mut t = 0.0;
        while intro.frame(1.0 / 60.0, (1280, 720), &mut ui) != Step::Done {
            t += 1.0 / 60.0;
            assert!(t < 1.0);
        }
    }
}
