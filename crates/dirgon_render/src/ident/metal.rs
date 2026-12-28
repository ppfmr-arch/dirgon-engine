//! Outline extrusions for the opening title. XY is in cap heights, +Z faces the camera.
use glam::{Vec2, Vec3, vec2, vec3};

#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub(super) struct Vertex {
    p: Vec3,
    n: Vec3,
    tag: [u32; 2],
}

type Path = &'static [(i16, i16)];

// Faces in a set of nested outlines. In each vertical strip, sorted edge
// crossings give disjoint trapezoids. This also cuts the counters of D, R, O.
fn cap(loops: &[Vec<Vec2>], mut tri: impl FnMut(Vec2, Vec2, Vec2)) {
    let mut xs: Vec<_> = loops.iter().flatten().map(|p| p.x).collect();
    xs.sort_by(f32::total_cmp);
    xs.dedup_by(|a, b| (*a - *b).abs() < 1e-6);
    let mut ys = Vec::new();
    for pair in xs.windows(2) {
        let (l, r) = (pair[0], pair[1]);
        let mid = (l + r) * 0.5;
        ys.clear();
        for path in loops {
            for (&a, &b) in path.iter().zip(path.iter().cycle().skip(1)) {
                if (a.x > mid) == (b.x > mid) {
                    continue;
                }
                let y = |x| a.y + (x - a.x) / (b.x - a.x) * (b.y - a.y);
                ys.push((y(l), y(r)));
            }
        }
        ys.sort_by(|a, b| (a.0 + a.1).total_cmp(&(b.0 + b.1)));
        debug_assert_eq!(ys.len() % 2, 0);
        for band in ys.chunks_exact(2) {
            let a = vec2(l, band[0].0);
            let b = vec2(r, band[0].1);
            let c = vec2(r, band[1].1);
            let d = vec2(l, band[1].0);
            if c.y > b.y + 1e-6 {
                tri(a, b, c);
            }
            if d.y > a.y + 1e-6 {
                tri(a, c, d);
            }
        }
    }
}

#[derive(Default)]
struct Foundry(Vec<Vertex>);

impl Foundry {
    // Outlines run in screen coordinates, Y down. Normalize orientation so
    // the outside and inside edges have the same machining profile.
    fn plate(
        &mut self,
        paths: &[&[(i16, i16)]],
        origin: Vec3,
        scale: f32,
        depth: f32,
        bevel: f32,
        tag: [u32; 2],
    ) {
        let mut rims = Vec::new();
        for (idx, points) in paths.iter().enumerate() {
            let mut pts: Vec<_> = points
                .iter()
                .map(|&(x, y)| origin.truncate() + vec2(x as f32, -(y as f32)) * scale)
                .collect();
            let area: f32 = pts
                .iter()
                .zip(pts.iter().cycle().skip(1))
                .map(|(a, b)| a.perp_dot(*b))
                .sum();
            if (area < 0.) == (idx == 0) {
                pts.reverse();
            }
            let n = pts.len();
            let normals: Vec<Vec2> = (0..n)
                .map(|i| (pts[i] - pts[(i + 1) % n]).normalize().perp())
                .collect();
            let inset: Vec<_> = (0..n)
                .map(|i| {
                    let a = normals[(i + n - 1) % n];
                    let b = normals[i];
                    (a + b) / (1. + a.dot(b)).max(0.001)
                })
                .collect();
            let at =
                |i: usize, k: f32, z: f32| (pts[i] - inset[i] * k * bevel).extend(origin.z - z);
            for i in 0..n {
                let j = (i + 1) % n;
                let side = normals[i].extend(0.);
                // Wide polished bevel, dark waist, narrow hot inlay, back rim.
                let b = bevel;
                let profile = [
                    (1., 0.),
                    (0.24, b * 0.54),
                    (0., b),
                    (0., depth * 0.52),
                    (0.35, depth * 0.57),
                    (0.35, depth * 0.66),
                    (0., depth * 0.7),
                    (0., depth - b),
                    (1., depth),
                ];
                for (k, seg) in profile.windows(2).enumerate() {
                    let ((x0, z0), (x1, z1)) = (seg[0], seg[1]);
                    let a = at(i, x0, z0);
                    let c = at(j, x1, z1);
                    let normal = (side * (z1 - z0) + Vec3::Z * (x0 - x1) * b).normalize();
                    let material = match k {
                        0 | 1 | 7 => 1,
                        4 => 2,
                        _ => 3,
                    };
                    for p in [a, at(i, x1, z1), c, c, at(j, x0, z0), a] {
                        self.0.push(Vertex {
                            p,
                            n: normal,
                            tag: [tag[0], material],
                        });
                    }
                }
            }
            rims.push((0..n).map(|i| at(i, 1., 0.).truncate()).collect());
        }
        cap(&rims, |a, b, c| {
            for v in [a, b, c] {
                self.0.push(Vertex {
                    p: v.extend(origin.z),
                    n: Vec3::Z,
                    tag,
                });
            }
            for v in [a, c, b] {
                self.0.push(Vertex {
                    p: v.extend(origin.z - depth),
                    n: Vec3::NEG_Z,
                    tag: [tag[0], 3],
                });
            }
        });
    }
}

// Custom type. All dimensions are in hundredths of a cap height.
fn glyph(c: u8) -> (i16, &'static [Path]) {
    match c {
        b'D' => (
            94,
            &[
                &[(0, 0), (69, 0), (94, 24), (94, 76), (69, 100), (0, 100)],
                &[(22, 20), (59, 20), (72, 33), (72, 67), (59, 80), (22, 80)],
            ],
        ),
        b'I' => (22, &[&[(0, 0), (22, 0), (22, 100), (0, 100)]]),
        b'R' => (
            95,
            &[
                &[
                    (0, 0),
                    (73, 0),
                    (91, 18),
                    (91, 49),
                    (73, 66),
                    (68, 66),
                    (95, 100),
                    (67, 100),
                    (41, 67),
                    (22, 67),
                    (22, 100),
                    (0, 100),
                ],
                &[(22, 20), (63, 20), (69, 26), (69, 41), (63, 47), (22, 47)],
            ],
        ),
        b'G' => (
            96,
            &[&[
                (0, 20),
                (20, 0),
                (76, 0),
                (95, 19),
                (95, 30),
                (73, 30),
                (73, 27),
                (66, 20),
                (30, 20),
                (22, 28),
                (22, 72),
                (30, 80),
                (66, 80),
                (74, 72),
                (74, 61),
                (48, 61),
                (48, 43),
                (96, 43),
                (96, 80),
                (76, 100),
                (20, 100),
                (0, 80),
            ]],
        ),
        b'O' => (
            96,
            &[
                &[
                    (0, 21),
                    (21, 0),
                    (75, 0),
                    (96, 21),
                    (96, 79),
                    (75, 100),
                    (21, 100),
                    (0, 79),
                ],
                &[
                    (22, 29),
                    (31, 20),
                    (65, 20),
                    (74, 29),
                    (74, 71),
                    (65, 80),
                    (31, 80),
                    (22, 71),
                ],
            ],
        ),
        b'N' => (
            96,
            &[&[
                (0, 0),
                (21, 0),
                (75, 64),
                (75, 0),
                (96, 0),
                (96, 100),
                (75, 100),
                (21, 36),
                (21, 100),
                (0, 100),
            ]],
        ),
        b'E' => (
            81,
            &[&[
                (0, 0),
                (81, 0),
                (81, 19),
                (21, 19),
                (21, 40),
                (73, 40),
                (73, 59),
                (21, 59),
                (21, 81),
                (81, 81),
                (81, 100),
                (0, 100),
            ]],
        ),
        _ => unreachable!(),
    }
}

pub(super) fn build() -> Vec<Vertex> {
    let mut model = Foundry::default();
    for (word, top, scale, gap, first) in [
        (b"DIRGON", 0.87, 0.0106, 0.19, 0),
        (b"ENGINE", -0.60, 0.0027, 0.41, 6),
    ] {
        let subtitle = first == 6;
        let mut x =
            -(word.iter().map(|c| glyph(*c).0 as f32 * scale).sum::<f32>() + 5. * gap) * 0.5;
        for (i, &c) in word.iter().enumerate() {
            let (width, paths) = glyph(c);
            model.plate(
                paths,
                vec3(x, top, 0.),
                scale,
                if subtitle { 0.064 } else { 0.24 },
                scale * 1.55,
                [first + i as u32, if subtitle { 6 } else { 0 }],
            );
            x += width as f32 * scale + gap;
        }
    }
    model.0
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn counters_are_open_and_bevels_have_unit_normals() {
        let m = build();
        for v in &m {
            assert!(v.p.is_finite() && v.n.is_normalized() && v.tag[0] < 12);
        }
        assert!(m.len() < 32_000 && m.len() % 3 == 0);
        for g in 0..12 {
            assert!(m.iter().any(|v| v.tag[0] == g));
        }
        let rect = |s: f32| vec![vec2(-s, -s), vec2(s, -s), vec2(s, s), vec2(-s, s)];
        let mut area = 0.;
        cap(&[rect(3.), rect(2.)], |a, b, c| {
            area += (b - a).perp_dot(c - a) * 0.5
        });
        assert!((area - 20.).abs() < 0.001);
    }
}
