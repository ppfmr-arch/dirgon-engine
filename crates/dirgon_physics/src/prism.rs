//! Convex footprints in a yaw box's local XZ plane. Geometry stays local when
//! a streamed prop is moved. The grid still indexes its ordinary bounding box.
use glam::{Vec2, Vec3};

pub(super) struct Edge {
    pub start: Vec2,
    pub normal: Vec2,
    length: f32,
}

pub(super) struct Prism(pub Box<[Edge]>);

impl Prism {
    pub fn new(points: &[Vec2]) -> Option<Self> {
        // Monotone chain. Mesh triangles normally contribute many duplicate
        // vertices and points on the same straight edge.
        let mut points = points.to_vec();
        if points.iter().any(|p| !p.is_finite()) {
            return None;
        }
        points.sort_unstable_by(|a, b| {
            a.x.partial_cmp(&b.x)
                .unwrap()
                .then_with(|| a.y.partial_cmp(&b.y).unwrap())
        });
        points.dedup();
        let mut hull = Vec::<Vec2>::new();
        for _ in 0..2 {
            let base = hull.len();
            for &p in &points {
                while hull.len() >= base + 2 {
                    let a = hull[hull.len() - 2];
                    let b = hull[hull.len() - 1];
                    if (b - a).perp_dot(p - a) > 0.0 {
                        break;
                    }
                    hull.pop();
                }
                hull.push(p);
            }
            hull.pop(); // The next chain starts at this endpoint.
            points.reverse();
        }
        if hull.len() < 3 {
            return None;
        }
        hull.push(hull[0]);
        let mut edges = Vec::with_capacity(hull.len() - 1);
        for pair in hull.windows(2) {
            let side = pair[1] - pair[0];
            let length = side.length();
            if length == 0.0 {
                return None;
            }
            edges.push(Edge {
                start: pair[0],
                normal: -side.perp() / length,
                length,
            });
        }
        Some(Self(edges.into_boxed_slice()))
    }

    /// Minimum XZ displacement to separate a disk and the convex polygon.
    /// Inside, exit across the nearest side. Outside, test finite segments so
    /// a sharp vertex has a round contact, avoiding a snag on an invisible tip.
    pub fn push(&self, local: Vec3, radius: f32) -> Option<Vec3> {
        let p = Vec2::new(local.x, local.z);
        let mut furthest = f32::NEG_INFINITY;
        let mut normal = Vec2::ZERO;
        let mut nearest = Vec2::splat(f32::INFINITY);
        for edge in &self.0 {
            let delta = p - edge.start;
            let d = delta.dot(edge.normal);
            if d > radius {
                return None;
            }
            if d > furthest {
                furthest = d;
                normal = edge.normal;
            }
            if d > 0.0 {
                let tangent = edge.normal.perp();
                let to_point = delta - tangent * delta.dot(tangent).clamp(0.0, edge.length);
                if to_point.length_squared() < nearest.length_squared() {
                    nearest = to_point;
                }
            }
        }
        let offset = if furthest <= 0.0 {
            normal * (radius - furthest)
        } else {
            let distance = nearest.length();
            if distance >= radius {
                return None;
            }
            nearest.normalize_or(normal) * (radius - distance)
        };
        Some(Vec3::new(offset.x, 0.0, offset.y))
    }
}

#[cfg(test)]
mod tests {
    use crate::{BoxCollider, CharacterController, PhysicsWorld};
    use glam::{Vec2, Vec3};

    fn diamond(yaw: f32) -> (PhysicsWorld, u32) {
        let mut w = PhysicsWorld::new();
        let b = BoxCollider {
            center: Vec3::Y,
            half: Vec3::new(2., 1., 2.),
            yaw,
            tag: 4,
        };
        let x = Vec2::X * 2.;
        let z = Vec2::Y * 2.;
        let id = w.add_prism(b, &[x, -x, z, Vec2::ONE, -z, Vec2::ZERO, z]);
        (w, id)
    }

    #[test]
    fn corners_stay_open_and_the_visible_cap_supports_feet() {
        let (w, id) = diamond(0.71);
        let b = w.boxes[id as usize];
        let at = |x, z| b.center + b.rotation() * Vec3::new(x, 0., z);
        let mut corner = at(1.7, 1.7);
        assert!(!w.footprint_overlaps(id, corner, 0.32));
        assert!(!w.cylinder_blocked(corner, 0.32, 0.39, 1.93));
        assert_eq!(w.depenetrate_cylinder(&mut corner, 0.32, 0.39, 1.93), None);
        assert_eq!(w.ground_under(corner, 0.32, 3.), 0.);
        assert_eq!(w.ground_under(at(0.8, 0.8), 0.32, 3.), 2.);
        assert_eq!(w.ground_under(at(0., 0.), 0.32, 1.99), 0.);
        assert!(w.cylinder_blocked(at(0.9, 1.1), 0.32, 0.39, 1.93));
        // Equal offsets of the two infinite side planes would overextend this apex.
        assert!(!w.footprint_overlaps(id, at(2.35, 0.), 0.32));
        let mut tip = at(2.19, 0.);
        let normal = w.depenetrate_cylinder(&mut tip, 0.32, 0.39, 1.93).unwrap();
        assert!(normal.distance(b.rotation() * Vec3::X) < 0.001);
        assert!(tip.distance(at(2.32, 0.)) < 0.001);
    }

    #[test]
    fn controller_slides_along_diagonal_side_without_sinking() {
        let (w, _) = diamond(0.);
        let mut c = CharacterController::new(Vec3::new(1.96, 0., 1.));
        for _ in 0..30 {
            c.velocity = -2. * Vec3::X;
            c.step(&w, 1. / 60.);
            assert!(c.position.x + c.position.z >= 2. + c.radius * 2_f32.sqrt() - 0.001);
        }
        assert!(c.position.z > 1.22 && c.grounded);
        assert!(c.velocity.distance(Vec3::new(-1., 0., 1.)) < 0.001);
    }

    #[test]
    fn ray_from_inside_bounds_hits_the_rotated_side_and_top() {
        let (w, id) = diamond(0.68);
        let b = w.boxes[id as usize];
        let rot = b.rotation();
        let corner = b.center + rot * Vec3::new(1.6, 0., 1.6);
        let normal = rot * (Vec3::X + Vec3::Z).normalize();
        for r in [0., 0.1] {
            let ray = w.raycast_static(corner, rot * -Vec3::X, 5., r).unwrap();
            assert_eq!(ray.collider, Some(id));
            assert!((ray.distance - (1.2 - r * 2_f32.sqrt())).abs() < 0.001);
            assert!(ray.normal.distance(normal) < 0.001);
            assert!(w.raycast(corner + Vec3::Y * 2., -Vec3::Y, 2., r).is_none());
            let cap = w.raycast(Vec3::Y * 3., -Vec3::Y, 2., r).unwrap();
            assert!((cap.distance - (1. - r)).abs() < 0.001);
            assert_eq!(cap.normal, Vec3::Y);
        }
    }

    #[test]
    fn reindex_keeps_the_shape_until_the_slot_is_reused() {
        let (mut w, id) = diamond(0.);
        let dest = Vec3::new(-40., 1., 64.);
        w.move_box(id, dest);
        let corner = dest + Vec3::new(1.7, 0., 1.7);
        assert!(!w.cylinder_blocked(corner, 0.32, 0.39, 1.93));
        assert!(w.cylinder_blocked(dest, 0.32, 0.39, 1.93));
        assert!(!w.cylinder_blocked(Vec3::ZERO, 0.32, 0.39, 1.93));
        let b = w.boxes[id as usize];
        w.remove_box(id);
        assert!(!w.footprint_overlaps(id, dest, 0.32));
        assert_eq!(w.add_box(b), id);
        assert!(w.cylinder_blocked(corner, 0.32, 0.39, 1.93));
    }
}
