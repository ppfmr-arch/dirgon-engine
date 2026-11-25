// ---- Particles: glows, smoke, streaks (tracers/sparks) and decals --------------------------
// common.wgsl is prepended.
struct PIn {
    @location(0) pos: vec3<f32>,
    @location(1) size: f32,
    @location(2) color: vec4<f32>,
    @location(3) dir: vec3<f32>,
    @location(4) kind: f32,
    @location(5) params: vec4<f32>, // x: stretch (streak length), y: rotation, z: seed
};
struct POut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) kind: f32,
    @location(3) seed: f32,
    @location(4) world: vec3<f32>,
};

@vertex
fn vs_particle(@builtin(vertex_index) vi: u32, p: PIn) -> POut {
    var corners = array<vec2<f32>, 6>(vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0));
    let c = corners[vi];
    let kind = u32(p.kind + 0.5);
    let cam_right = vec3<f32>(frame.view[0][0], frame.view[1][0], frame.view[2][0]);
    let cam_up = vec3<f32>(frame.view[0][1], frame.view[1][1], frame.view[2][1]);
    var world: vec3<f32>;
    if (kind == 2u) {
        // Streak along `dir`, facing the camera.
        let axis = normalize(p.dir);
        let to_cam = normalize(frame.camera_pos.xyz - p.pos);
        let side = normalize(cross(axis, to_cam));
        world = p.pos + axis * c.x * p.params.x * 0.5 + side * c.y * p.size;
    } else if (kind == 3u) {
        // Decal lying on the surface with normal `dir`.
        let n = normalize(p.dir);
        let t = normalize(select(cross(n, vec3<f32>(0.0, 1.0, 0.0)), cross(n, vec3<f32>(1.0, 0.0, 0.0)), abs(n.y) > 0.9));
        let b = cross(n, t);
        world = p.pos + n * 0.01 + (t * c.x + b * c.y) * p.size;
    } else {
        let r = p.params.y;
        let rc = vec2<f32>(c.x * cos(r) - c.y * sin(r), c.x * sin(r) + c.y * cos(r));
        world = p.pos + (cam_right * rc.x + cam_up * rc.y) * p.size;
    }
    var o: POut;
    o.clip = frame.view_proj * vec4<f32>(world, 1.0);
    o.uv = c;
    o.color = p.color;
    o.kind = p.kind;
    o.seed = p.params.z;
    o.world = world;
    return o;
}

fn hash2(p: vec2<f32>) -> f32 {
    return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453);
}
fn vnoise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash2(i), hash2(i + vec2<f32>(1.0, 0.0)), u.x), mix(hash2(i + vec2<f32>(0.0, 1.0)), hash2(i + vec2<f32>(1.0, 1.0)), u.x), u.y);
}

@fragment
fn fs_particle(in: POut) -> @location(0) vec4<f32> {
    let kind = u32(in.kind + 0.5);
    let r = length(in.uv);
    if (kind == 0u) {
        // Hot glow with a star-shaped core (muzzle flash, explosion core).
        let a = atan2(in.uv.y, in.uv.x);
        let rays = pow(abs(cos(a * 3.0 + in.seed * 6.0)), 18.0) * (1.0 - r);
        let g = exp(-r * r * 5.0) + rays * 0.8;
        let fade = clamp(1.0 - r, 0.0, 1.0);
        return vec4<f32>(in.color.rgb * g * fade * in.color.a, 1.0);
    } else if (kind == 2u) {
        let across = exp(-in.uv.y * in.uv.y * 6.0);
        let along = smoothstep(1.0, 0.6, abs(in.uv.x)) * (0.5 + 0.5 * (in.uv.x * 0.5 + 0.5));
        return vec4<f32>(in.color.rgb * across * along * in.color.a, 1.0);
    } else if (kind == 3u) {
        let d = smoothstep(1.0, 0.35, r);
        let ring = smoothstep(0.55, 0.4, r) * 0.6 + 0.4;
        return vec4<f32>(in.color.rgb * ring, in.color.a * d);
    }
    // Smoke: soft noisy puff, lit by sky + sun.
    let n = vnoise(in.uv * 2.5 + vec2<f32>(in.seed * 13.0, in.seed * 7.0)) * 0.6 + vnoise(in.uv * 6.0 + in.seed * 3.0) * 0.4;
    let a = smoothstep(1.0, 0.2, r + (n - 0.5) * 0.6) * in.color.a;
    var light = sh_irradiance(vec3<f32>(0.0, 1.0, 0.0)) * frame.sun_color.w + frame.sun_color.rgb * 0.25 / PI;
    let n_lights = u32(frame.light_info.x);
    for (var li = 0u; li < n_lights; li++) {
        let lp = frame.lights[li * 2u];
        let d = lp.xyz - in.world;
        let d2 = dot(d, d);
        if (d2 < lp.w * lp.w) {
            light += frame.lights[li * 2u + 1u].rgb * point_light_falloff(d2, lp.w) * (0.5 / PI);
        }
    }
    var col = in.color.rgb * light;
    col = apply_fog(col, in.world, 0.0);
    return vec4<f32>(col, a);
}
