// ---- Dirgon shared frame data (group 0) --------------------------------------------------
const PI: f32 = 3.14159265359;

struct Frame {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    cascade_vp: array<mat4x4<f32>, 4>,
    camera_pos: vec4<f32>,      // w: time (s)
    sun_dir: vec4<f32>,         // towards the sun; w: shadow strength
    sun_color: vec4<f32>,       // irradiance rgb; w: IBL intensity
    cascade_splits: vec4<f32>,  // view-space far distance of each cascade
    cascade_texel: vec4<f32>,   // world-space size of one shadow texel per cascade
    fog_color: vec4<f32>,       // rgb; w: density
    fog_params: vec4<f32>,      // x: height falloff, y: base height, z: max opacity, w: sun scatter
    env_params: vec4<f32>,      // x: env mip count, y: env texel angle, z: sky intensity, w: exposure
    screen: vec4<f32>,          // w, h, 1/w, 1/h
    sh: array<vec4<f32>, 9>,    // irradiance / PI
    light_info: vec4<f32>,      // x: point light count
    lights: array<vec4<f32>, 32>, // per light: (position, range), (colour * intensity, 0)
};

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var shadow_map: texture_depth_2d_array;
@group(0) @binding(2) var shadow_sampler: sampler_comparison;
@group(0) @binding(3) var env_tex: texture_2d<f32>;
@group(0) @binding(4) var sky_tex: texture_2d<f32>;
@group(0) @binding(5) var env_sampler: sampler;
@group(0) @binding(6) var<storage, read> joint_palette: array<mat4x4<f32>>;

fn equirect_uv(d: vec3<f32>) -> vec2<f32> {
    let u = atan2(d.z, d.x) / (2.0 * PI) + 0.5;
    let v = acos(clamp(d.y, -1.0, 1.0)) / PI;
    return vec2<f32>(u, v);
}

fn sh_irradiance(n: vec3<f32>) -> vec3<f32> {
    let x = n.x; let y = n.y; let z = n.z;
    var r = frame.sh[0].rgb * 0.282095;
    r += frame.sh[1].rgb * (0.488603 * y);
    r += frame.sh[2].rgb * (0.488603 * z);
    r += frame.sh[3].rgb * (0.488603 * x);
    r += frame.sh[4].rgb * (1.092548 * x * y);
    r += frame.sh[5].rgb * (1.092548 * y * z);
    r += frame.sh[6].rgb * (0.315392 * (3.0 * z * z - 1.0));
    r += frame.sh[7].rgb * (1.092548 * x * z);
    r += frame.sh[8].rgb * (0.546274 * (x * x - y * y));
    return max(r, vec3<f32>(0.0));
}

// Exponential height fog integrated along the camera ray.
fn apply_fog(color: vec3<f32>, world_pos: vec3<f32>, dist_override: f32) -> vec3<f32> {
    let density = frame.fog_color.w;
    if (density <= 0.0) { return color; }
    let cam = frame.camera_pos.xyz;
    let to_p = world_pos - cam;
    var dist = length(to_p);
    if (dist_override > 0.0) { dist = dist_override; }
    let dir = to_p / max(length(to_p), 1e-4);
    let falloff = frame.fog_params.x;
    let h0 = cam.y - frame.fog_params.y;
    let dy = dir.y * dist * falloff;
    var height_term = 1.0;
    if (abs(dy) > 1e-3) { height_term = (1.0 - exp(-dy)) / dy; }
    let optical = density * dist * exp(-falloff * h0) * height_term;
    let f = min(1.0 - exp(-optical), frame.fog_params.z);
    let sun_amt = pow(max(dot(dir, frame.sun_dir.xyz), 0.0), 12.0) * frame.fog_params.w;
    let fc = frame.fog_color.rgb + frame.sun_color.rgb * (sun_amt / PI);
    return mix(color, fc, f);
}

fn interleaved_gradient_noise(p: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

// Smooth windowed inverse-square falloff (Karis 2013); zero at `range`.
fn point_light_falloff(d2: f32, range: f32) -> f32 {
    let x = d2 / (range * range);
    let w = clamp(1.0 - x * x, 0.0, 1.0);
    return w * w / max(d2, 0.01);
}
