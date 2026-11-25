// ---- Dirgon PBR forward shader (metallic-roughness, GGX, IBL, CSM) -------------------------
// common.wgsl is prepended at load time.

struct Material {
    base_color: vec4<f32>,
    emissive: vec4<f32>,      // rgb; w: normal scale
    params: vec4<f32>,        // metallic, roughness, occlusion strength, alpha cutoff
    uv_transform: vec4<f32>,  // scale.xy, offset.zw
    flags: vec4<u32>,         // x: alpha mode (0 opaque, 1 mask, 2 blend), y: double sided
};

@group(1) @binding(0) var<uniform> material: Material;
@group(1) @binding(1) var base_tex: texture_2d<f32>;
@group(1) @binding(2) var mr_tex: texture_2d<f32>;
@group(1) @binding(3) var normal_tex: texture_2d<f32>;
@group(1) @binding(4) var occ_tex: texture_2d<f32>;
@group(1) @binding(5) var emissive_tex: texture_2d<f32>;
@group(1) @binding(6) var mat_sampler: sampler;

struct VertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

struct InstanceIn {
    @location(3) m0: vec4<f32>,
    @location(4) m1: vec4<f32>,
    @location(5) m2: vec4<f32>,
    @location(6) m3: vec4<f32>,
    @location(7) extra: vec4<u32>, // x: joint palette offset
};

struct SkinIn {
    @location(8) joints: vec4<u32>,
    @location(9) weights: vec4<f32>,
};

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) view_depth: f32,
};

fn normal_matrix(m: mat4x4<f32>) -> mat3x3<f32> {
    let a = m[0].xyz;
    let b = m[1].xyz;
    let c = m[2].xyz;
    let s = sign(dot(a, cross(b, c)));
    return mat3x3<f32>(cross(b, c) * s, cross(c, a) * s, cross(a, b) * s);
}

fn finish_vertex(model: mat4x4<f32>, pos: vec3<f32>, nrm: vec3<f32>, uv: vec2<f32>) -> VsOut {
    let world = model * vec4<f32>(pos, 1.0);
    var out: VsOut;
    out.clip = frame.view_proj * world;
    out.world_pos = world.xyz;
    out.normal = normal_matrix(model) * nrm;
    out.uv = uv;
    out.view_depth = -(frame.view * world).z;
    return out;
}

@vertex
fn vs_static(v: VertexIn, inst: InstanceIn) -> VsOut {
    let model = mat4x4<f32>(inst.m0, inst.m1, inst.m2, inst.m3);
    return finish_vertex(model, v.position, v.normal, v.uv);
}

fn skin_matrix(base: u32, s: SkinIn) -> mat4x4<f32> {
    return joint_palette[base + s.joints.x] * s.weights.x
         + joint_palette[base + s.joints.y] * s.weights.y
         + joint_palette[base + s.joints.z] * s.weights.z
         + joint_palette[base + s.joints.w] * s.weights.w;
}

@vertex
fn vs_skinned(v: VertexIn, inst: InstanceIn, s: SkinIn) -> VsOut {
    let model = mat4x4<f32>(inst.m0, inst.m1, inst.m2, inst.m3);
    let skin = skin_matrix(inst.extra.x, s);
    let p = (skin * vec4<f32>(v.position, 1.0)).xyz;
    let n = (skin * vec4<f32>(v.normal, 0.0)).xyz;
    return finish_vertex(model, p, n, v.uv);
}

// ---- BRDF -----------------------------------------------------------------------------------
fn d_ggx(noh: f32, a: f32) -> f32 {
    let a2 = a * a;
    let f = (noh * a2 - noh) * noh + 1.0;
    return a2 / (PI * f * f + 1e-7);
}

fn v_smith_ggx_correlated(nov: f32, nol: f32, a: f32) -> f32 {
    let a2 = a * a;
    let gv = nol * sqrt(nov * nov * (1.0 - a2) + a2);
    let gl = nov * sqrt(nol * nol * (1.0 - a2) + a2);
    return 0.5 / max(gv + gl, 1e-5);
}

fn f_schlick(f0: vec3<f32>, voh: f32) -> vec3<f32> {
    let f = pow(1.0 - voh, 5.0);
    return f0 + (vec3<f32>(1.0) - f0) * f;
}

fn env_brdf_approx(f0: vec3<f32>, roughness: f32, nov: f32) -> vec3<f32> {
    let c0 = vec4<f32>(-1.0, -0.0275, -0.572, 0.022);
    let c1 = vec4<f32>(1.0, 0.0425, 1.04, -0.04);
    let r = roughness * c0 + c1;
    let a004 = min(r.x * r.x, exp2(-9.28 * nov)) * r.x + r.y;
    let ab = vec2<f32>(-1.04, 1.04) * a004 + r.zw;
    return f0 * ab.x + ab.y;
}

fn perturb_normal(n: vec3<f32>, p: vec3<f32>, uv: vec2<f32>, tn: vec3<f32>) -> vec3<f32> {
    let dp1 = dpdx(p);
    let dp2 = dpdy(p);
    let duv1 = dpdx(uv);
    let duv2 = dpdy(uv);
    let dp2perp = cross(dp2, n);
    let dp1perp = cross(n, dp1);
    let t = dp2perp * duv1.x + dp1perp * duv2.x;
    // glTF UVs have v pointing down the image while +Y in the normal map points up.
    let b = -(dp2perp * duv1.y + dp1perp * duv2.y);
    let m = max(dot(t, t), dot(b, b));
    if (m < 1e-12) { return n; }
    let inv = inverseSqrt(m);
    return normalize(mat3x3<f32>(t * inv, b * inv, n) * tn);
}

fn shadow_factor(world_pos: vec3<f32>, n: vec3<f32>, view_depth: f32, frag: vec2<f32>) -> f32 {
    let splits = frame.cascade_splits;
    if (view_depth > splits.w) { return 1.0; }
    var c = 0u;
    if (view_depth > splits.x) { c = 1u; }
    if (view_depth > splits.y) { c = 2u; }
    if (view_depth > splits.z) { c = 3u; }
    let texel = frame.cascade_texel[c];
    let nol = dot(n, frame.sun_dir.xyz);
    let offset = n * texel * (1.0 + 1.5 * (1.0 - clamp(nol, 0.0, 1.0)));
    let lp = frame.cascade_vp[c] * vec4<f32>(world_pos + offset, 1.0);
    let uv = lp.xy * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5);
    let depth = lp.z - 0.0005;
    let dims = vec2<f32>(textureDimensions(shadow_map).xy);
    let ts = 1.0 / dims;
    // 4x4 rotated-grid PCF on top of hardware 2x2 comparison filtering.
    let angle = interleaved_gradient_noise(frag) * 6.2831853;
    let rot = mat2x2<f32>(cos(angle), sin(angle), -sin(angle), cos(angle));
    var sum = 0.0;
    for (var i = 0; i < 8; i++) {
        let fi = f32(i);
        let r = sqrt((fi + 0.5) / 8.0) * 1.8;
        let th = fi * 2.39996323;
        let o = rot * vec2<f32>(cos(th), sin(th)) * r;
        sum += textureSampleCompareLevel(shadow_map, shadow_sampler, uv + o * ts, i32(c), depth);
    }
    var s = sum / 8.0;
    // Fade out the last cascade.
    let fade = clamp((splits.w - view_depth) / (splits.w * 0.1), 0.0, 1.0);
    s = mix(1.0, s, fade);
    return mix(1.0, s, frame.sun_dir.w);
}

struct FsOut {
    @location(0) color: vec4<f32>,
};

@fragment
fn fs_main(in: VsOut, @builtin(front_facing) front: bool) -> FsOut {
    let uv = in.uv * material.uv_transform.xy + material.uv_transform.zw;
    let base_s = textureSample(base_tex, mat_sampler, uv);
    let mr_s = textureSample(mr_tex, mat_sampler, uv);
    let nrm_s = textureSample(normal_tex, mat_sampler, uv).xyz;
    let occ_s = textureSample(occ_tex, mat_sampler, uv).r;
    let em_s = textureSample(emissive_tex, mat_sampler, uv).rgb;

    let base = base_s * material.base_color;
    var alpha = base.a;
    let mode = material.flags.x;
    if (mode == 1u) {
        // Alpha-to-coverage friendly: sharpen alpha around the cutoff.
        let cutoff = material.params.w;
        alpha = clamp((alpha - cutoff) / max(fwidth(base_s.a), 1e-4) + 0.5, 0.0, 1.0);
        if (alpha <= 0.0) { discard; }
    } else if (mode == 0u) {
        alpha = 1.0;
    }

    var n = normalize(in.normal);
    if (!front) { n = -n; }
    let tn = normalize((nrm_s * 2.0 - 1.0) * vec3<f32>(material.emissive.w, material.emissive.w, 1.0));
    n = perturb_normal(n, in.world_pos, in.uv, tn);

    let metallic = clamp(material.params.x * mr_s.b, 0.0, 1.0);
    let roughness = clamp(material.params.y * mr_s.g, 0.045, 1.0);
    let ao = mix(1.0, occ_s, material.params.z);
    let albedo = base.rgb;

    let v = normalize(frame.camera_pos.xyz - in.world_pos);
    let nov = max(dot(n, v), 1e-4);
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let diffuse_color = albedo * (1.0 - metallic);
    let a = roughness * roughness;

    // --- sun ---
    let l = frame.sun_dir.xyz;
    let nol = clamp(dot(n, l), 0.0, 1.0);
    var color = vec3<f32>(0.0);
    let geo_n = normalize(in.normal) * select(-1.0, 1.0, front);
    let foliage = mode == 1u && material.flags.y == 1u;
    if (foliage) {
        // Thin leaves: light arriving at the back side is transmitted (warm, albedo tinted).
        let back = clamp(dot(-geo_n, l), 0.0, 1.0);
        if (back > 0.0) {
            let sh_back = shadow_factor(in.world_pos, -geo_n, in.view_depth, in.clip.xy);
            color += albedo * albedo * frame.sun_color.rgb * back * sh_back * (0.9 / PI);
        }
    }
    if (nol > 0.0) {
        let h = normalize(v + l);
        let noh = clamp(dot(n, h), 0.0, 1.0);
        let voh = clamp(dot(v, h), 0.0, 1.0);
        let f = f_schlick(f0, voh);
        let spec = d_ggx(noh, a) * v_smith_ggx_correlated(nov, nol, a) * f;
        let diff = diffuse_color * (vec3<f32>(1.0) - f) / PI;
        let shadow = shadow_factor(in.world_pos, normalize(in.normal) * select(-1.0, 1.0, front), in.view_depth, in.clip.xy);
        color += (diff + spec) * frame.sun_color.rgb * nol * shadow;
    }

    // --- dynamic point lights (muzzle flashes, lamps, explosions) ---
    let n_lights = u32(frame.light_info.x);
    for (var li = 0u; li < n_lights; li++) {
        let lp = frame.lights[li * 2u];
        let lc = frame.lights[li * 2u + 1u].rgb;
        let to_l = lp.xyz - in.world_pos;
        let d2 = dot(to_l, to_l);
        if (d2 >= lp.w * lp.w) { continue; }
        let ld = to_l * inverseSqrt(max(d2, 1e-6));
        let pl_nol = clamp(dot(n, ld), 0.0, 1.0);
        if (pl_nol <= 0.0) { continue; }
        let ph = normalize(v + ld);
        let pf = f_schlick(f0, clamp(dot(v, ph), 0.0, 1.0));
        let pspec = d_ggx(clamp(dot(n, ph), 0.0, 1.0), a) * v_smith_ggx_correlated(nov, pl_nol, a) * pf;
        let pdiff = diffuse_color * (vec3<f32>(1.0) - pf) / PI;
        color += (pdiff + pspec) * lc * pl_nol * point_light_falloff(d2, lp.w);
    }

    // --- image based lighting ---
    let ibl = frame.sun_color.w;
    let irradiance = sh_irradiance(n);
    let r = reflect(-v, n);
    let lod = clamp(log2(max(a, 0.0004) * 1.6 / frame.env_params.y), 0.0, frame.env_params.x - 1.0);
    var prefiltered = textureSampleLevel(env_tex, env_sampler, equirect_uv(r), lod).rgb;
    // Horizon occlusion: reflections pointing into the surface are blocked.
    let horizon = clamp(1.0 + dot(r, normalize(in.normal)), 0.0, 1.0);
    prefiltered *= horizon * horizon;
    let spec_occ = clamp(pow(nov + ao, exp2(-16.0 * a - 1.0)) - 1.0 + ao, 0.0, 1.0);
    let env_spec = prefiltered * env_brdf_approx(f0, roughness, nov) * spec_occ;
    color += (diffuse_color * irradiance * ao + env_spec) * ibl;

    color += material.emissive.rgb * em_s;
    color = apply_fog(color, in.world_pos, 0.0);

    var out: FsOut;
    out.color = vec4<f32>(color, alpha);
    return out;
}
