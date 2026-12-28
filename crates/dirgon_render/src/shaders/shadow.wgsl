// ---- Cascaded shadow map depth pass ---------------------------------------------------------
struct ShadowPass {
    light_vp: mat4x4<f32>,
    wind: vec4<f32>,
    weather: vec4<f32>,
};

@group(0) @binding(0) var<uniform> pass_data: ShadowPass;
@group(0) @binding(1) var<storage, read> joint_palette: array<mat4x4<f32>>;

struct Material {
    base_color: vec4<f32>,
    emissive: vec4<f32>,
    params: vec4<f32>,
    uv_transform: vec4<f32>,
    flags: vec4<u32>,
};
@group(1) @binding(0) var<uniform> material: Material;
@group(1) @binding(1) var base_tex: texture_2d<f32>;
@group(0) @binding(2) var coverage_sampler: sampler;

struct VertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(10) uv1: vec2<f32>,
};
struct InstanceIn {
    @location(3) m0: vec4<f32>,
    @location(4) m1: vec4<f32>,
    @location(5) m2: vec4<f32>,
    @location(6) m3: vec4<f32>,
    @location(7) extra: vec4<u32>,
};
struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_static(v: VertexIn, inst: InstanceIn) -> VsOut {
    let model = mat4x4<f32>(inst.m0, inst.m1, inst.m2, inst.m3);
    var o: VsOut;
    let world = model * vec4<f32>(v.position, 1.0);
    let front = pass_data.weather;
    var rain = front.w;
    if rain > 0. && front.z > 0. {
        rain *= smoothstep(0., 1.6, distance(model[3].xz, front.xy) - front.z);
    }
    let sway = wind_offset(world.xyz, model, v.uv1, pass_data.wind.x, rain);
    o.clip = pass_data.light_vp * (world + vec4<f32>(sway, 0.));
    o.uv = v.uv;
    return o;
}

@vertex
fn vs_skinned(v: VertexIn, inst: InstanceIn, s: SkinIn) -> VsOut {
    let model = mat4x4<f32>(inst.m0, inst.m1, inst.m2, inst.m3);
    let skin = skin_matrix(inst.extra.x, s);
    var o: VsOut;
    o.clip = pass_data.light_vp * (model * (skin * vec4<f32>(v.position, 1.0)));
    o.uv = v.uv;
    return o;
}

@fragment
fn fs_mask(in: VsOut) {
    let uv = in.uv * material.uv_transform.xy + material.uv_transform.zw;
    let a = textureSample(base_tex, coverage_sampler, uv).a * material.base_color.a;
    if (a < material.params.w) { discard; }
}
