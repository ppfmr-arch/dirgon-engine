// ---- Sky background (equirect HDR) drawn where depth is still at the far plane ---------------
struct SkyOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_sky(@builtin(vertex_index) i: u32) -> SkyOut {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    let p = uv * 2.0 - 1.0;
    var o: SkyOut;
    o.clip = vec4<f32>(p, 0.0, 1.0); // reverse-Z: far plane is depth 0
    o.ndc = p;
    return o;
}

@fragment
fn fs_sky(in: SkyOut) -> @location(0) vec4<f32> {
    let world = frame.inv_view_proj * vec4<f32>(in.ndc, 0.5, 1.0);
    let dir = normalize(world.xyz / world.w - frame.camera_pos.xyz);
    var c = textureSampleLevel(sky_tex, env_sampler, equirect_uv(dir), 0.0).rgb * frame.env_params.z;
    // Lower hemisphere: blend into the fog/ground colour.
    let below = clamp(-dir.y * 8.0, 0.0, 1.0);
    c = mix(c, frame.fog_color.rgb * 0.6, below);
    // Atmospheric haze towards the horizon so distant geometry and sky blend.
    let haze = pow(1.0 - clamp(abs(dir.y), 0.0, 1.0), 6.0) * frame.fog_params.z * 0.85;
    let sun_amt = pow(max(dot(dir, frame.sun_dir.xyz), 0.0), 12.0) * frame.fog_params.w;
    let fc = frame.fog_color.rgb + frame.sun_color.rgb * (sun_amt / PI);
    c = mix(c, fc, haze * select(0.0, 1.0, frame.fog_color.w > 0.0));
    return vec4<f32>(c, 1.0);
}
