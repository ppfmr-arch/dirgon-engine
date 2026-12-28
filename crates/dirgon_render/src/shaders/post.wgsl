// ---- Post-processing: physically based bloom + ACES tonemap --------------------------------
struct PostParams {
    texel: vec4<f32>,     // source texel size xy; z: first downsample pass flag
    tonemap: vec4<f32>,   // x: exposure, y: bloom strength, z: vignette, w: time
    grade: vec4<f32>,     // x: saturation, y: contrast, z: vibrance, w: unused
    wb: vec4<f32>,        // xyz: white-balance gains, w: tonemapper (0 ACES, 1 PBR Neutral, 2 AgX punchy)
};

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_sampler: sampler;
@group(0) @binding(2) var<uniform> params: PostParams;
@group(0) @binding(3) var bloom_tex: texture_2d<f32>;

struct FsIn {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) i: u32) -> FsIn {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    var o: FsIn;
    o.pos = vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
    o.uv = vec2<f32>(uv.x, 1.0 - uv.y);
    return o;
}

fn luma(c: vec3<f32>) -> f32 { return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722)); }

fn karis_weight(c: vec3<f32>) -> f32 { return 1.0 / (1.0 + luma(c)); }

// 13-tap downsample (Jimenez 2014, CoD:AW) with Karis average on the first pass.
@fragment
fn fs_bloom_down(in: FsIn) -> @location(0) vec4<f32> {
    let t = params.texel.xy;
    let uv = in.uv;
    let a = textureSampleLevel(src_tex, src_sampler, uv + t * vec2<f32>(-2.0, -2.0), 0.0).rgb;
    let b = textureSampleLevel(src_tex, src_sampler, uv + t * vec2<f32>(0.0, -2.0), 0.0).rgb;
    let c = textureSampleLevel(src_tex, src_sampler, uv + t * vec2<f32>(2.0, -2.0), 0.0).rgb;
    let d = textureSampleLevel(src_tex, src_sampler, uv + t * vec2<f32>(-2.0, 0.0), 0.0).rgb;
    let e = textureSampleLevel(src_tex, src_sampler, uv, 0.0).rgb;
    let f = textureSampleLevel(src_tex, src_sampler, uv + t * vec2<f32>(2.0, 0.0), 0.0).rgb;
    let g = textureSampleLevel(src_tex, src_sampler, uv + t * vec2<f32>(-2.0, 2.0), 0.0).rgb;
    let h = textureSampleLevel(src_tex, src_sampler, uv + t * vec2<f32>(0.0, 2.0), 0.0).rgb;
    let i = textureSampleLevel(src_tex, src_sampler, uv + t * vec2<f32>(2.0, 2.0), 0.0).rgb;
    let j = textureSampleLevel(src_tex, src_sampler, uv + t * vec2<f32>(-1.0, -1.0), 0.0).rgb;
    let k = textureSampleLevel(src_tex, src_sampler, uv + t * vec2<f32>(1.0, -1.0), 0.0).rgb;
    let l = textureSampleLevel(src_tex, src_sampler, uv + t * vec2<f32>(-1.0, 1.0), 0.0).rgb;
    let m = textureSampleLevel(src_tex, src_sampler, uv + t * vec2<f32>(1.0, 1.0), 0.0).rgb;
    var o: vec3<f32>;
    if (params.texel.z > 0.5) {
        let g0 = (a + b + d + e) * 0.25;
        let g1 = (b + c + e + f) * 0.25;
        let g2 = (d + e + g + h) * 0.25;
        let g3 = (e + f + h + i) * 0.25;
        let g4 = (j + k + l + m) * 0.25;
        let w0 = karis_weight(g0); let w1 = karis_weight(g1); let w2 = karis_weight(g2);
        let w3 = karis_weight(g3); let w4 = karis_weight(g4);
        o = (g0 * w0 * 0.125 + g1 * w1 * 0.125 + g2 * w2 * 0.125 + g3 * w3 * 0.125 + g4 * w4 * 0.5)
            / (w0 * 0.125 + w1 * 0.125 + w2 * 0.125 + w3 * 0.125 + w4 * 0.5);
    } else {
        o = e * 0.125 + (a + c + g + i) * 0.03125 + (b + d + f + h) * 0.0625 + (j + k + l + m) * 0.125;
    }
    return vec4<f32>(max(o, vec3<f32>(0.0)), 1.0);
}

// 3x3 tent upsample, additively blended into the next larger mip.
@fragment
fn fs_bloom_up(in: FsIn) -> @location(0) vec4<f32> {
    let t = params.texel.xy;
    let uv = in.uv;
    // Pair adjacent taps along each axis. Each bilinear sample carries 1/4 of the tent.
    let phase = fract(uv * vec2<f32>(textureDimensions(src_tex)) - 0.5);
    let lo = uv - (0.5 + 0.5 * phase) * t;
    let hi = lo + 1.5 * t;
    let s = textureSampleLevel(src_tex, src_sampler, lo, 0.0).rgb
          + textureSampleLevel(src_tex, src_sampler, vec2<f32>(hi.x, lo.y), 0.0).rgb
          + textureSampleLevel(src_tex, src_sampler, vec2<f32>(lo.x, hi.y), 0.0).rgb
          + textureSampleLevel(src_tex, src_sampler, hi, 0.0).rgb;
    return vec4<f32>(s * 0.25, 1.0);
}

// ACES fitted (Stephen Hill) — sRGB -> AP1-ish RRT+ODT approximation.
fn aces_fitted(c: vec3<f32>) -> vec3<f32> {
    let m1 = mat3x3<f32>(
        vec3<f32>(0.59719, 0.07600, 0.02840),
        vec3<f32>(0.35458, 0.90834, 0.13383),
        vec3<f32>(0.04823, 0.01566, 0.83777));
    let m2 = mat3x3<f32>(
        vec3<f32>(1.60475, -0.10208, -0.00327),
        vec3<f32>(-0.53108, 1.10813, -0.07276),
        vec3<f32>(-0.07367, -0.00605, 1.07602));
    let v = m1 * c;
    let a = v * (v + 0.0245786) - 0.000090537;
    let b = v * (0.983729 * v + 0.4329510) + 0.238081;
    return clamp(m2 * (a / b), vec3<f32>(0.0), vec3<f32>(1.0));
}

// Khronos PBR Neutral: keeps base colours (bright, saturated) and only compresses highlights.
fn pbr_neutral(color_in: vec3<f32>) -> vec3<f32> {
    let start_compression = 0.8 - 0.04;
    let desaturation = 0.15;
    var color = color_in;
    let x = min(color.r, min(color.g, color.b));
    let offset = select(0.04, x - 6.25 * x * x, x < 0.08);
    color -= vec3<f32>(offset);
    let peak = max(color.r, max(color.g, color.b));
    if (peak < start_compression) { return color; }
    let d = 1.0 - start_compression;
    let new_peak = 1.0 - d * d / (peak + d - start_compression);
    color *= new_peak / peak;
    let g = 1.0 - 1.0 / (desaturation * (peak - new_peak) + 1.0);
    return mix(color, vec3<f32>(new_peak), g);
}

// AgX (minimal fit by B. Wrensch) with the "punchy" look.
fn agx_contrast(x: vec3<f32>) -> vec3<f32> {
    let x2 = x * x;
    let x4 = x2 * x2;
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}

fn agx_punchy(val: vec3<f32>) -> vec3<f32> {
    let m = mat3x3<f32>(
        vec3<f32>(0.842479062253094, 0.0423282422610123, 0.0423756549057051),
        vec3<f32>(0.0784335999999992, 0.878468636469772, 0.0784336),
        vec3<f32>(0.0792237451477643, 0.0791661274605434, 0.879142973793104));
    let min_ev = -12.47393;
    let max_ev = 4.026069;
    var v = m * val;
    v = clamp(log2(max(v, vec3<f32>(1e-10))), vec3<f32>(min_ev), vec3<f32>(max_ev));
    v = (v - min_ev) / (max_ev - min_ev);
    v = agx_contrast(v);
    // Look: punchy.
    v = pow(max(v, vec3<f32>(0.0)), vec3<f32>(1.35));
    let l = dot(v, vec3<f32>(0.2126, 0.7152, 0.0722));
    v = vec3<f32>(l) + 1.4 * (v - vec3<f32>(l));
    let inv = mat3x3<f32>(
        vec3<f32>(1.19687900512017, -0.0528968517574562, -0.0529716355144438),
        vec3<f32>(-0.0980208811401368, 1.15190312990417, -0.0980434501171241),
        vec3<f32>(-0.0990297440797205, -0.0989611768448433, 1.15107367264116));
    return pow(max(inv * v, vec3<f32>(0.0)), vec3<f32>(2.2));
}

@fragment
fn fs_tonemap(in: FsIn) -> @location(0) vec4<f32> {
    var coord=in.uv;
    let dive=params.texel.z;
    let clock=params.texel.w;
    if dive>0. {
        // Refract the resolved 3D image only. The native UI stays perfectly still.
        let ripple=vec2<f32>(in.uv.y*24.+clock*2.6, in.uv.x*16.-clock*2.45);
        coord+=dive*(.00197*sin(ripple)+.00086*sin(ripple.yx*2.6+ripple*.76));
        coord=clamp(coord,vec2<f32>(.001),vec2<f32>(.999));
    }
    let center = textureSampleLevel(src_tex,src_sampler,coord,0.).rgb;
    let px = 1./vec2<f32>(textureDimensions(src_tex));
    let left = textureSampleLevel(src_tex,src_sampler,coord-vec2<f32>(px.x,0.),0.).rgb;
    let right = textureSampleLevel(src_tex,src_sampler,coord+vec2<f32>(px.x,0.),0.).rgb;
    let up = textureSampleLevel(src_tex,src_sampler,coord-vec2<f32>(0.,px.y),0.).rgb;
    let down = textureSampleLevel(src_tex,src_sampler,coord+vec2<f32>(0.,px.y),0.).rgb;
    // Sharpen shallow gradients. Suppress ringing around wires, leaves and highlights.
    let low = min(center,min(min(left,right),min(up,down)));
    let high = max(center,max(max(left,right),max(up,down)));
    let contrast = luma(high-low)/(.065+luma(high+low));
    let edge = smoothstep(.16,.61,contrast);
    let mean = (left+right+up+down)*.25;
    let detail = center-mean;
    let limit = .004+center*.073;
    let gain = mix(params.texel.x,-.138,edge);
    var hdr = max(center+clamp(detail*gain,-limit,limit),vec3<f32>(0.));
    // Single-sample edges: reuse the four taps above to smooth stair steps
    // along the edge, not across it. No extra full-screen pass or history.
    if params.texel.y > .5 {
        let x = abs(luma(left-right));
        let y = abs(luma(up-down));
        let along = mix((left+right)*.5,(up+down)*.5, x / (x+y+.0001));
        let diagonal = min(x,y) / (max(x,y)+.0001);
        hdr = mix(hdr,clamp(along,low,high),edge*(.11+.24*diagonal));
    }
    if params.tonemap.y != 0.0 {
        let bloom = textureSampleLevel(bloom_tex, src_sampler, coord, 0.0).rgb;
        hdr = mix(hdr, bloom, params.tonemap.y);
    }
    if dive>0. {
        let ray=coord.x+.36*coord.y;
        let light=sin(17.*ray+clock*.67+sin(ray*47.-clock*.52));
        let shafts=max(0.,.5+.5*light)*pow(1.-coord.y,2.);
        let vignette=dot(coord-.5,coord-.5);
        let blue=(hdr*vec3<f32>(.58,.94,1.14)+vec3<f32>(.008,.14,.19)*(.26+shafts))*(1.-.76*vignette);
        hdr=mix(hdr,blue,dive);
    }
    var c = hdr * params.tonemap.x * params.wb.xyz;
    // Vibrance: lift saturation of muted colours more than of already vivid ones.
    let mx = max(c.r, max(c.g, c.b));
    let mn = min(c.r, min(c.g, c.b));
    let sat = (mx - mn) / max(mx, 1e-4);
    let l = luma(c);
    c = max(mix(vec3<f32>(l), c, params.grade.x * (1.0 + params.grade.z * (1.0 - sat))), vec3<f32>(0.0));
    let tm = u32(params.wb.w + 0.5);
    if (tm == 1u) {
        c = clamp(pbr_neutral(c), vec3<f32>(0.0), vec3<f32>(1.0));
    } else if (tm == 2u) {
        c = clamp(agx_punchy(c), vec3<f32>(0.0), vec3<f32>(1.0));
    } else {
        c = aces_fitted(c);
    }
    c = pow(c, vec3<f32>(params.grade.y));
    // Vignette.
    let d = in.uv - vec2<f32>(0.5);
    c *= 1.0 - params.tonemap.z * dot(d, d) * 1.6;
    // Dither to kill banding (output is sRGB-encoded by the swapchain).
    let n = fract(52.9829189*fract(dot(in.pos.xy,vec2<f32>(.06711056,.00583715))))-.5;
    c += n*(sqrt(max(c,vec3<f32>(0.)))*1.6+.064)/255.;
    return vec4<f32>(c, 1.0);
}
