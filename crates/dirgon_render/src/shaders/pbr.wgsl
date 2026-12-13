// ---- Dirgon PBR forward shader (metallic-roughness, GGX, IBL, CSM) -------------------------
// common.wgsl is prepended at load time.

struct Material {
    base_color: vec4<f32>,
    emissive: vec4<f32>,      // rgb; w: normal scale
    params: vec4<f32>,        // metallic, roughness, occlusion strength, alpha cutoff
    uv_transform: vec4<f32>,  // scale.xy, offset.zw
    flags: vec4<u32>,         // x: alpha mode (0 opaque, 1 mask, 2 blend), y: double sided
    toon: vec4<f32>,          // shade rgb, band threshold
    toon_params: vec4<f32>,   // band softness, rim, enabled, window depth
    outline: vec4<f32>,       // colour rgb, width in pixels at 1080p
    motion: vec4<f32>,        // x: wave speed, yz: snow line and enable flag, w: lens curvature
};

@group(1) @binding(0) var<uniform> material: Material;
@group(1) @binding(1) var base_tex: texture_2d<f32>;
@group(1) @binding(2) var mr_tex: texture_2d<f32>;
@group(1) @binding(3) var normal_tex: texture_2d<f32>;
@group(1) @binding(4) var occ_tex: texture_2d<f32>;
@group(1) @binding(5) var emissive_tex: texture_2d<f32>;
@group(1) @binding(6) var mat_sampler: sampler;
@group(1) @binding(7) var outline_tex: texture_2d<f32>;
@group(1) @binding(8) var bake_mul_tex: texture_2d<f32>;
@group(1) @binding(9) var bake_add_tex: texture_2d<f32>;

struct VertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(10) uv1: vec2<f32>,
    @location(11) tint_ao: vec4<f32>,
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
    @location(4) uv1: vec2<f32>,
    @location(5) tint_ao: vec4<f32>,
};

fn normal_matrix(m: mat4x4<f32>) -> mat3x3<f32> {
    let a = m[0].xyz;
    let b = m[1].xyz;
    let c = m[2].xyz;
    let s = sign(dot(a, cross(b, c)));
    return mat3x3<f32>(cross(b, c) * s, cross(c, a) * s, cross(a, b) * s);
}

fn finish_vertex(model: mat4x4<f32>, pos: vec3<f32>, nrm: vec3<f32>, uv: vec2<f32>, uv1: vec2<f32>, paint: vec4<f32>) -> VsOut {
    let world = model * vec4<f32>(pos, 1.0);
    var out: VsOut;
    out.clip = frame.view_proj * world;
    out.world_pos = world.xyz;
    out.normal = normal_matrix(model) * nrm;
    out.uv = uv;
    out.uv1 = uv1;
    out.tint_ao = vec4<f32>(pow(paint.rgb, vec3<f32>(2.2)), paint.a);
    out.view_depth = -(frame.view * world).z;
    return out;
}

@vertex
fn vs_static(v: VertexIn, inst: InstanceIn) -> VsOut {
    let model = mat4x4<f32>(inst.m0, inst.m1, inst.m2, inst.m3);
    return finish_vertex(model, v.position, v.normal, v.uv, v.uv1, v.tint_ao);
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
    return finish_vertex(model, p, n, v.uv, v.uv1, v.tint_ao);
}

// ---- inverted-hull outline ----------------------------------------------------------------
struct OutlineOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) uv: vec2<f32>,
};

// Pushes the back faces out along the normal by a constant screen width; the
// outline texture's alpha scales it (0 = no line, e.g. inside the face).
fn outline_vertex(model: mat4x4<f32>, pos: vec3<f32>, nrm: vec3<f32>, uv: vec2<f32>) -> OutlineOut {
    let world = model * vec4<f32>(pos, 1.0);
    var clip = frame.view_proj * world;
    let n_clip = (frame.view_proj * vec4<f32>(normal_matrix(model) * nrm, 0.0)).xy;
    let tuv = uv * material.uv_transform.xy + material.uv_transform.zw;
    let mask = textureSampleLevel(outline_tex, mat_sampler, tuv, 0.0).a;
    let px = material.outline.w * mask * frame.screen.y / 1080.0;
    let len = length(n_clip);
    if (len > 1e-6) {
        clip = vec4<f32>(clip.xy + n_clip / len * px * 2.0 * frame.screen.zw * clip.w, clip.zw);
    }
    var out: OutlineOut;
    out.clip = clip;
    out.world_pos = world.xyz;
    out.uv = tuv;
    return out;
}

@vertex
fn vs_outline_static(v: VertexIn, inst: InstanceIn) -> OutlineOut {
    let model = mat4x4<f32>(inst.m0, inst.m1, inst.m2, inst.m3);
    return outline_vertex(model, v.position, v.normal, v.uv);
}

@vertex
fn vs_outline_skinned(v: VertexIn, inst: InstanceIn, s: SkinIn) -> OutlineOut {
    let model = mat4x4<f32>(inst.m0, inst.m1, inst.m2, inst.m3);
    let skin = skin_matrix(inst.extra.x, s);
    let p = (skin * vec4<f32>(v.position, 1.0)).xyz;
    let n = (skin * vec4<f32>(v.normal, 0.0)).xyz;
    return outline_vertex(model, p, n, v.uv);
}

@fragment
fn fs_outline(in: OutlineOut) -> @location(0) vec4<f32> {
    let s = textureSample(outline_tex, mat_sampler, in.uv);
    if (s.a <= 0.0) { discard; }
    return vec4<f32>(apply_fog(material.outline.rgb * s.rgb, in.world_pos, 0.0), 1.0);
}

// ---- cel shading --------------------------------------------------------------------------
// Same luminance, only `amount` of the light's own hue.
fn keep_hue(c: vec3<f32>, amount: f32) -> vec3<f32> {
    return mix(vec3<f32>(dot(c, vec3<f32>(0.2126, 0.7152, 0.0722))), c, amount);
}

fn toon_band(nol: f32) -> f32 {
    let s = max(material.toon_params.x, 1e-3);
    return smoothstep(material.toon.w - s, material.toon.w + s, nol);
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

// Interior mapping for vertical window quads. UV0 spans the opening and
// UV1 packs width/height and a stable room variant. Only the glass receives
// reflections. Every wall in the virtual room is a ray/box intersection.
fn window_light(uv:vec2<f32>, props:vec2<f32>, n:vec3<f32>, view:vec3<f32>, tint:vec3<f32>,
                depth:f32, dist:f32, grain:f32) -> vec3<f32> {
    let up=vec3<f32>(0.,1.,0.);
    let side=normalize(cross(up,n));
    let face=max(0.03,dot(view,n));
    let aspect=max(props.x,0.28);
    let seed=fract(props.y);
    let hall=props.y>0.999;
    let opening=clamp(uv,vec2<f32>(0.0001),vec2<f32>(0.9999));
    let ofs=select(0.435,0.64,hall);
    let ray=vec2<f32>(-dot(view,side)/aspect,dot(view,up))/face;
    let origin=(opening-0.5)*ofs+0.5;
    let d=ray*ofs;
    let wall=select(origin,1.-origin,d>vec2<f32>(0.))/max(vec2<f32>(0.0001),abs(d));
    let back=depth*(0.66+seed*0.68);
    let t=min(back,min(wall.x,wall.y));
    let q=origin+t*d;
    let ceiling=q.y<0.0001;
    let floor=q.y>0.9999;
    let across=select(t/back,q.x,t>=back);
    let wash=mix(vec3<f32>(0.47,0.57,0.66),vec3<f32>(1.,0.746,0.45),smoothstep(0.33,0.82,seed));
    var room=wash * (0.012+0.062*seed);
    let daylight=0.36+0.64*max(0.,1.-t/back);
    if ceiling {
        let c=q.x-0.5;
        let z=t/back-0.42;
        let light=1.-smoothstep(0.042,0.072,abs(z)+abs(c)*0.08);
        let width=select(0.125,0.31,hall);
        let bar=light*(1.-smoothstep(width,width+0.04,abs(c)));
        let fall=exp(-19.*(c*c+z*z));
        room=room*1.26+wash*(bar+fall*0.12)*select(0.06,0.42,hall||seed>0.77);
        let seam=min(abs(fract(q.x*4.)-0.5),abs(fract(t*5.)-0.5));
        if hall{room*=0.60+smoothstep(0.023,0.052,seam)*0.4;}
    } else if floor {
        room*=0.48;
    } else {
        let doors=abs(fract(across*2.+seed*4.)-0.5);
        let doorway=step(doors,0.227)*step(0.359,q.y);
        let skirting=step(0.921,q.y);
        room*=1.-doorway*0.593-skirting*0.21;
        if hall {
            room+=vec3<f32>(0.129,0.141,0.128)*step(0.05,doors)*step(0.29,q.y)*step(q.y,0.72);
        }
    }
    room*=daylight;
    let blind=0.075+0.38*seed;
    let curtains=opening+ray*0.054;
    let x=curtains.x+0.029*sin(curtains.y*5.2+seed*7.);
    let drape=abs(x-0.5)-(0.41-0.246*seed);
    let folds=0.65+0.18*cos(x*117.)+0.12*sin(x*54.+seed*25.);
    let lod=1.-smoothstep(16.,40.,dist);
    if !hall && seed<0.77{
        let sheet=(1.-smoothstep(blind,blind+0.018,curtains.y));
        let stripe=0.79+0.17*cos(curtains.y*131.)*lod;
        let slats=select(0.,sheet,seed<0.29);
        let shade=mix(vec3<f32>(0.184,0.139,0.102),vec3<f32>(0.117,0.13,0.14),seed*1.28);
        room=mix(room,shade*mix(0.69,folds,lod),smoothstep(-0.02,0.016,drape)*0.806);
        room=mix(room,vec3<f32>(0.125,0.127,0.12)*stripe,slats*0.96);
    }
    let reflection=reflect(-view,n);
    let sky=textureSampleLevel(env_tex,env_sampler,equirect_uv(reflection),2.6+1.3*grain).rgb;
    let fresnel=0.054+0.34*pow(1.-clamp(face,0.,1.),3.);
    let haze=0.91+0.16*grain;
    let edge=min(opening,1.-opening);
    let rim=0.71+0.29*smoothstep(0.,0.05,min(edge.x,edge.y));
    return ((room*0.87+tint*0.068)*haze+sky*fresnel)*rim;
}


// Two crossed wave fields give non-repeating highlights. Sample the filtered
// environment at grazing angles and an explicit sun lobe close to reflection.
fn water_light(uv: vec2<f32>, surface: vec3<f32>, view: vec3<f32>, tint: vec3<f32>, dist: f32) -> vec3<f32> {
    let time = material.motion.x * frame.camera_pos.w;
    let u1 = uv + time * vec2<f32>(0.95, 0.28);
    let u2 = vec2<f32>(0.73 * uv.x + 0.68 * uv.y, 0.73 * uv.y - 0.68 * uv.x) * 2.73
        - time * vec2<f32>(0.67, -0.49);
    let s1 = textureSample(normal_tex, mat_sampler, u1).rg - 0.5;
    let s2 = textureSample(normal_tex, mat_sampler, u2).rg - 0.5;
    let slope = (s1 + 0.67 * s2) * material.emissive.w;
    let normal = normalize(surface + vec3<f32>(slope.x, slope.x * 0.22, slope.y));
    let reflection = reflect(-view, normal);
    let sky_uv = equirect_uv(normalize(vec3<f32>(reflection.x, abs(reflection.y) + 0.038, reflection.z)));
    let sky = textureSampleLevel(env_tex, env_sampler, sky_uv, 1.36 + min(2., dist * 0.018)).rgb;
    let fresnel = 0.035 + 0.72 * pow(1. - clamp(dot(view, normal), 0., 1.), 4.);
    let glint = pow(max(dot(reflection, frame.sun_dir.xyz), 0.), 275.);
    let scattering = tint * (0.32 + 0.17 * normal.y + 0.37 * slope.y);
    return mix(scattering, sky * 0.85, fresnel) + glint * frame.sun_color.rgb * 1.91;
}

struct FsOut {
    @location(0) color: vec4<f32>,
};

// Opaque curved glass with a cool coating, a small warm interference
// reflection and a vignette formed by the dark housing. Image detail comes
// from the active level panorama, so highlights move with the viewer.
fn coated_glass(p:vec3<f32>, geo:vec3<f32>, uv:vec2<f32>, v:vec3<f32>, tint:vec3<f32>) -> vec3<f32> {
    let rr=dot(uv,uv);
    let tangent_slope=uv*vec2<f32>(1.,-1.)*material.motion.w;
    let n=perturb_normal(geo,p,uv,normalize(vec3<f32>(tangent_slope,1.)));
    let r=reflect(-v,n);
    let facing=clamp(dot(n,v),0.,1.);
    let sky=textureSampleLevel(env_tex,env_sampler,equirect_uv(r),1.68).rgb;
    let gloss=0.16+0.41*(1.-facing)*(1.-facing);
    let rim=smoothstep(0.6,1.,rr);
    let horizon=smoothstep(-0.15,0.44,r.y);
    let sky_tint=mix(vec3<f32>(0.6,0.46,0.8),vec3<f32>(0.34,0.81,0.95),horizon);
    let coating=mix(vec3<f32>(0.009,0.024,0.048),tint*0.52+vec3<f32>(0.012,0.024,0.036),horizon);
    let glint=pow(clamp(dot(r,frame.sun_dir.xyz),0.,1.),256.);
    let amber=vec3<f32>(1.,0.59,0.27)*pow(max(0.,r.y),8.)*0.15;
    let halo=pow(max(1.-abs(rr-0.864)*8.,0.),2.)*vec3<f32>(0.021,0.06,0.074);
    return (coating+sky*sky_tint*gloss+amber+glint*frame.sun_color.rgb)*(1.-0.87*rim)+halo;
}

@fragment
fn fs_main(in: VsOut, @builtin(front_facing) front: bool) -> FsOut {
    let uv = in.uv * material.uv_transform.xy + material.uv_transform.zw;
    let base_s = textureSample(base_tex, mat_sampler, uv);
    let mr_s = textureSample(mr_tex, mat_sampler, uv);
    let nrm_s = textureSample(normal_tex, mat_sampler, uv).xyz;
    let occ_s = textureSample(occ_tex, mat_sampler, uv).r;
    let em_s = textureSample(emissive_tex, mat_sampler, uv).rgb;
    let bake_mul = textureSample(bake_mul_tex, mat_sampler, in.uv1).rgb;
    let bake_add = textureSample(bake_add_tex, mat_sampler, in.uv1).rgb;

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

    // Baked light maps (field and attraction shaders BGS0/BGC0/NEC*): the
    // light is in the textures, so no dynamic lighting on top.
    if (material.flags.z == 1u) {
        // The maps hold gamma-space values and the source game multiplies in gamma
        // space: (base_g × L_g)^2.2 = base_lin × L_g^2.2. Bind them as linear textures.
        let light = pow(bake_mul + select(vec3<f32>(0.0), bake_add, material.flags.w == 1u), vec3<f32>(2.2));
        var baked_out: FsOut;
        let lit = base.rgb * light + material.emissive.rgb * em_s;
        baked_out.color = vec4<f32>(apply_fog(lit, in.world_pos, 0.0), alpha);
        return baked_out;
    }

    var n = normalize(in.normal);
    if (!front) { n = -n; }
    let tn = normalize((nrm_s * 2.0 - 1.0) * vec3<f32>(material.emissive.w, material.emissive.w, 1.0));
    n = perturb_normal(n, in.world_pos, in.uv, tn);

    let metallic = clamp(material.params.x * mr_s.b, 0.0, 1.0);
    let roughness = clamp(material.params.y * mr_s.g, 0.045, 1.0);
    let ao = mix(1.0, occ_s, material.params.z) * in.tint_ao.a;
    var albedo = base.rgb * in.tint_ao.rgb;
    if material.motion.z > 0.5 {
        let surface = normalize(in.normal);
        let rise = in.world_pos.y - material.motion.y;
        let drift = textureSample(base_tex, mat_sampler, in.uv * 0.373 + vec2<f32>(0.018, 0.29)).r;
        let broken = (base_s.r * 0.68 + drift * 0.32 - 0.28);
        let incline = surface.y * 0.91 + n.y * 0.09;
        let snow = smoothstep(0.65, 0.77, incline + rise * 0.0065 + broken * 0.97)
            * smoothstep(-1., 9., rise + broken * 17.);
        albedo = mix(albedo, vec3<f32>(0.78, 0.87, 0.97) * (0.97 + broken * 0.41), snow);
        n = normalize(mix(n, surface, 0.72 * snow));
    }

    let v = normalize(frame.camera_pos.xyz - in.world_pos);
    let nov = max(dot(n, v), 1e-4);
    if material.motion.w>0. {
        var lens_out:FsOut;
        let glass=coated_glass(in.world_pos,normalize(in.normal),in.uv1,v,albedo);
        lens_out.color=vec4<f32>(apply_fog(glass*mix(0.73,1.,ao),in.world_pos,0.),1.);
        return lens_out;
    }
    if material.motion.x != 0. {
        var water_out: FsOut;
        let water = water_light(uv,normalize(in.normal),v,albedo,in.view_depth);
        let lit = shadow_factor(in.world_pos, normalize(in.normal), in.view_depth, in.clip.xy);
        water_out.color = vec4<f32>(apply_fog(water*(0.62+0.38*lit),in.world_pos,0.),1.);
        return water_out;
    }
    if material.toon_params.w>0. {
        var glass_out: FsOut;
        let glass=window_light(in.uv,in.uv1,normalize(in.normal),v,in.tint_ao.rgb,material.toon_params.w,
            in.view_depth,base_s.r);
        glass_out.color=vec4<f32>(apply_fog(glass*in.tint_ao.a,in.world_pos,0.),1.);
        return glass_out;
    }
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let diffuse_color = albedo * (1.0 - metallic);
    let a = roughness * roughness;

    if (material.toon_params.z > 0.5) {
        // Bands follow the smooth mesh normal: normal-map seams would become hard lines.
        let geo = normalize(in.normal) * select(-1.0, 1.0, front);
        var direct = frame.sun_color.rgb * toon_band(dot(geo, frame.sun_dir.xyz))
            * shadow_factor(in.world_pos, geo, in.view_depth, in.clip.xy);
        let n_pl = u32(frame.light_info.x);
        for (var li = 0u; li < n_pl; li++) {
            let lp = frame.lights[li * 2u];
            let to_l = lp.xyz - in.world_pos;
            let d2 = dot(to_l, to_l);
            if (d2 >= lp.w * lp.w) { continue; }
            let band = toon_band(dot(geo, to_l * inverseSqrt(max(d2, 1e-6))));
            direct += frame.lights[li * 2u + 1u].rgb * band * point_light_falloff(d2, lp.w);
        }
        // Mostly flat, mostly neutral light keeps the shade one tone and the
        // albedo's hue, as in cel art (a blue sky or a warm lamp would tint skin and cloth).
        let sky = mix(frame.sh[0].rgb * 0.282095, sh_irradiance(geo), 0.25);
        let ambient = keep_hue(sky, 0.3) * frame.sun_color.w;
        let light = ambient * material.toon.rgb + keep_hue(direct, 0.3) / PI;
        let rim = pow(1.0 - max(dot(geo, v), 0.0), 4.0) * material.toon_params.y;
        let toon_color = albedo * light * (1.0 + rim) + material.emissive.rgb * em_s;
        var toon_out: FsOut;
        toon_out.color = vec4<f32>(apply_fog(toon_color, in.world_pos, 0.0), alpha);
        return toon_out;
    }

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
