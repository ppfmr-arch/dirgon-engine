// ---- Dirgon PBR forward shader (metallic-roughness, GGX, IBL, CSM) -------------------------
// common.wgsl is prepended at load time.

override skinned_body: bool = false;
// 0 keeps cutouts, -1 solid tags, -2 rigid painted surfaces, positive values specialize a mesh.
override surface_label: f32 = 0.;

struct Material {
    base_color: vec4<f32>,
    emissive: vec4<f32>,      // rgb; w: normal scale
    params: vec4<f32>,        // metallic, roughness, occlusion strength, alpha cutoff
    uv_transform: vec4<f32>,  // scale.xy, offset.zw
    flags: vec4<u32>,         // x: alpha mode (0 opaque, 1 mask, 2 blend), y: two-sided bit + five texture bits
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

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) view_depth: f32,
    @location(4) uv1: vec2<f32>,
    @location(5) tint_ao: vec4<f32>,
    @location(6) dissolve: vec2<f32>,
    @location(7) rest: vec3<f32>,
    @location(8) @interpolate(flat) rim: u32,
};

fn normal_matrix(m: mat4x4<f32>) -> mat3x3<f32> {
    let a = m[0].xyz;
    let b = m[1].xyz;
    let c = m[2].xyz;
    let s = sign(dot(a, cross(b, c)));
    return mat3x3<f32>(cross(b, c) * s, cross(c, a) * s, cross(a, b) * s);
}

fn finish_vertex(model: mat4x4<f32>, pos: vec3<f32>, nrm: vec3<f32>, uv: vec2<f32>, uv1: vec2<f32>, paint: vec4<f32>, environment: bool) -> VsOut {
    var world = model * vec4<f32>(pos, 1.0);
    if environment && material.motion.x == 0. {
        world += vec4<f32>(wind_offset(world.xyz, model, uv1, frame.camera_pos.w, rain_at(model[3].xz)), 0.);
    }
    if environment && material.motion.x != 0. {
        if uv1.x > .5 && frame.surge.w > 0. {
            world = vec4<f32>(breaker_position(pos, uv), 1.);
        }
        world.y += ocean_height(world.xz, uv1.y, frame.light_info.z);
    }
    var out: VsOut;
    out.clip = frame.view_proj * world;
    out.world_pos = world.xyz;
    out.normal = normal_matrix(model) * nrm;
    out.uv = uv;
    out.uv1 = uv1;
    out.rest = pos;
    out.tint_ao = vec4<f32>(pow(paint.rgb, vec3<f32>(2.2)), paint.a);
    out.view_depth = -(frame.view * world).z;
    return out;
}

@vertex
fn vs_static(v: VertexIn, inst: InstanceIn) -> VsOut {
    let model = mat4x4<f32>(inst.m0, inst.m1, inst.m2, inst.m3);
    var out = finish_vertex(model, v.position, v.normal, v.uv, v.uv1, v.tint_ao, true);
    out.rim = inst.extra.z;
    return out;
}

@vertex
fn vs_rigid(v: VertexIn, inst: InstanceIn) -> VsOut {
    let model = mat4x4<f32>(inst.m0, inst.m1, inst.m2, inst.m3);
    var out = finish_vertex(model, v.position, v.normal, v.uv, v.uv1, v.tint_ao, false);
    out.rim = inst.extra.z;
    return out;
}

@vertex
fn vs_skinned(v: VertexIn, inst: InstanceIn, s: SkinIn) -> VsOut {
    let model = mat4x4<f32>(inst.m0, inst.m1, inst.m2, inst.m3);
    let skin = skin_matrix(inst.extra.x, s);
    let p = (skin * vec4<f32>(v.position, 1.0)).xyz;
    let n = (skin * vec4<f32>(v.normal, 0.0)).xyz;
    var out = finish_vertex(model, p, n, v.uv, v.uv1, v.tint_ao, false);
    out.rest = v.position;
    out.dissolve = vec2<f32>(bitcast<f32>(inst.extra.y), p.y);
    return out;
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

// Four bilinear depth comparisons integrate a stable 3x3 tent at any subtexel phase.
fn cascade_visibility(c: u32, p: vec3<f32>, offset: vec3<f32>) -> f32 {
    let lp = frame.cascade_vp[c] * vec4<f32>(p + offset*frame.cascade_texel[c],1.);
    let dims = vec2<f32>(textureDimensions(shadow_map).xy);
    let pixel = (lp.xy*vec2<f32>(.5,-.5)+.5)*dims-.5;
    let center = floor(pixel)+.5;
    let f = fract(pixel);
    let a = 3.-2.*f;
    let b = 1.+2.*f;
    let lo = (center-1.+(2.-f)/a)/dims;
    let hi = (center+1.+f/b)/dims;
    let z = lp.z-.000031;
    let layer = i32(c);
    let left = textureSampleCompareLevel(shadow_map,shadow_sampler,lo,layer,z)*a.y
             + textureSampleCompareLevel(shadow_map,shadow_sampler,vec2<f32>(lo.x,hi.y),layer,z)*b.y;
    let right = textureSampleCompareLevel(shadow_map,shadow_sampler,vec2<f32>(hi.x,lo.y),layer,z)*a.y
              + textureSampleCompareLevel(shadow_map,shadow_sampler,hi,layer,z)*b.y;
    return (left*a.x+right*b.x)*.0625;
}

fn shadow_factor(world_pos: vec3<f32>, n: vec3<f32>, view_depth: f32) -> f32 {
    let splits = frame.cascade_splits;
    if view_depth>=splits.w || frame.sun_dir.w<=0. {return 1.;}
    var c = 0u;
    if view_depth>splits.x {c=1u;}
    if view_depth>splits.y {c=2u;}
    if view_depth>splits.z {c=3u;}
    let offset = n*(1.83-clamp(dot(n,frame.sun_dir.xyz),0.,1.));
    let primary = cascade_visibility(c,world_pos,offset);
    let blend = smoothstep(splits[c]*.9,splits[c],view_depth);
    var next = 1.;
    if blend>0. && c<3u {next=cascade_visibility(c+1u,world_pos,offset);}
    return mix(1.,mix(primary,next,blend),frame.sun_dir.w);
}

// shortcut: trace upright building envelopes, use a second scene pass for exact silhouettes.
fn street_reflection(origin: vec3<f32>, r: vec3<f32>, sky: vec3<f32>, pixel: f32) -> vec3<f32> {
    if frame.facades[1].w==0. || r.y<-.63 {return sky;}
    let inv = select(vec3<f32>(-1.),vec3<f32>(1.),r>=vec3<f32>(0.))/max(abs(r),vec3<f32>(.00001));
    var closest = 84.;
    var hit = vec4<f32>(0.);
    var shade = 0.;
    for(var i=0u; i<32u; i+=2u) {
        let lo = frame.facades[i];
        let hi = frame.facades[i+1u];
        if hi.w==0. {break;}
        let a = (lo.xyz-origin)*inv;
        let b = (hi.xyz-origin)*inv;
        let near = min(a,b);
        let far = max(a,b);
        let entry = max(max(near.x,near.z),near.y);
        let exit = min(min(far.x,far.z),far.y);
        if entry>1. && entry<closest && entry<exit && lo.w>0. {
            let on_x = near.x>near.z;
            let p = origin+r*entry;
            let u = select(p.x,p.z,on_x);
            let face = select(frame.sun_dir.z,frame.sun_dir.x,on_x);
            shade = max(0.,-sign(select(r.z,r.x,on_x))*face);
            hit = vec4<f32>(u,p.y-lo.y,hi.y-p.y,lo.w);
            closest = entry;
        }
    }
    if closest>=84. {return sky;}
    let grid = hit.xy / vec2<f32>(2.82,3.79);
    let room = pos_hash(floor(grid));
    let aa = clamp(.023+pixel*.87+closest*.0018,.025,.37);
    let pane = 1.-smoothstep(.27-aa,.31+aa,max(abs(fract(grid.x)-.5),abs(fract(grid.y)-.55)));
    let night = 1.-smoothstep(.18,.74,frame.env_params.z);
    let light = vec3<f32>(1.87,.83,.34)*night*step(.657,room);
    let glass = vec3<f32>(.068,.103,.157)*(.34+room)+light;
    let wall = vec3<f32>(.151,.159,.186)+vec3<f32>(.54,.42,.29)*shade*(1.-frame.weather.w*.88);
    let reflected = mix(wall,glass,pane);
    let fade = hit.w*(1.-smoothstep(46.,84.,closest))*smoothstep(.0,.26,hit.z);
    return mix(sky,reflected,fade*.92);
}

// The wall, shelving and display counter sit at different depths behind the glass.
fn shop_wall(p: vec2<f32>, seed: f32, back: bool, ratio: f32, lod: f32) -> vec3<f32> {
    let wood = mix(vec3<f32>(.084,.039,.022), vec3<f32>(.26,.142,.066), seed);
    let lamp = vec3<f32>(1.,.61,.286);
    let x = p.x - .5;
    let beams = exp(-32.*abs(p.y-.145));
    let panel = .83+.11*cos(p.x*31.)+.052*cos(p.x*97.)*lod;
    let pool = exp(-6.*p.y*p.y-4.*x*x);
    var wall = wood*panel*(.41+pool) + lamp*(beams*.414+pool*.16);
    if (back && seed < .78) || (!back && seed > .41) {
        let columns = select(11.,17.,seed>.53);
        let uv = (p-vec2<f32>(.076,.267))*vec2<f32>(columns,7.8);
        let cell = floor(uv);
        let f = fract(uv);
        let hue = pos_hash(cell+seed*29.);
        let edge = min(.422-abs(x),.26-abs(p.y-.52));
        let shelf = smoothstep(.845,.92,f.y);
        let height = .27+.54*fract(hue*28.);
        let stock = smoothstep(.86-height,.91-height,f.y) * smoothstep(.019,.115,min(f.x,1.-f.x));
        let lacquer = mix(vec3<f32>(.023,.093,.105),vec3<f32>(.38,.089,.033),hue);
        let spine = mix(lacquer,lamp*.55,step(.68,fract(hue*9.)));
        let label = 1.-smoothstep(.008,.036,abs(f.y-.73));
        let book = spine*(.59+.44*f.x)+lamp*.231*label;
        let rack = mix(mix(wood*.125,book,stock),wood*1.38,shelf);
        let shelf_light = lamp*.125*exp(-9.*f.y);
        wall = mix(wall, mix(wood*.85,rack+shelf_light,lod),smoothstep(.0,.032,edge));
        wall *= 1.-.47*lod*(1.-smoothstep(.006,.017,abs(fract(p.x*3.+.5)-.5)));
    } else {
        // Framed landscape on the return wall.
        let edge = min(.293-abs(x),.171-abs(p.y-.464));
        let mountain = .504+.072*pos_noise(vec2<f32>(p.x*13.,seed*95.))-.29*abs(x);
        let sky = mix(vec3<f32>(.064,.157,.21),lamp*.91,smoothstep(.25,.54,p.y));
        let ridge = mix(sky,vec3<f32>(.025,.053,.064),smoothstep(mountain,mountain+.014,p.y));
        let print = mix(ridge,lamp,1.-smoothstep(.044,.052,length((p-vec2<f32>(.56,.395))*vec2<f32>(ratio,1.))));
        wall = mix(wall, mix(wood*.21,print,smoothstep(.013,.021,edge)),smoothstep(-.004,.0,edge));
    }
    return wall;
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
    let lod=1.-smoothstep(13.,44.,dist);
    let penetration=0.48+0.52*max(0.,1.-t/back);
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
    } else if props.y>2. {
        room=shop_wall(vec2<f32>(across,q.y),seed,t>=back,select(back*ofs,aspect,t>=back),lod);
    } else {
        let doors=abs(fract(across*2.+seed*4.)-0.5);
        let doorway=step(doors,0.227)*step(0.359,q.y);
        let skirting=step(0.921,q.y);
        room*=1.-doorway*0.593-skirting*0.21;
        if hall {
            room+=vec3<f32>(0.129,0.141,0.128)*step(0.05,doors)*step(0.29,q.y)*step(q.y,0.72);
        }
    }
    room*=penetration;
    if props.y>2. {
        let local=opening+ray*.147;
        let light=vec3<f32>(1.,.582,.216);
        let x=abs(local.x-.36-seed*.28)*aspect;
        let y=local.y-.118-.16*fract(seed*5.);
        let shade=max(x-.037-y*.67,abs(y)-.034);
        let cap=1.-smoothstep(.0,.008,shade);
        let cord=(1.-smoothstep(.002,.005,x))*step(y,-.025)*lod;
        let paint=mix(vec3<f32>(.023,.041,.052),vec3<f32>(.32,.097,.037),seed);
        let metal=paint*(.46+.82*exp(-94.*abs(x-.023)));
        room=mix(room,vec3<f32>(.014,.02,.027),cord);
        room=mix(room,metal+light*2.7*smoothstep(.019,.034,y),cap);
        room+=light*.37*exp(-123.*(x*x+y*y));
        let ledge=opening.y+ray.y*.255-.735-.09*seed;
        let counter=vec3<f32>(.035,.022,.018)*(.6+.22*lod*cos(local.x*72.));
        room=mix(room,counter+light*.235*exp(-73.*abs(ledge-.012)),smoothstep(-.01,.003,ledge));
        return room*(.83+.62*(1.-clamp(frame.env_params.z,0.,1.)));
    }
    let blind=0.075+0.38*seed;
    let curtains=opening+ray*0.054;
    let x=curtains.x+0.029*sin(curtains.y*5.2+seed*7.);
    let drape=abs(x-0.5)-(0.41-0.246*seed);
    let folds=0.65+0.18*cos(x*117.)+0.12*sin(x*54.+seed*25.);
    if !hall && seed<0.77{
        let sheet=(1.-smoothstep(blind,blind+0.018,curtains.y));
        let stripe=0.79+0.17*cos(curtains.y*131.)*lod;
        let slats=select(0.,sheet,seed<0.29);
        let shade=mix(vec3<f32>(0.184,0.139,0.102),vec3<f32>(0.117,0.13,0.14),seed*1.28);
        room=mix(room,shade*mix(0.69,folds,lod),smoothstep(-0.02,0.016,drape)*0.806);
        room=mix(room,vec3<f32>(0.125,0.127,0.12)*stripe,slats*0.96);
    }
    if material.toon_params.w<=0. {return room;}
    let reflection=reflect(-view,n);
    let sky=textureSampleLevel(env_tex,env_sampler,equirect_uv(reflection),2.6+1.3*grain).rgb;
    let fresnel=0.054+0.34*pow(1.-clamp(face,0.,1.),3.);
    let haze=0.91+0.16*grain;
    let edge=min(opening,1.-opening);
    let rim=0.71+0.29*smoothstep(0.,0.05,min(edge.x,edge.y));
    return ((room*0.87+tint*0.068)*haze+sky*fresnel)*rim;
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

// Pixel materials for the western island. Quantise before hashing, then fade
// high frequencies at distance so the village stays stable from the air.
fn block_pixel(uv:vec2<f32>, n:vec3<f32>, key:f32, lod:i32)->vec4<f32>{
 let server = key>=64.;
 var i=i32(key)-select(20,64,server);
 let top=abs(n.y)>.5;
 if i==0 && n.y<.5 {i=select(18,21,n.y<-.5 || (!server && uv.y>1.));}
 if i==2 && top {i=16;}
 if i==10 && !top {i=20;}
 if i==14 && top {i=19;}
 if i==22 && top {i=23;}
 if i==26 && top {i=27;}
 if i==28 && top {i=29;}
 let cols=select(8,16,server);
 let tile=vec2<i32>(i%cols,i/cols);
 let step_px=16 >> u32(lod);
 return textureLoad(bake_add_tex,tile*step_px+vec2<i32>(fract(uv)*f32(step_px)),lod);
}
// Stop sampling procedural features once a pixel spans a whole period.
fn band(periods: f32) -> f32 {
    return 1. - smoothstep(.32, 1.12, periods);
}

// One expanding ring per impact. Its radius stays inside the cell at all ages.
fn droplet(p:vec2<f32>, t:f32)->vec2<f32>{
    let cell=floor(p);
    let seed=pos_hash(cell);
    let d=fract(p)-.5+(vec2<f32>(seed,pos_hash(cell+13.))-.5)*.42;
    let age=fract(t*(1.32+.41*seed)+pos_hash(cell+5.31));
    let r=length(d);
    let x=r-age*.215;
    let pulse=sin(x*102.)*(1.-smoothstep(.016,.073,abs(x)));
    return d/max(.01,r)*pulse*smoothstep(0.,.065,age)*(1.-age);
}

fn plant_tint(p: vec3<f32>, base: vec3<f32>) -> vec3<f32> {
    let s = p.xz + p.y * vec2<f32>(0.31, 0.77);
    let b = pos_noise(s * 2.6);
    let strength = band(length(fwidth(s))*11.);
    var leaf = 0.;
    if strength > 0. { leaf = pos_noise(s * vec2<f32>(8.6, 13.) + b) * strength; }
    let tips = smoothstep(-0.2, 0.36, leaf + b * 0.65);
    let tint = vec3<f32>(.59, .76, .89) + tips * vec3<f32>(.61, .51, .23);
    let warm = base.g * daylight();
    return tint * (base + vec3<f32>(warm*(.026 + tips*.114), warm*.076, -min(warm*.173,base.b*.44)));
}

fn sky_tint(bluehour: f32) -> vec3<f32> {
    let evening = (1. - smoothstep(.52, .99, frame.env_params.z)) * (1. - bluehour);
    return mix(vec3<f32>(1.) + daylight()*vec3<f32>(.29,.032,-.18) + vec3<f32>(.31,-.057,-.16)*evening, vec3<f32>(.49,.72,1.64), bluehour);
}

fn plant_glow(view: vec3<f32>, weight: f32) -> vec3<f32> {
    let glow = pow(max(0., dot(-frame.sun_dir.xyz,view)), 3.);
    return vec3<f32>(0.59, 0.45, 0.14) * (.082 + glow*(1.6+.56*daylight()) + 0.17*weight);
}

fn sun_transmission(p: vec3<f32>) -> f32 {
    let uv = (p.xz + frame.sun_dir.xz * (130.-p.y)*.71)*.016 + vec2<f32>(frame.camera_pos.w*.013,0.);
    return 1. - smoothstep(.086,.46, pos_noise(uv) + .28*pos_noise(uv*2.34))*.29;
}

// Move foreground leaves out of the sight line without fading their shadows.
fn leaf_visibility(v: VsOut) -> f32 {
    if v.view_depth > 9. {return 1.;}
    let screen = v.clip.xy * frame.screen.zw;
    let centre = mix(vec2<f32>(.5), frame.follow.xy, .5);
    let extent = length((screen-centre)*vec2<f32>(1.32,.82));
    let clear = (1.-smoothstep(.31,.67,extent))*frame.follow.w;
    let near = mix(.37, min(7.,frame.follow.z + 1.66), clear);
    return smoothstep(near, near+1.27, v.view_depth);
}

// Share the cone and its first obstruction with the visible shaft.
fn beam_light(p: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    var light = vec3<f32>(0.);
    for (var i = 0u; i < 12u; i += 3u) {
        let lamp = frame.beams[i];
        if lamp.w == 0. { break; }
        let axis = frame.beams[i+1u];
        let d = p - lamp.xyz;
        let along = dot(d, axis.xyz);
        if along <= 0. || along > lamp.w { continue; }
        let radius = .18 + along * axis.w;
        let side = d - axis.xyz * along;
        let edge = dot(side, side) / (radius*radius);
        let pool = (1. - smoothstep(.32, 1., edge)) / (1. + .00012*along*along);
        light += frame.beams[i+2u].rgb * (pool * max(dot(n, -axis.xyz), 0.));
    }
    return light;
}

// The cutout foliage has a single colour map and no metallic or normal layers.
@fragment
fn fs_leaves(in: VsOut, @builtin(front_facing) front: bool) -> FsOut {
    let tex = textureSample(base_tex, mat_sampler, in.uv);
    let coverage = (tex.a - material.params.w) / max(fwidth(tex.a), 1e-4);
    let alpha = saturate(coverage + 0.5) * leaf_visibility(in);
    if (alpha <= 0.) { discard; }
    let base = tex.rgb;
    let p = in.world_pos;
    let n = normalize(in.normal);
    let v = normalize(frame.camera_pos.xyz - p);
    let albedo = plant_tint(in.rest, base * in.tint_ao.rgb);
    let nl = dot(n, frame.sun_dir.xyz);
    let sun = shadow_factor(p, select(-n,n,nl>0.), in.view_depth);
    // Backlit needles transmit a portion of the sun through the same tint once.
    let lambert = select(vec3<f32>(.28,.32,.17), vec3<f32>(.96), nl>0.) * sun_transmission(p);
    var light = lambert * frame.sun_color.rgb * (abs(nl) * sun / PI) + beam_light(p, n) / PI;
    for (var i = 0u; i < u32(frame.light_info.x); i++) {
        let lamp = frame.lights[2u*i];
        let delta = lamp.xyz - p;
        let d2 = dot(delta, delta);
        if d2 < lamp.w*lamp.w {
            let cosine = max(dot(n,delta) * inverseSqrt(max(d2,1e-6)),0.);
            light += frame.lights[2u*i+1u].rgb * (.96 / PI * cosine * point_light_falloff(d2,lamp.w));
        }
    }
    let sky = sky_tint(1.-smoothstep(.13,.5,frame.env_params.z)) * frame.sun_color.w;
    let scatter = plant_glow(v, in.uv1.y);
    let diff = mix(sh_irradiance(n), frame.sh[0].rgb * .282095, .37*max(0.,-n.y)) * in.tint_ao.a;
    let lit = albedo * (light + (diff + scatter)*sky) + .014*diff*sky;
    let air = 1. - exp(-in.view_depth * .00172);
    let color = mix(lit, lit * vec3<f32>(.69,.8,1.15)+vec3<f32>(.034,.084,.138), air*.57*frame.env_params.z);
    let depth = select(alpha, in.view_depth+2., frame.light_info.w > 0. && alpha >= .99);
    return FsOut(vec4<f32>(apply_fog(color, p, 0.), depth));
}

@fragment
fn fs_water(in: VsOut) -> FsOut {
    return FsOut(vec4<f32>(ocean(in), 1.));
}

@fragment
fn fs_main(in: VsOut, @builtin(front_facing) front: bool) -> FsOut {
    if surface_label == 0. && material.motion.x != 0. {
        var water: FsOut;
        water.color = vec4<f32>(ocean(in), 1.);
        return water;
    }
    let uv = in.uv * material.uv_transform.xy + material.uv_transform.zw;
    let painted = surface_label == -2.;
    if !painted && material.motion.w < 0. {
        let p = (uv - 0.5) * 2.;
        let r = length(p);
        let edge = smoothstep(0.64, 1., r);
        let width = max(fwidth(p.x), fwidth(p.y));
        let coord = 0.5 + p * (0.495 - edge * 0.013);
        var scene = textureSampleLevel(base_tex, mat_sampler, coord, 0.).rgb;
        scene *= vec3<f32>(0.956, 1.014, 0.99) * (1. - 0.62*edge*edge);
        let coating = pow(max(0., dot(p,vec2<f32>(-0.736,-0.677))), 7.);
        scene += vec3<f32>(0.105,0.225,0.31) * coating;
        let s = abs(p);
        let major = max(s.x,s.y);
        let minor = min(s.x,s.y);
        let fine = 1. - smoothstep(0.001, 0.001+width, minor);
        let tick = abs(fract(major*10.+0.5)-0.5) * 0.1;
        let marks = (1.-smoothstep(0.001,0.001+width,tick)) *
            (1.-smoothstep(0.016,0.016+width,minor)) * step(0.073,major);
        var line = max(marks, fine * smoothstep(0.014,0.028,r));
        line = max(line, (1.-smoothstep(0.008,0.008+width,minor))*smoothstep(0.54,0.62,major));
        if material.motion.w > -3. {
            line = (1. - smoothstep(0.003,0.003+width,abs(r-0.092))) * step(0.02,minor);
            line = max(line, fine * smoothstep(0.142,0.18,major) * (1.-smoothstep(0.49,0.51,major)));
        }
        let dot_reticle = 1. - smoothstep(0.005,0.005+width,r);
        let red = vec3<f32>(3.4,0.113,0.018);
        scene = mix(scene,select(vec3<f32>(0.003),red,material.motion.w > -3.),line);
        var image: FsOut;
        image.color = vec4<f32>(mix(scene,red,dot_reticle),1.);
        return image;
    }
    let layers = select(material.flags.y, 0u, painted);
    var base_s = vec4<f32>(1.);
    if (layers & 2u) != 0u { base_s = textureSample(base_tex, mat_sampler, uv); }
    let base = base_s * material.base_color;
    var alpha = base.a;
    let mode = select(material.flags.x, 0u, surface_label != 0.);
    if (mode == 1u) {
        // Alpha-to-coverage friendly: sharpen alpha around the cutoff.
        let cutoff = material.params.w;
        alpha = clamp((alpha - cutoff) / max(fwidth(base_s.a), 1e-4) + 0.5, 0.0, 1.0);
        if round(in.uv1.x) == 1. {
            alpha *= leaf_visibility(in);
        }
        if (alpha <= 0.0) { discard; }
    } else if (mode == 0u) {
        alpha = 1.0;
    }

    var em_s = vec3<f32>(1.);
    if (layers & 32u) != 0u { em_s = textureSample(emissive_tex, mat_sampler, uv).rgb; }

    // Baked light maps (field and attraction shaders BGS0/BGC0/NEC*): the
    // light is in the textures, so no dynamic lighting on top.
    if !painted && material.flags.z == 1u {
        // The maps hold gamma-space values and the source game multiplies in gamma
        // space: (base_g × L_g)^2.2 = base_lin × L_g^2.2. Bind them as linear textures.
        var baked = textureSample(bake_mul_tex, mat_sampler, in.uv1).rgb;
        if material.flags.w == 1u { baked += textureSample(bake_add_tex, mat_sampler, in.uv1).rgb; }
        let light = pow(baked, vec3<f32>(2.2));
        var baked_out: FsOut;
        let lit = base.rgb * light + material.emissive.rgb * em_s;
        baked_out.color = vec4<f32>(apply_fog(lit, in.world_pos, 0.0), alpha);
        return baked_out;
    }

    var n = normalize(in.normal);
    if (!front && in.uv1.x != 3.) { n = -n; }
    if (layers & 8u) != 0u {
        let nrm_s = textureSample(normal_tex, mat_sampler, uv).xyz;
        let tn = normalize((nrm_s * 2.0 - 1.0) * vec3<f32>(material.emissive.w, material.emissive.w, 1.0));
        n = perturb_normal(n, in.world_pos, in.uv, tn);
    }
    var mr_s = vec4<f32>(1.);
    var occ_s = 1.;
    if (layers & 4u) != 0u { mr_s = textureSample(mr_tex, mat_sampler, uv); }
    if (layers & 16u) != 0u && material.params.z != 0. { occ_s = textureSample(occ_tex, mat_sampler, uv).r; }

    let metallic = clamp(material.params.x * mr_s.b, 0.0, 1.0);
    var roughness = clamp(material.params.y * mr_s.g, 0.045, 1.0);
    var ao = mix(1.0, occ_s, material.params.z) * in.tint_ao.a;
    var albedo = base.rgb * in.tint_ao.rgb;
 if material.motion.x==0. && abs(in.uv1.x-13.)<.1 { // premultiplied brush pigment
   let f=clamp(in.uv1.y,0.,1.);
   albedo=base.rgb*(1.-f)+max(in.tint_ao.rgb-vec3<f32>(1.-f),vec3<f32>(0.));
 }
    // Layer broad strokes, compressed tufts and fine mineral grain in world units.
    // A character has authored material maps. World labels must never paint soil on moving joints.
    let tag = select(round(in.uv1.x), surface_label, surface_label > 0.);
    let label = select(tag, -1., skinned_body);
    let pixel = max(length(dpdx(in.world_pos)), length(dpdy(in.world_pos)));
    if !skinned_body && material.motion.x == 0. && label<20. && label!=15. && label!=7. && label!=1. && label!=13. && label!=3. {
        // Anchor grain to moving props.
        let coords = in.rest.xz + in.rest.y*vec2<f32>(0.62,0.84);
        let footprint = max(length(dpdx(coords)),length(dpdy(coords)));
        let fade=1.0-smoothstep(42.,172.,in.view_depth);
        let big=pos_noise(coords*0.68);
        let brush=pos_noise(coords*vec2<f32>(3.,5.)+big);
        let detail=1.-smoothstep(7.,42.,in.view_depth);
        let green=smoothstep(.002,.06,albedo.g-albedo.r)*smoothstep(.0,.065,albedo.g-albedo.b);
        var fine=0.;
        var grit=0.;
        if detail > 0. {
            fine=pos_noise(coords*27.)*band(27.*footprint);
            grit=pos_noise(coords*64.)*band(64.*footprint);
        }
 let earth=big*.21+brush*.25*fade+(fine*.33+grit*.31)*detail;
 albedo *= (1.+earth*(.44+green*1.14));
 if label==0. && n.y>.55 {
   let shade=pos_noise(coords*.127+brush*.15);
   albedo*=1.+shade*.24*green;
   if detail > 0. {
     let peb=pos_noise(coords*vec2<f32>(18.,29.)+big);
     albedo+=vec3<f32>(.049,.039,.025)*smoothstep(.32,.49,peb)*detail*band(29.*footprint);
     n=normalize(n+vec3<f32>(fine,.0,grit)*(.06+green*.21)*detail);
   }
 }
    }
    let uvw = in.world_pos;

// The additive lightmap binding can carry the packed detail map on unbaked meshes.
 let top=abs(n.y)>max(abs(n.x),abs(n.z));
 let side=abs(n.x)>abs(n.z);
 let planar=select(vec2<f32>(select(uvw.x,uvw.z,side),uvw.y),uvw.xz,top);
 let mineral=label==4. || label==13. && n.y<.81;
 let grass = select(0.,smoothstep(.002,.052,albedo.g-max(albedo.r,albedo.b))
                     * smoothstep(.68,.84,n.y),label==13.);
 let turf = grass > .01;
 let asphalt=label==14.;
 let timber=label==8. || label==9.;
 let frequency=select(select(.155,.286,asphalt),.072,mineral);
 let texcoord=planar*frequency*select(vec2<f32>(1.),vec2<f32>(.59,2.1),timber);
 let derivx=dpdx(texcoord);let derivy=dpdy(texcoord);
 // The land material stores a separate grass tile in its unused AO slot.
 let field = uvw.xz * .31;
 let field_dx = dpdx(field);
 let field_dy = dpdy(field);
 if turf {
     let field_tone = pos_noise(uvw.xz*.081);
     let tufts = pos_noise(uvw.xz*.63 + field_tone*.91);
     let grain = pos_noise(uvw.xz*2.45 + tufts) * band(pixel*3.);
     let turn = mat2x2<f32>(vec2<f32>(.92, 1.29),vec2<f32>(-1.29,.92));
     let tile = textureSampleGrad(occ_tex,mat_sampler,field + tufts*.031,field_dx,field_dy);
     let fine = textureSampleGrad(occ_tex,mat_sampler,turn*field,turn*field_dx,turn*field_dy);
     let layer = mix(tile,fine,.34+.38*tufts);
     let ridge = layer.rg-.5;
     let slope = vec3<f32>(ridge.x,0.,ridge.y)*.32;
     n = normalize(n + (slope - n*dot(slope,n))*grass);
     let warm = smoothstep(-.44,.42,field_tone*.85 + tufts*.5 + grain*.23);
     let tint = mix(vec3<f32>(.40,.68,1.16),vec3<f32>(.91,.91,.76),warm);
     let stems = (layer.b-.49)*1.27 + tufts*.28 + grain*.26;
     let straw = vec3<f32>(.27,.20,.068) * (1. + .49*warm);
     let meadow = mix(albedo*tint,straw,layer.a*.44) * (1.+stems);
     albedo = mix(albedo,meadow,grass);
     roughness = mix(roughness,.94,grass);
 }
 if grass<1. && !skinned_body && material.flags.w==1u && label<20. && label!=15. && label!=7. && label!=6. && label!=1. && label!=3. {
   let map=textureSampleGrad(bake_add_tex,mat_sampler,texcoord,derivx,derivy);
   let rot=mat2x2<f32>(vec2<f32>(2.86,1.98),vec2<f32>(-1.98,2.86));
   let detail=textureSampleGrad(bake_add_tex,mat_sampler,rot*texcoord,rot*derivx,rot*derivy);
   let grain=(map.b-.5)*.81+(detail.b-.5)*.5;
   let pits=map.a*detail.a;
   let strength=select(select(.32,.58,asphalt),select(.41,.72,mineral),label==13.||mineral)*(1.-grass);
   let slope=((map.rg-.5)*1.03+(detail.rg-.5)*.78)*strength;
   let bend=select(select(vec3<f32>(slope,0.),vec3<f32>(0.,slope.y,slope.x),side),vec3<f32>(slope.x,0.,slope.y),top);
   n=normalize(n+bend-n*dot(n,bend));
   ao*=mix(1.,pits,.35*(1.-grass)+.51*strength);
   albedo*=max(.34,(1.+grain*strength*1.14)*mix(1.,pits,strength*.46));
   roughness=clamp(roughness+(-.085+grain*.29)*(1.-grass),.59,.998);
   if asphalt{
    let pavement=pos_noise(uvw.xz*.32)+.33*grain;
    let wear=pos_noise(uvw.xz*1.47+pos_noise(uvw.xz*.68)*.83)+.39*grain;
    let crack=(1.-smoothstep(.004,.033,abs(wear)))*band(pixel*22.);
    albedo*=.92+.19*pavement-.52*crack*smoothstep(-.05,.26,pavement);
    albedo+=vec3<f32>(.074,.065,.048)*smoothstep(.24,.49,grain);
    albedo=mix(albedo,albedo*.4,step(.32,albedo.r)*smoothstep(.18,.42,grain));
   }
   if mineral {
       // Geological layers bend with the land, fading to the base colour at distance.
       let land = label==13.;
       let crag = label==4. && in.uv1.y>1.5;
       if land || crag {
           let drift=pos_noise(uvw.xz*.052+uvw.y*vec2<f32>(.013,-.007));
           let fold=pos_noise(uvw.xz*vec2<f32>(.211,.157)+uvw.y*.045+.46*drift+map.rg*.079);
           let bed=uvw.y*.152+dot(uvw.xz,vec2<f32>(.024,-.019))+drift*.89+fold*.31;
           let grain3=grain*band(pixel*1.8);
           let plane=fract(bed+grain3*.13);
           let edge=smoothstep(.0,.137,plane)*(1.-smoothstep(.81,1.,plane));
           let cleft=(1.-smoothstep(.009,.058,abs(fold+grain3*.071)))*band(pixel*1.6);
           let weathering=mix(.89,1.034,edge)+fold*.193+drift*.32+grain3*.29;
           let ledge=smoothstep(.49,.846,n.y+.25*grain3+.16*fold);
           let colour=mix(vec3<f32>(.097,.088,.106),vec3<f32>(.321,.268,.219),
                          clamp(.53+drift+.31*fold+.5*grain3,0.,1.));
           let clean=mix(colour,albedo,select(.53,.18+.67*ledge,land));
           let moss=smoothstep(.21,.62,drift+fold*.77+grain3*.58)*ledge;
           let snow=smoothstep(58.,84.,uvw.y+16.*fold+15.*drift)
                    * smoothstep(.29,.63,n.y+fold*.39+grain3*.54)
                    * (1.-smoothstep(260.,311.,uvw.z));
           albedo=mix(clean,clean*vec3<f32>(.61,.85,.38),moss*.86)*weathering*(1.-.26*cleft);
           albedo=mix(albedo,vec3<f32>(.68,.736,.764)*(.93+.17*grain3),snow*.93);
           roughness=mix(roughness,.93,snow);
       }
   }
 }
 let texel_span=max(length(dpdx(uv)),length(dpdy(uv)))*16.;
 if surface_label == 0. && label>=20. {
    let level=clamp(log2(max(texel_span*.76,1.)),0.,min(3.,f32(textureNumLevels(bake_add_tex)-1u)));
    let px=mix(block_pixel(uv,n,label,i32(level)),block_pixel(uv,n,label,i32(ceil(level))),fract(level));
    let flags=u32(round(in.uv1.y)) >> 8u;
    if (label==35. || (label>=50. && label<64.) || (flags & 2u)!=0u) && px.a<.42 {discard;}
    if label>=64. && (flags & 4u)!=0u && px.a<.5 && distance(uvw,frame.camera_pos.xyz)<38. {discard;}
    albedo=px.rgb;
    if label==25. || label==69. {albedo=mix(vec3<f32>(.045,.139,.017),px.rgb,px.a);}
    if label==27. {albedo=mix(vec3<f32>(.049,.135,.18),px.rgb,px.a);}
    if label==33. {albedo*=1.68;}
 }
 // Staggered roof courses in panel space, including sloping and rotated gables.
 if label==12. {
    let course = vec2<f32>(in.uv.y * 3.45, in.uv.x * 3.08);
    let st = vec2<f32>(course.x + floor(course.y)*.5, course.y);
    let cell = fract(st);
    let joint = min(min(cell.x,1.-cell.x),min(cell.y,1.-cell.y));
    let relief = sin(cell.x*6.28318);
    let fade = (1.-smoothstep(22.,82.,in.view_depth))*band(pixel*5.);
    let dust = pos_noise(planar * .69);
    let slate = .9+.23*pos_hash(floor(st))+.16*dust;
    albedo *= mix(.95+.22*dust, slate*(1.-.4*(1.-smoothstep(.01,.055,joint))*band(pixel*32.))*(.91+.15*cell.y),fade);
    let across = select(vec3<f32>(0.,0.,1.),vec3<f32>(1.,0.,0.),abs(n.x)<abs(n.z));
    n = normalize(n+across*(.16*relief*fade));
    roughness = clamp(.73+dust*.2,.45,.95);
 }
 if label==8. || label==9. {
   let pl=vec2<f32>(uvw.x+uvw.z,select(uvw.y,uvw.z,abs(n.y)>.6));
   let grain=pl.y*33.+.82*sin(pl.x*1.59)+pos_noise(pl*2.)*3.;
   let plank=fract(pl.y*3.25);
   let groove=mix(.952,smoothstep(.0,.048,min(plank,1.-plank)),band(pixel*46.));
   let grain2=pos_noise(vec2<f32>(pl.x*1.9,grain));
   albedo*=1.005+grain2*.238*band(pixel*33.)+.056*sin(grain)*band(pixel*5.3)+.17*(pos_hash(vec2<f32>(floor(pl.y*3.25),1.))-.5)*band(pixel*3.25);
   if label==9.{albedo*=.53+.47*groove;}
 }
    if label==1.0 || label==3.0 {
        albedo = plant_tint(in.rest, albedo);
    }else if label==2.0{
let warp=pos_noise(in.rest.xy*1.1)*.52+in.rest.y*.11;
 let w=in.rest.xz*7.7+warp;
 let grain=pos_noise(w)+pos_noise(w*3.)*.52;
 let fissure=smoothstep(.025,.128,abs(grain+.21*pos_noise(w*6.)));
 albedo*=(.73+.33*fissure)*(1.+grain*.61);
 n=normalize(n+vec3<f32>(pos_noise(w*2.),0.,pos_noise(w*3.))*.19);
}else if (label==4. && in.uv1.y<1.5) || (label==0. && distance(uvw.xz,vec2<f32>(514.,363.))<45. && uvw.y>22.) {
        let w=uvw.xz*0.7+uvw.y*vec2<f32>(0.15,0.68);
        let n=pos_noise(w);
        let vein=fract(uvw.y*1.42+n*0.65+uvw.x*0.14);
let chips=pos_noise(w*4.85)+pos_noise(w*16.5)*.41;
 albedo*=.89+n*.35+smoothstep(.02,.16,vein)*.17+chips*.36;
 albedo*=.84+.16*smoothstep(.014,.081,abs(pos_noise(w*1.6)+chips*.19));
 albedo=mix(albedo,albedo*vec3<f32>(.65,.91,.39),smoothstep(.27,.53,n+chips*.28));
    }
    // Stonework and panes on the city facades.
    if label==0. && distance(uvw.xz,vec2<f32>(514.,363.))<55. && uvw.y>22.{
 let warp=pos_noise(uvw.xz*.15)*1.62+pos_noise(uvw.xz*1.35+uvw.y*.107)*.38;
 let seam=fract((uvw.y+uvw.x*.19+warp)*.159);
 let terrace=smoothstep(.02,.115,seam);
 let ridge=pos_noise(uvw.xz*vec2<f32>(.69,.55)+uvw.y*.018);
 albedo*=vec3<f32>(1.,.98,.96)*(.7+.31*terrace+.39*ridge+.19*warp);
 albedo=mix(albedo,vec3<f32>(.097,.16,.031),smoothstep(.45,.82,n.y)*.68*(1.-smoothstep(66.,115.,uvw.y)));
}
if label==16. {
 let angle=planar.x*33.9;
 let fade=(1.-smoothstep(20.,88.,in.view_depth))*band(pixel*5.4);
 let rust=pos_noise(planar*vec2<f32>(2.,.57))+pos_noise(planar*5.)*.41;
 let joint=1.-smoothstep(.003,.022,abs(fract(planar.y*.647+rust*.014)-.5));
 let wave=sin(angle+rust*.45);
 n=normalize(n+select(vec3<f32>(1.,0.,0.),vec3<f32>(0.,0.,1.),side)*(.27*wave*fade));
 albedo*=1.+fade*(.135*wave-.31*joint)+rust*.127;
 albedo=mix(albedo,vec3<f32>(.138,.061,.035),smoothstep(.32,.68,rust+.28*joint)*.61);
 roughness=.73;
 }
 if label==17.{
 let st=planar*vec2<f32>(1.13,2.38);
 let q=st+vec2<f32>(.53*floor(st.y),0.)+pos_noise(planar*5.38)*.038;
 let cell=fract(q);let d=min(cell,1.-cell)*vec2<f32>(2.1,1.);
 let m=min(d.x,d.y);
 let dust=pos_noise(planar*vec2<f32>(.69,.195))+.21*pos_noise(planar*8.46);
 let fade=1.-smoothstep(34.,122.,in.view_depth);
 let tint=.77+.37*pos_hash(floor(q))+.17*dust;
 let bevel=(1.-smoothstep(.009,.094,m))*fade*band(pixel*22.);
 let groove=mix(.956,mix(.56,1.,smoothstep(.006,.069,m)),band(pixel*24.));
 albedo*=mix(.96+.17*dust,tint*groove,fade);
 n=normalize(n+vec3<f32>(.08,select(.24,-.24,cell.y>.5),.09)*bevel);
 ao*=1.-.25*bevel;
 }
 // Clay brick and weathered paving. Each face has its own tangent plane.
 if label==5. || label==19. {
    let brick = label==5.;
    let density = select(vec2<f32>(1.58,3.16),vec2<f32>(3.4,8.2),brick);
    let fracture = pos_noise(planar*16.8);
    let st = planar * density + fracture*.042;
    let grid = st + vec2<f32>(.5*floor(st.y),0.);
    let cell = fract(grid);
    let d = min(cell,1.-cell) * vec2<f32>(density.y/density.x,1.);
    let seam = min(d.x,d.y);
    let fade = (1.-smoothstep(16.,select(77.,43.,brick),in.view_depth))*band(pixel*density.y);
    let stain = pos_noise(planar*vec2<f32>(.93,.36)) + pos_noise(planar*3.1)*.34;
    let hue = pos_hash(floor(grid));
    let wear = .98 + .23*stain + .09*fracture;
    let tint = albedo * (.84+.31*hue) * vec3<f32>(.956+.086*hue,1.,1.05-.1*hue);
    let grout = mix(albedo,vec3<f32>(.18,.16,.135),.57)*select(.4,.96,brick);
    let edges = band(pixel*density.y*6.);
    let fill = mix(.91,smoothstep(.009,.058,seam),edges);
    albedo = mix(albedo,mix(grout,tint,fill),fade)*wear;
    let bevel = (1.-smoothstep(.014,.092,seam))*fade*edges;
    let tangent = select(vec3<f32>(1.,0.,0.),vec3<f32>(0.,0.,1.),side && !top);
    let up = select(vec3<f32>(0.,1.,0.),vec3<f32>(0.,0.,1.),top);
    let slope = select(tangent * sign(cell.x-.5),up*sign(cell.y-.5),d.y<d.x);
    n = normalize(n+slope*(.32*bevel));
    ao *= 1.-.27*bevel;
    roughness=clamp(roughness+.07*stain-.18*(1.-fill)*fade,.48,.96);
 }
    if label==6.0 {
        let viewer=normalize(frame.camera_pos.xyz-uvw);
        let normal=normalize(in.normal);
        let refl=reflect(-viewer,normal);
        if in.uv1.y > .99 && abs(normal.y)<.8 {
            let aspect = fract(in.uv1.y) * 8.;
            let storefront=in.uv1.y>=33.;
            let seed = fract((floor(in.uv1.y) - .5) / 32.);
            let window = clamp(in.uv, vec2<f32>(0.), vec2<f32>(1.));
            let sun = clamp(frame.env_params.z,0.,1.);
            let warm = max(smoothstep(.04,.44,albedo.r-albedo.b), smoothstep(.72,.93,seed));
            let drapes = window_light(window,vec2<f32>(aspect, seed+select(0.,2.,storefront)),normal,viewer,albedo,.88,in.view_depth,seed);
            let edge = min(window,1.-window) * vec2<f32>(aspect,1.);
            let border = min(edge.x,edge.y);
            let detail = 1.-smoothstep(27.,92.,in.view_depth);
            let lamp = mix(vec3<f32>(1.,.491,.17),vec3<f32>(.64,.806,1.),step(.82,fract(seed*9.)));
            let warmth = select(.064+.91*(1.-sun),.0,storefront)*warm;
            let glow = exp(-6.*dot(window-vec2<f32>(.45,.22),window-vec2<f32>(.45,.22)));
            let light = lamp*warmth*(.38+.53*glow);
            let mullion = min(abs(window.y-.255),select(abs(window.x-.5)*aspect,1.,storefront));
            let fw = min(.18, pixel*.23);
            let crossbar = (1.-smoothstep(.006-fw,.013+fw,mullion))*detail*band(pixel*9.);
            let grime = pos_noise(planar*vec2<f32>(7.1,1.3));
            let sky = textureSampleLevel(env_tex,env_sampler,equirect_uv(refl),1.6).rgb;
            let reflection = street_reflection(uvw,refl,sky,pixel);
            let glint = max(0.,dot(refl,normalize(frame.sun_dir.xyz)));
            let face = clamp(dot(viewer,normal),0.,1.);
            let coat = (.123 + .31 * pow(1.-face, 4.)) * (.91+.18*grime);
            let tint = sky_tint(1.-smoothstep(.13,.5,sun))*frame.sun_color.w;
            let shade = smoothstep(0.,.052,border);
            let reflected = reflection*tint*coat + frame.sun_color.rgb*pow(glint,275.)*.294;
            let pane = drapes*(.87+.43*sun) + albedo*(.049+.091*sun)
                     + light*(.89+grime*.19) + reflected;
            let steel = vec3<f32>(.018,.027,.037) * (.42+sun) + albedo*.12;
            let seal = smoothstep(.012-fw,.024+fw,border);
            let bevel = (1.-smoothstep(.001,.006,abs(border-.011))) * detail;
            let lit = mix(steel, pane*(.36+.64*shade),seal*(1.-.86*crossbar)) + bevel*.09*sun;
            var glass:FsOut;
            glass.color=vec4<f32>(apply_fog(lit,uvw,0.),select(1.,in.view_depth+2.,frame.light_info.w>0.));
            return glass;
        }
        let rim=pow(1.-abs(dot(viewer,normalize(in.normal))),3.);
        let steps=floor((uvw.x+uvw.z+refl.x*3.)*0.27);
        let skyline=pos_hash(vec2<f32>(steps,2.4))*0.49;
        let sky=smoothstep(skyline-0.01,skyline+0.02,refl.y);
        let baseglass=mix(vec3<f32>(0.024,0.047,0.072),vec3<f32>(0.24,0.38,0.52),sky);
        let dusk=1.-smoothstep(.48,.92,frame.env_params.z);
 let lamps=smoothstep(.04,.44,albedo.r-albedo.b);
 let blind=1.-.24*smoothstep(.82,.98,fract(uvw.y*5.91));
 let interior=vec3<f32>(1.23,.57,.17)*lamps*blind*(.24+1.06*dusk);
 let lit=baseglass*(.55+.7*rim)*(1.-.46*dusk)+albedo*.49+interior;
        var glass:FsOut;
        glass.color=vec4<f32>(apply_fog(lit,uvw,0.),select(1.,in.view_depth+2.,frame.light_info.w>0.));
        return glass;
    }
    if label==7.0 {
        let t=frame.camera_pos.w;
        // Slow thermal fronts underneath nearly stationary rafts of cold crust.
        let drift = vec2<f32>(.007, .013) * t;
        let layer = textureSampleGrad(bake_add_tex,mat_sampler,field*.167 + drift*.12,field_dx*.167,field_dy*.167);
        let rocklet = textureSampleGrad(bake_add_tex,mat_sampler,field*.67 + layer.b*.012,field_dx*.74,field_dy*.74);
        let flow = field*.74 + drift;
        let swirl = pos_noise(flow*.47+t*.013);
        let p = flow + vec2<f32>(swirl,swirl*.55);
        let cracks = pos_noise(p*1.37) + pos_noise(p*4.4)*.39 + pos_noise(p*9.7)*.144*band(pixel*3.);
        let ridges = layer.b-.48 + .38*(rocklet.b-.45);
        let crust = abs(cracks) + ridges*.114 - .084*(1.-layer.a);
        let width = clamp(pixel*.37,.006,.08);
        let core = 1.-smoothstep(.006-width,.041+width,crust);
        let molten = 1.-smoothstep(.012-width,.152+width,crust);
        let veins = (1.-layer.a)*(1.-smoothstep(.055,.31,crust))*band(pixel*5.);
        let basalt = vec3<f32>(.032,.022,.027)*(.94 + .81*ridges + .51*(rocklet.r-.5));
        let heat = basalt + vec3<f32>(1.76,.118,.004)*(molten*molten + .47*veins)
                + vec3<f32>(2.81,1.41,.088)*core*core*(1.+.43*swirl);
        var rock:FsOut;
        rock.color=vec4<f32>(apply_fog(heat,uvw,0.),1.);
        return rock;
    }
    if !painted && material.motion.z > 0.5 {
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
    if !painted && material.motion.w>0. {
        var lens_out:FsOut;
        let glass=coated_glass(in.world_pos,normalize(in.normal),in.uv1,v,albedo);
        lens_out.color=vec4<f32>(apply_fog(glass*mix(0.73,1.,ao),in.world_pos,0.),1.);
        return lens_out;
    }
    if !painted && material.toon_params.w>0. {
        var glass_out: FsOut;
        let glass=window_light(in.uv,in.uv1,normalize(in.normal),v,in.tint_ao.rgb,material.toon_params.w,
            in.view_depth,base_s.r);
        glass_out.color=vec4<f32>(apply_fog(glass*in.tint_ao.a,in.world_pos,0.),1.);
        return glass_out;
    }
    if label==13. && uvw.y<.86 {
        let height = uvw.y + .088*pos_noise(uvw.xz*1.61);
        let damp = 1.-smoothstep(.05,.82,height);
        var film = 0.;
        if height>-.48 && in.view_depth<89. {
            // The last two crests leave a darker, glossy film while the wave recedes.
            let t = frame.light_info.z;
            let now = ocean_height(uvw.xz,uvw.y,t);
            let old = max(ocean_height(uvw.xz,uvw.y,t-.64)-.029,
                          ocean_height(uvw.xz,uvw.y,t-1.28)-.119);
            let edge = max(now,old) + .038*pos_noise(uvw.xz*5.83);
            film = (1.-smoothstep(edge-.028,edge+.137,height))
                 * smoothstep(-.48,-.095,height)*(1.-smoothstep(39.,89.,in.view_depth));
            n = normalize(mix(n,normalize(in.normal),film*.68));
        }
        albedo *= mix(vec3<f32>(1.),vec3<f32>(.602,.634,.68),damp)*(1.-.341*film);
        roughness = mix(mix(roughness,.41,damp),.199,film);
    }
    // Fountain basin, UV in local metres. The jets land on the outer ring.
    if label==18. && in.uv1.y>0. && top {
        let st = in.uv;
        let time = frame.light_info.z;
        let radial = st/max(length(st),.001);
        let angle = round(atan2(st.y,st.x)*6./PI)*PI/6.;
        let delta = st-vec2<f32>(cos(angle),sin(angle))*3.19;
        let r = length(delta);
        let fall = 1.-smoothstep(.05,1.08,r);
        let wave = sin(29.*r-time*14.)*band(pixel*5.)*fall;
        let foam = (1.-smoothstep(.04,.52,r+.31*pos_noise(st*11.+time*2.7)))*band(pixel*6.);
        let drift = vec2<f32>(pos_noise(st*3.8+time*.8),pos_noise(st*4.6-.6*time));
        let flow = drift*.17+radial*(.038*sin(length(st)*17.-time*4.6))+wave*delta*.39;
        n = normalize(vec3<f32>(flow.x,1.,flow.y));
        albedo = mix(vec3<f32>(.023,.149,.165)*(.96+drift.x),vec3<f32>(.43,.72,.74),foam);
        roughness = .186+.17*foam;
    }
    var pool=0.;
    if frame.weather.w>0. && (label==13. || asphalt || label==12. || label==19.) {
        let slope=normalize(in.normal).y;
        let wet=rain_at(in.world_pos.xz)*smoothstep(.48,.96,slope);
        albedo*=1.-wet*select(.21,.39,asphalt||label==19.);
        roughness=mix(roughness,select(select(.39,.29,asphalt||label==19.),.59,turf),wet);
        if (asphalt || label==19.) && slope>.94 {
            let depth=pos_noise(uvw.xz*.49)+.39*pos_noise(uvw.xz*1.41)+.13*pos_noise(uvw.xz*5.6);
            pool=wet*smoothstep(.94,.998,slope)*smoothstep(.059,.206,depth+.33*(wet-1.));
            let detail=band(pixel*39.)*pool;
            var ripple=vec2<f32>(0.);
            if detail>.001 {
                let t=frame.light_info.z;
                ripple=(droplet(uvw.xz*1.74,t)+droplet(uvw.zx*2.47+18.2,t*1.27).yx)*.17*detail;
            }
            n=normalize(mix(n,vec3<f32>(0.,1.,0.),.92*pool)+vec3<f32>(ripple.x,0.,ripple.y));
            roughness=mix(roughness,.203,pool);
            albedo*=1.-.26*pool;
        }
    }
    let nov = max(dot(n, v), 1e-4);
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let diffuse_color = albedo * (1.0 - metallic);
    let a = roughness * roughness;

    if !painted && material.toon_params.z > 0.5 {
        // Bands follow the smooth mesh normal: normal-map seams would become hard lines.
        let geo = normalize(in.normal) * select(-1.0, 1.0, front);
        var direct = frame.sun_color.rgb * toon_band(dot(geo, frame.sun_dir.xyz))
            * shadow_factor(in.world_pos, geo, in.view_depth);
        direct += beam_light(in.world_pos, geo);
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
    var color = diffuse_color * beam_light(in.world_pos, n) / PI;
    let geo_n = normalize(in.normal) * select(-1.0, 1.0, front || label == 3.);
    let foliage = mode == 1u && (layers & 1u) != 0u;
    if (foliage) {
        // Thin leaves: light arriving at the back side is transmitted (warm, albedo tinted).
        let back = clamp(dot(-geo_n, l), 0.0, 1.0);
        if (back > 0.0) {
            let sh_back = shadow_factor(in.world_pos, -geo_n, in.view_depth);
            color += albedo * albedo * frame.sun_color.rgb * back * sh_back * (0.9 / PI);
        }
    }
    var sky_open=0.;
    if nol > 0. { sky_open = shadow_factor(in.world_pos, geo_n, in.view_depth); }
    if sky_open > 0. {
        let h = normalize(v + l);
        let noh = clamp(dot(n, h), 0.0, 1.0);
        let voh = clamp(dot(v, h), 0.0, 1.0);
        let f = f_schlick(f0, voh);
        let spec = d_ggx(noh, a) * v_smith_ggx_correlated(nov, nol, a) * f;
        let diff = diffuse_color * (vec3<f32>(1.0) - f) / PI;
        color += (diff + spec) * frame.sun_color.rgb * nol * sky_open * sun_transmission(uvw);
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
    if pool>0. {
        var cloud=mix(vec3<f32>(.82,.934,1.14),vec3<f32>(.29,.35,.43),smoothstep(.06,.89,r.y));
        if frame.lightning.w > 0. { cloud += lit_cloud(r,.5)*smoothstep(0.,.16,r.y); }
        let overcast=street_reflection(uvw,r,cloud,pixel);
        let local=(.63+.37*sky_open)*mix(1.,.48,smoothstep(12.,53.,in.view_depth));
        prefiltered=mix(prefiltered,overcast,pool*.91)*mix(1.,local,pool);
    }
    // Horizon occlusion: reflections pointing into the surface are blocked.
    let horizon = clamp(1.0 + dot(r, normalize(in.normal)), 0.0, 1.0);
    prefiltered *= horizon * horizon;
    let spec_occ = clamp(pow(nov + ao, exp2(-16.0 * a - 1.0)) - 1.0 + ao, 0.0, 1.0);
    let env_spec = prefiltered * env_brdf_approx(f0, roughness, nov) * spec_occ * mix(1.,.51,smoothstep(.45,.87,roughness));
    let bluehour=1.-smoothstep(.13,.5,frame.env_params.z);
    let tint = sky_tint(bluehour);
 color += (diffuse_color * irradiance * ao + env_spec) * ibl*tint;
    color+=prefiltered*pool*ao*ibl*(.094+.27*pow(1.-clamp(nov,0.,1.),4.));
    if skinned_body {
        // Broad sky and ground bounce keeps faces readable in backlight. Match the local sky at night.
        let shade=1.-smoothstep(.0,.61,nol)*sky_open;
        let sky=smoothstep(-.46,.66,geo_n.y);
        let fill=mix(vec3<f32>(.146,.109,.074),vec3<f32>(.177,.195,.222),sky);
        let velvet=pow(1.-clamp(nov,0.,1.),3.)*sky*roughness;
        color+=(diffuse_color*fill*shade+velvet*(.021+.38*albedo))*ibl*ao*tint;
    }

    if label==1.0 || label==3.0 {
        color += albedo * plant_glow(v, in.uv1.y) * tint * frame.sun_color.w;
    }
if label==28. { color+=albedo*1.4; }
 if label>=64. {
    // The supplied region carries separate sky and block light levels.
    let values=u32(round(in.uv1.y));
    let sky=f32((values>>4u)&15u)/15.;
    let lamp=f32(values&15u)/15.;
    color*=mix(vec3<f32>(1.),vec3<f32>(.57,.48,.21),bluehour)*(.32+.68*sky);
    color+=albedo*vec3<f32>(1.,.9,.75)*.83*pow(lamp,3.8);
    if (values&256u)!=0u {color+=albedo*1.15;}
 }
 if label==10. { color+=albedo*(1.88); }
 if label==11. { color+=albedo*(.6+.08*band(pixel*2.2)*sin(2.5*frame.camera_pos.w+uvw.x*4.+uvw.y*13.)); }
    let air=1.-exp(-in.view_depth*0.00172);
    color=mix(color,color*vec3<f32>(0.69,0.8,1.15)+vec3<f32>(0.034,0.084,0.138),air*0.57*frame.env_params.z);
    if label==15. {color+=albedo*frame.env_params.z*(.21+.26*pow(1.-clamp(dot(n,v),0.,1.),2.));}
 color += material.emissive.rgb * em_s;
    if in.rim != 0u {
        let srgb = vec3<f32>(unpack4x8unorm(in.rim).bgr);
        let edge = pow(1. - abs(clamp(dot(n,v), -1., 1.)), 2.);
        let wave = .5 + .5 * sin(in.world_pos.y * 12. - frame.light_info.z * 3.);
        color += srgb * srgb * (.19 + .18 * wave + 2.67 * edge);
    }
    if surface_label == 0. && in.dissolve.x > 0. {
        let phase = in.dissolve.x;
        let cell = floor(in.world_pos * 21.);
        let noise = fract(sin(dot(cell, vec3<f32>(2.03, 5.13, 9.77))) * 351.63);
        let height = in.dissolve.y + 0.23 * noise - 2.23 * phase;
        if height < 0. { discard; }
        let band = 1. - smoothstep(0., 0.22, height);
        let rim = pow(1. - clamp(dot(n,v), 0., 1.), 2.);
        let scan = pow(0.5 + 0.5 * cos(in.dissolve.y * 131. - phase * 24.), 6.);
        let tint = vec3<f32>(0.02, 0.73, 1.74) * (0.46 + rim * 2.3 + noise * 0.35 + scan * 0.62);
        color = mix(color, tint, smoothstep(0.,0.14,phase)*0.92) + band * vec3<f32>(0.62, 5., 7.);
    }
    let fogged=apply_fog(color, in.world_pos, 0.0);
    color=mix(color,fogged,select(1.,1.-.72*bluehour,label>=64.));

    var out: FsOut;
    let range=select(alpha,in.view_depth+2.,frame.light_info.w>0. && (mode==0u || (mode==1u && alpha>=.99)));
 out.color = vec4<f32>(color, range);
    return out;
}
