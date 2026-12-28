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
    @location(5) @interpolate(flat) surface: f32,
    @location(6) @interpolate(flat) age: f32,
    @location(7) @interpolate(flat) ground: f32,
};

@vertex
fn vs_particle(@builtin(vertex_index) vi: u32, p: PIn) -> POut {
    var corners = array<vec2<f32>, 6>(vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0));
    let c = corners[vi];
    let kind = u32(p.kind + 0.5);
    let cam_right = vec3<f32>(frame.view[0][0], frame.view[1][0], frame.view[2][0]);
    let cam_up = vec3<f32>(frame.view[0][1], frame.view[1][1], frame.view[2][1]);
    var world: vec3<f32>;
    if (kind == 4u) {
        // A true cylindrical shell in world space, one sector per particle.
        let angle=p.params.y+c.x*p.params.w;
        world=p.pos+vec3<f32>(cos(angle)*p.size,(c.y+.5+.5)*p.params.x*.5,sin(angle)*p.size);
    } else if kind == 11u {
        // Finite beam, facing the viewer, with the full depth of the world
        // from the palm to the actual point of contact.
        let edge = cross(p.dir, frame.camera_pos.xyz - p.pos);
        let side = select(cam_right, edge * inverseSqrt(max(1e-8, dot(edge,edge))), dot(edge,edge)>1e-8);
        world = p.pos + p.dir * ((c.x+1.)*.5*p.params.x) + side * (p.size*c.y);
    } else if kind == 10u {
        let side = cross(p.dir, frame.camera_pos.xyz - p.pos);
        let t = (c.x + 1.) * .5 * p.params.x;
        let radius = .18 + t * p.size;
        world = p.pos + p.dir * t + side * inverseSqrt(max(1e-8, dot(side, side))) * c.y * radius;
    } else if (kind == 2u) {
        // Streak along `dir`, facing the camera.
        let axis = normalize(p.dir);
        let to_cam = normalize(frame.camera_pos.xyz - p.pos);
        let side = normalize(cross(axis, to_cam));
        world = p.pos + axis * c.x * p.params.x * 0.5 + side * c.y * p.size;
    } else if (kind == 3u || kind == 7u) {
        // Decal lying on the surface with normal `dir`.
        let n = normalize(p.dir);
        let t = normalize(select(cross(n, vec3<f32>(0.0, 1.0, 0.0)), cross(n, vec3<f32>(1.0, 0.0, 0.0)), abs(n.y) > 0.9));
        let b = cross(n, t);
        world = p.pos + n * 0.01 + (t * c.x + b * c.y) * p.size;
    } else {
        let r = p.params.y;
        let height = c.y * select(1., p.params.x, kind == 6u);
        let rc = vec2<f32>(c.x * cos(r) - height * sin(r), c.x * sin(r) + height * cos(r));
        world = p.pos + (cam_right * rc.x + cam_up * rc.y) * p.size;
    }
    var o: POut;
    o.clip = frame.view_proj * vec4<f32>(world, 1.0);
    o.uv = c;
    if kind==4u {
        let angle=p.params.y+c.x*p.params.w;
        let edge=dot(normalize(frame.camera_pos.xyz-world),vec3<f32>(cos(angle),0.,sin(angle)));
        o.uv=vec2<f32>(angle,c.y*.5+.5);
        o.seed=edge;
    }
    o.color = p.color;
    o.kind = p.kind;
    o.surface = p.params.x;
    o.age = p.params.w;
    o.ground = p.dir.y;
    if kind!=4u {o.seed = p.params.z;}
    if kind == 10u {
        // Interpolate distances before normalising across the taper to avoid a diagonal seam.
        let t = (c.x + 1.) * .5 * p.params.x;
        o.uv = vec2<f32>(t, c.y * (.18 + t * p.size));
        o.seed = p.size;
    }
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
    if kind == 11u {
        let m = (in.uv.x+1.)*.5*in.surface;
        let x = in.uv.y;
        let arc = in.age * 14. - m * 2.85;
        let helix = sin(arc)*.48;
        let beat = sin(m*5.7 - in.age*25.);
        let a = x + helix;
        let b = x - helix;
        let edge = exp(-345.*a*a) + exp(-245.*b*b);
        let spill = exp(-5.8*x*x);
        let core = exp(-(54.+7.*beat)*x*x);
        let color = vec3<f32>(2.7,4.2,4.6)*core +
            in.color.rgb * (spill*(.67+.12*beat) + edge*.98) +
            vec3<f32>(.58,.18,1.) * edge * (.4+.31*cos(arc));
        let flare = smoothstep(0., .17, m) * (1. - smoothstep(.85, 1., abs(x)));
        return vec4<f32>(color*in.color.a*flare,1.);
    }
    if kind == 10u {
        let t = in.uv.x;
        let x = abs(in.uv.y) / (.18 + t * in.seed);
        let scatter = (1. - smoothstep(.3, 1., x)) * (1. - .46*x*x);
        let falloff = (1. - smoothstep(.78, 1., t / in.surface)) / (1. + .023*t);
        return vec4<f32>(in.color.rgb * (in.color.a * scatter * falloff), 1.);
    }
    if kind == 9u {
        let glow = (.26*exp(-5.*r*r)+.83*exp(-46.*r*r))*in.color.a;
        return vec4<f32>(in.color.rgb*glow,1.);
    }
    if kind == 8u {
        // Roll each lobe outwards. Keep the same noise field as the fuel cools into soot.
        if r > 1. {discard;}
        let t = in.age;
        let warp = vec2<f32>(in.seed, -in.seed*.71);
        let drift = vec2<f32>(.21, -.92)*t;
        let p = in.uv*(2.9+1.35*t)+warp+drift;
        let q = p + vec2<f32>(vnoise(p), vnoise(p+15.71))*.86;
        let rot = mat2x2<f32>(1.68,1.32,-1.32,1.68);
        let d = rot*q+drift;
        let detail = rot*d;
        let billow = .46*vnoise(q) + .28*vnoise(d) + .16*vnoise(detail)
                   + .074*vnoise(rot*detail) + .03*vnoise(rot*rot*detail);
        let density = 1.37*(billow-.5)+.68-r;
        let a = smoothstep(-.14,.21,density)*(1.-smoothstep(.77,1.,r));
        let fire = max(0., in.surface + .98*(billow-.5) + .17 - .41*r);
        let hot = smoothstep(.25,1.15,fire);
        let emission = vec3<f32>(6.6*hot*hot, 4.55*pow(hot,3.4), 1.61*pow(hot,7.));
        let sky = sh_irradiance(vec3<f32>(0.,1.,0.))*frame.sun_color.w;
        let sun = frame.sun_color.rgb * (.045+.14*billow);
        let ash = in.color.rgb*(sky+sun)*(.16+.9*billow*billow+.32*smoothstep(.54,.93,r));
        let col = ash + emission + vec3<f32>(.64,.10,.009)*in.surface*in.surface;
        return vec4<f32>(apply_fog(col, in.world, 0.), in.color.a*a*smoothstep(-.1,.35,in.world.y-in.ground));
    }
    if kind==4u {
        let y=clamp(in.uv.y,0.,1.);
        let facing=abs(in.seed);
        let rim=pow(1.-facing,3.8);
        let wave=sin(in.uv.x*14.+frame.camera_pos.w*1.35);
        let focus=pow(.5+.5*wave,12.);
        let fade=pow(1.-y,1.3);
        let scan=fract(frame.camera_pos.w*.38);
        let line=exp(-165.*abs(y-scan))*sin(PI*scan);
        let energy=(.054+.40*rim+.046*focus+.37*exp(-y*10.)+.105*line)*fade;
        return vec4<f32>(in.color.rgb*energy*in.color.a,1.);
    } else if kind==5u {
        let d=abs(in.uv.x)+abs(in.uv.y);
        let energy=.73*(1.-smoothstep(.06,.41,d))+.28*exp(-r*r*5.);
        return vec4<f32>(in.color.rgb*energy*in.color.a,1.);
    } else if (kind == 0u) {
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
    if kind == 7u {
        // Thin radial fissures and a chipped centre. One decal grows with each hit.
        let grain = vnoise(in.uv*18. + in.seed);
        let shear = vnoise(in.uv*6.+in.seed) - .5;
        let angle = atan2(in.uv.y,in.uv.x) + in.seed;
        // Splits follow the boards. Glass has thin reflective spokes between chipped rings.
        if in.surface == 2. {
            let u = in.uv.x;
            let v = abs(in.uv.y + shear*.14 + grain*.037);
            let edge = (1.-smoothstep(.005,.037,v)) * (1.-smoothstep(.36,.98,abs(u)));
            let split = (1.-smoothstep(.004,.023,abs(v-.116*abs(u)))) * (1.-smoothstep(.22,.72,abs(u)));
            let hole = 1.-smoothstep(.085,.175,r + grain*.08);
            return vec4<f32>(mix(in.color.rgb,vec3<f32>(.35,.17,.054),split), in.color.a*max(hole,max(edge,split)));
        }
        if in.surface == 3. {
            let spoke = abs(sin(6.*angle + .82*shear))*r;
            let ring = abs(fract(4.2*r + shear*.72 + .24*sin(5.*angle)) - .5);
            let lines = max(1.-smoothstep(.005,.022,spoke), (1.-smoothstep(.013,.083,ring))*grain);
            let glass = max(lines, 1.-smoothstep(.03,.13,r+grain*.042));
            return vec4<f32>(in.color.rgb, in.color.a*glass*(1.-smoothstep(.38,1.,r+shear*.55)));
        }
        let a = angle + shear*.53 + grain*.14;
        let line = abs(sin(a * 5.)) * r;
        let crack = (1.-smoothstep(.007,.039,line)) * (1.-smoothstep(.18,.92,r+shear*.54));
        let core = 1.-smoothstep(.071,.23,r*.94+grain*.081);
        let grit = 1.-smoothstep(.09,.36,r+shear*.21);
        return vec4<f32>(mix(in.color.rgb,vec3<f32>(.56,.41,.29),grit*(1.-core)*grain),
                         in.color.a*max(max(core,crack),grit*grain));
    }
    if kind == 6u {
        let rim = smoothstep(.34, .84, r);
        let highlight = exp(-18. * dot(in.uv - vec2<f32>(-.28,.39), in.uv - vec2<f32>(-.28,.39)));
        let env = max(vec3<f32>(.045), sh_irradiance(vec3<f32>(0.,1.,0.)) * frame.sun_color.w);
        let tint = in.color.rgb * env * (.47 + rim*.76) + frame.sun_color.rgb * (.037 + .57 * highlight);
        return vec4<f32>(tint, in.color.a * (.27+.61*rim+.58*highlight) * (1.-smoothstep(.61,1.,r)));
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
