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
    fog_color: vec4<f32>,       // rgb; w: density, or negative for distance fog
    fog_params: vec4<f32>,      // x: height falloff, y: base height, z: max opacity, w: sun scatter
    env_params: vec4<f32>,      // x: env mip count, y: env texel angle, z: sky intensity, w: exposure
    screen: vec4<f32>,          // w, h, 1/w, 1/h
    sh: array<vec4<f32>, 9>,    // irradiance / PI
    light_info: vec4<f32>,      // lights, reflections, ocean time, scene refraction
    lights: array<vec4<f32>, 32>, // per light: (position, range), (colour * intensity, 0)
    wake: array<vec4<f32>, 12>, // xz, elapsed seconds, displacement
    vessels: array<vec4<f32>, 2>, // hull centre xz and horizontal velocity in m/s
    follow: vec4<f32>, // character screen UV, depth, active
    weather: vec4<f32>, // safe centre XZ, radius, rain
    surge: vec4<f32>, // crest, immersion, dry storm exposure or wave clock, flood flag
    lightning: vec4<f32>, // XZ direction, elapsed seconds, illumination
    facades: array<vec4<f32>,32>, // 16 min / max pairs for local reflections
    beams: array<vec4<f32>,12>, // origin/range, axis/spread, colour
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

fn pos_hash(st:vec2<f32>)->f32{
    let h=fract(vec3<f32>(st.xyx)*0.1031);
    let p=h+dot(h,h.yzx+33.33);
    return fract((p.x+p.y)*p.z);
}
fn pos_noise(st:vec2<f32>)->f32{
    let i=floor(st);let u=smoothstep(vec2<f32>(0.),vec2<f32>(1.),fract(st));
    return mix(mix(pos_hash(i),pos_hash(i+vec2<f32>(1.,0.)),u.x),mix(pos_hash(i+vec2<f32>(0.,1.)),pos_hash(i+vec2<f32>(1.,1.)),u.x),u.y)-0.5;
}
fn rain_at(xz:vec2<f32>) -> f32 {
    if frame.weather.w <= 0. || frame.weather.z <= 0. { return frame.weather.w; }
    return frame.weather.w * smoothstep(0.,1.6,length(xz-frame.weather.xy)-frame.weather.z);
}

// Intersect a finite sight line with the storm, so buildings and live optics
// occlude the wall at precisely the same radius as the simulation.
fn storm(color:vec3<f32>, point:vec3<f32>)->vec3<f32>{
    let radius=frame.weather.z;
    if radius<=0. {return color;}
    let cam=frame.camera_pos.xyz;
    if frame.surge.w>0. {
        let dive=frame.surge.y;
        if dive<=0. { return color; }
        let d=point-cam;
        let range=length(d);
        let depth=clamp((frame.surge.x-point.y)*.015,0.,1.);
        let beam=clamp(.56+.44*d.y/max(.002,range),0.,1.);
        let light=vec3<f32>(.016,.35,.52)*beam*beam;
        let deep=vec3<f32>(.003,.056,.161)+light*(1.-depth*.37);
        let absorption=exp(-vec3<f32>(.185,.068,.052)*range);
        var caustic=0.;
        if range<28. {
            let uv=point.xz*.23+point.y*vec2<f32>(.19,.086);
            let phase=frame.surge.z;
            let band=pos_noise(uv+phase*vec2<f32>(.43,.59)+pos_noise(uv*2.4-phase*.19));
            caustic=(1.-smoothstep(0.,.066,abs(band)))*(1.-smoothstep(4.,28.,range));
        }
        return mix(color, mix(deep,color*(1.+.31*caustic),absorption),dive);
    }
    let offset=cam.xz-frame.weather.xy;
    let gap=length(offset)-radius;
    let edge=length(point.xz-frame.weather.xy)-radius;
    // A segment wholly inside the safe circle cannot cross the storm wall.
    if gap <= 0. && edge <= -1.3 {return color;}
    let d=point-cam;
    let a=max(dot(d.xz,d.xz),.00001);
    let b=dot(offset,d.xz);
    let height=dot(offset,offset)-radius*radius;
    let disc=b*b-height*a;
    let outside=frame.surge.z;
    let rim=1.-smoothstep(0.,1.3,abs(edge));
    let base=mix(color, color*vec3<f32>(.70,.52,1.04)+vec3<f32>(.077,.025,.163),outside*.76)
        +vec3<f32>(.044,.206,.46)*rim;
    if disc<=0. {return base;}
    let crossing=(-b+select(sqrt(disc),-sqrt(disc),height>0.))/a;
    if crossing<0. || crossing>1. {return base;}
    let p=cam+d*crossing;
    let near=1.-smoothstep(115.,480.,length(p-cam));
    let age=frame.light_info.z;
    // Two world projections avoid a seam at the poles or the back of the cylinder.
    let uv=p.xz*.014+vec2<f32>(.008,-.006)*(p.y-age*3.1);
    let fog=pos_noise(uv+vec2<f32>(age*.034,0.));
    let bank=pos_noise(uv*2.52+fog*.81+vec2<f32>(p.y*.018-age*.086,age*.024));
    let veil=clamp(.47+.74*fog+.68*bank,0.,1.);
    let fade=1.-smoothstep(76.,284.,p.y-82.*fog-45.*bank);
    // Fade the intersection at either end of the ray to avoid a full-frame flash.
    let blend=smoothstep(0.,3.8,abs(gap))*smoothstep(0.,1.4,(1.-crossing)*sqrt(a));
    var charge=0.;
    if near>0. {
        let curl=pos_noise(p.zx*.057+vec2<f32>(1.,-.63)*(p.y*.061-age*.22)+bank);
        let streak=pos_noise(p.xz*.23+curl*vec2<f32>(.59,-.57)+p.y*.023-age*.053);
        charge=near*smoothstep(.14,.56,streak+curl*.52)*(.25+.75*veil);
    }
    let plasma=mix(vec3<f32>(.26,.045,.64),vec3<f32>(.051,.55,1.35),veil);
    let wall=base*.56+plasma*(.46+.11*veil)+vec3<f32>(.36,.91,1.83)*(charge*.68+.28*rim);
    return mix(base,wall,fade*(.28+.57*near)*blend);
}

fn daylight() -> f32 {
    // The lobby and portrait studios use separate lighting presets above 4.
    return select(smoothstep(.52, .98, frame.env_params.z), 0., frame.env_params.z > 4.);
}

// Linear distance fog or exponential height fog along the camera ray.
fn apply_fog(color: vec3<f32>, world_pos: vec3<f32>, dist_override: f32) -> vec3<f32> {
    let density = frame.fog_color.w;
    if (density == 0.0) { return storm(color,world_pos); }
    let cam = frame.camera_pos.xyz;
    let to_p = world_pos - cam;
    var dist = length(to_p);
    if (dist_override > 0.0) { dist = dist_override; }
    if (density < 0.0) {
        let ramp = clamp((dist - frame.fog_params.x) * frame.fog_params.y, 0., 1.);
        return storm(mix(color, frame.fog_color.rgb, ramp * frame.fog_params.z), world_pos);
    }
    let dir = to_p / max(length(to_p), 1e-4);
    let falloff = frame.fog_params.x;
    let h0 = cam.y - frame.fog_params.y;
    let dy = dir.y * dist * falloff;
    var height_term = 1.0;
    if (abs(dy) > 1e-3) { height_term = (1.0 - exp(-dy)) / dy; }
    let optical = density * dist * exp(-falloff * h0) * height_term;
    let f = min(1.0 - exp(-optical), frame.fog_params.z);
    let sun_amt = pow(max(dot(dir, frame.sun_dir.xyz), 0.0), 12.0) * frame.fog_params.w;
    var fc = frame.fog_color.rgb + frame.sun_color.rgb * (sun_amt / PI);
    let day = daylight();
    if day > 0. {
        let backlight = max(0.,dot(dir,frame.sun_dir.xyz));
        fc += vec3<f32>(1.73,.65,.13) * pow(backlight, 4.) * day * (1.-frame.weather.w);
    }
    return storm(mix(color, fc, f),world_pos);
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
