// Short-range screen-space ambient obscurance. Infinite reverse Z, camera
// coordinates face -Z. The second pass is a bilateral upscale in linear depth.
@group(0) @binding(7) var scene_depth: texture_depth_multisampled_2d;
@group(0) @binding(8) var<uniform> camera: vec4<f32>; // inv proj x,y, near, intensity
@group(0) @binding(9) var raw: texture_2d<f32>;

@vertex
fn vs_main(@builtin(vertex_index) id: u32) -> @builtin(position) vec4<f32> {
    let v = vec2<f32>(f32((id << 1u) & 2u), f32(id & 2u));
    return vec4<f32>(v * 2.0 - 1.0, 0.0, 1.0);
}

fn linear_depth(p: vec2<i32>) -> f32 {
    return min(1000., camera.z / max(0.000001, textureLoad(scene_depth, p, 0)));
}

fn reconstruct(p: vec2<i32>, dims: vec2<i32>) -> vec3<f32> {
    let clamped = clamp(p, vec2<i32>(0), dims - 1);
    let uv = (vec2<f32>(clamped) + 0.5) / vec2<f32>(dims);
    let ray = (uv * vec2<f32>(2., -2.) + vec2<f32>(-1., 1.)) * camera.xy;
    return vec3<f32>(ray,-1.) * linear_depth(clamped);
}

fn direction(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
    let da = p - a;
    let db = b - p;
    return select(db, da, dot(da, da) < dot(db, db));
}

fn shafts_enabled() -> bool {
    return camera.w > 1. && frame.env_params.z > .24 && frame.env_params.z <= 1.
        && frame.camera_pos.y < 120. && frame.weather.w < .91 && frame.fog_color.w > 0.;
}

// Integrate only the visible part of the camera ray, in the two closest sun cascades.
fn shafts(p: vec3<f32>, noise: f32) -> f32 {
    let stop = min(-p.z, min(61.,frame.cascade_splits.y*.98));
    if !shafts_enabled() || stop < .9 { return 0.; }
    let dir = (vec4<f32>(p / -p.z,0.) * frame.view).xyz;
    let cosine = dot(normalize(dir),frame.sun_dir.xyz);
    if cosine < .32 { return 0.; }
    let step = stop/16.;
    var lit = 0.;
    for (var k=0; k<16; k++) {
        let d = (f32(k)+noise)*step;
        let cascade = select(0u,1u,d>frame.cascade_splits.x);
        let point = frame.camera_pos.xyz + d * dir;
        let proj = frame.cascade_vp[cascade] * vec4<f32>(point,1.);
        let uv = proj.xy*vec2<f32>(.5,-.5)+.5;
        lit += textureSampleCompareLevel(shadow_map,shadow_sampler,uv,i32(cascade),proj.z-.0001);
    }
    let phase = pow(cosine,5.) + .55*pow(cosine,23.);
    let air = (1.-smoothstep(32.,120.,frame.camera_pos.y)) * smoothstep(.24,.51,frame.env_params.z);
    return lit*step*phase*air*frame.sun_dir.w*.00034*(1.-smoothstep(.1,.91,frame.weather.w));
}

@fragment
fn gather(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(scene_depth));
    let coord = min(vec2<i32>(frag.xy)*2, dims-1);
    let p = reconstruct(coord,dims);
    let z = -p.z;
    let noise = interleaved_gradient_noise(frag.xy);
    let light = shafts(p, noise);
    if z > 52. { return vec4<f32>(0.,z,light,0.); }

    let x = vec2<i32>(1,0);
    let y = vec2<i32>(0,1);
    let dx = direction(p,reconstruct(coord-x,dims),reconstruct(coord+x,dims));
    let dy = direction(p,reconstruct(coord-y,dims),reconstruct(coord+y,dims));
    let n2 = cross(dy,dx);
    let n = n2 * inverseSqrt(max(1.e-18,dot(n2,n2)));
    let m_per_pixel = 2.*z*camera.y / f32(dims.y);

    let radius = 0.72;
    let scale = min(105.,radius / max(m_per_pixel,0.00001));
    // Screen-stable interleaved gradient noise. No temporal jitter required.
    let theta = 6.2831853 * noise;
    var dir = vec2<f32>(cos(theta),sin(theta));
    let spiral = mat2x2<f32>(vec2<f32>(-0.73737,0.67549),vec2<f32>(-0.67549,-0.73737));
    var total = 0.;
    let bias = max(0.0014,0.122*m_per_pixel);
    for (var k = 0; k < 18; k++) {
        let f = (f32(k)+0.4+noise*0.49)/18.;
        let dist = 1.57 + scale * f * f;
        let tap = coord + vec2<i32>(round(dir*dist));
        let v = reconstruct(tap,dims)-p;
        let d2 = dot(v,v);
        let occ = max(0.,(dot(n,v)-bias)*inverseSqrt(d2+0.00001)-0.055);
        let weight = max(0.,1.-d2/(radius*radius));
        total += occ * weight*weight;
        dir = spiral * dir;
    }
    let fade = 1.-smoothstep(27.,52.,z);
    return vec4<f32>(min(0.78, (3.4/18.) * total)*fade,z,light,0.);
}

@fragment
fn apply(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let z = linear_depth(vec2<i32>(frag.xy));
    if z > 52. && !shafts_enabled() {return vec4<f32>(0.);}
    let h = (frag.xy-0.5)*0.5;
    let center = vec2<i32>(floor(h));
    let limit = vec2<i32>(textureDimensions(raw))-1;
    let threshold = 1./(0.049+z*0.018);
    var total=vec2<f32>(0.);
    var sum=0.01;
    for (var y=-1; y<=1; y++) {
        for (var x=-1; x<=1; x++) {
            let at = clamp(center + vec2<i32>(x,y),vec2<i32>(0),limit);
            let d = vec2<f32>(at)-h;
            let sample = textureLoad(raw,at,0).rgb;
            let dz = (sample.y-z)*threshold;
            let weight = exp2(-dot(d,d)*0.98-dz*dz*1.9);
            total += weight*sample.xz;
            sum += weight;
        }
    }
    let a = clamp(camera.w * total.x/sum,0.,0.75);
    return vec4<f32>(frame.sun_color.rgb*(total.y/sum),a);
}
