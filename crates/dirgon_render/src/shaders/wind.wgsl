// World and shadow passes use the same moving gust fronts. UV1.y is the flex weight.
fn wind_offset(p: vec3<f32>, model: mat4x4<f32>, uv: vec2<f32>, time: f32, rain: f32) -> vec3<f32> {
    let grass = uv.x == 3.;
    let leaves = uv.x == 1.;
    if !grass && !leaves && uv.x != 2. { return vec3<f32>(0.); }
    let root = model[3].xyz;
    let anchor = select(root.xz, p.xz, grass);
    let phase = dot(anchor, vec2<f32>(.29,.15)) - time*1.45;
    let swell = sin(phase - .52*sin(time*.84 + anchor.y*.27));
    let gust = smoothstep(-.67,1.,swell);
    let cross = sin(dot(anchor,vec2<f32>(.17,-.39)) - time*2.15);
    let ripple = sin(dot(p.xz,vec2<f32>(1.72,1.09)) + p.y*1.67 - time*5.31);
    let flex = uv.y*uv.y;
    let flow = .18 + .70*gust + .18*cross + .31*rain;
    if grass {
        let flutter = sin(time*7.3 + p.z*4.8 - p.x*2.7);
        let push = (.11*flow + .033*ripple + .018*flutter)*flex;
        let side = (.034*cross + .018*flutter)*flex;
        let bend = vec2<f32>(push-side*.42,push*.42+side);
        return vec3<f32>(bend.x, -dot(bend,bend)*1.27, bend.y) * length(model[1].xyz);
    }
    // Branch bases share their trunk's centre line even on scaled instances.
    let height = max(0., p.y-root.y);
    let sway = min(height*.026, height*height*.0026);
    let stem = vec2<f32>(flow, flow*.47 + .25*cross)*sway;
    let reach = min(1.,height*1.18)*select(0.,flex,leaves);
    let tip = (.115*flow + .093*ripple)*reach;
    return vec3<f32>(stem.x+tip, (.055*ripple-.062*flow)*reach - .025*sway,
                     stem.y+tip*.44+.052*cross*reach);
}
