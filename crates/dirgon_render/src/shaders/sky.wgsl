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

fn haze(st:vec2<f32>)->f32{ return pos_noise(st)+.5; }
fn cumulus(uv:vec2<f32>)->f32{
 var p=uv;
 let m=mat2x2<f32>(vec2<f32>(1.77,1.22),vec2<f32>(-1.22,1.77));
 var f=0.;
 var gain=0.53;
 for(var i=0;i<5;i++){
    f+=haze(p)*gain;
    p=m*p+vec2<f32>(2.2,0.12);
    gain*=0.495;
 }
 return f;
}
// A fixed path for the entire flash. Smaller segments share both end points.
fn bolt_at(y: f32, seed: f32) -> f32 {
    var h = y*13.;
    var x = 0.;
    var width = .083;
    for (var j=0; j<5; j++) {
        let p = vec2<f32>(floor(h), seed + f32(j));
        x += width * (mix(pos_hash(p),pos_hash(p+vec2<f32>(1.,0.)),fract(h))-.5);
        h *= 2.43;
        width *= .47;
    }
    return x;
}
fn lit_cloud(dir: vec3<f32>, cloud: f32) -> vec3<f32> {
    let bolt = frame.lightning;
    let facing = dot(dir.xz,bolt.xy);
    if bolt.w <= 0. || facing < .45 { return vec3<f32>(0.); }
    let uv = vec2<f32>(dot(dir.xz,vec2<f32>(-bolt.y,bolt.x)),dir.y)/facing;
    let centre = uv - vec2<f32>(.0,.32);
    let bank = exp(-dot(centre,centre)*17.) * (.055 + .33*cloud);
    let hue = vec3<f32>(.49,.68,1.16) * bolt.w;
    var light = hue * bank;
    if abs(uv.x) < .24 && uv.y > .024 && uv.y < .49 && bolt.z < .46 {
        let seed = bolt.x*31.;
        let width = max(.00084, 1.65/(frame.proj[1].y*frame.screen.y));
        let d = abs(uv.x-bolt_at(uv.y,seed));
        var arc = 9.*exp(-d/width)+.67*exp(-d*115.);
        for (var i=0; i<3; i++) {
            let h = .34 - f32(i)*.085;
            let dy = h-uv.y;
            if dy>.0 && dy<.14 {
                let side = select(1.,-1., i==1);
                let root = bolt_at(h,seed);
                let fork = root + dy*side*(.72+bolt_at(uv.y,seed+h)*8.);
                arc += exp(-abs(uv.x-fork)/width)*(1.-smoothstep(.025,.14,dy));
            }
        }
        let fade = smoothstep(.024,.125,uv.y)*(1.-smoothstep(.255,.49,uv.y));
        light += hue*arc*fade*(1.-smoothstep(.102,.46,bolt.z));
    }
    return light;
}
@fragment
fn fs_sky(in: SkyOut) -> @location(0) vec4<f32> {
 let world=frame.inv_view_proj*vec4<f32>(in.ndc,0.5,1.);
 let dir=normalize(world.xyz/world.w-frame.camera_pos.xyz);
 // Studio backgrounds for the in-engine turntable, portraits and HUD masks.
 if frame.env_params.z>8.5 {return vec4<f32>(0.,0.,0.,1.);}
 if frame.env_params.z>5.5 {
    let portrait=frame.env_params.z>7.5;
    let centre=select(vec2<f32>(.48,.21),vec2<f32>(0.,.04),portrait);
    let st=(in.ndc-centre)*vec2<f32>(frame.screen.x/frame.screen.y,1.);
    let r=dot(st,st);
    let top=mix(vec3<f32>(.008,.025,.086),vec3<f32>(.013,.124,.41),exp(-r*.245));
    let base=top+vec3<f32>(.035,.304,.60)*exp(-r*1.31);
    let uv=vec2<f32>(st.x+st.y*.54,st.x-st.y*.54)*4.;
    let grid=abs(fract(uv)-.5);
    let lines=1.-smoothstep(.0,.009,min(grid.x,grid.y));
    let seam=exp(-92.*abs(st.y+.97));
    return vec4<f32>(base+vec3<f32>(.019,.044,.064)*(lines*.21+seam),1.);
 }
 if frame.env_params.z>4.0{return vec4<f32>(mix(vec3<f32>(.012,.013,.017),vec3<f32>(.057,.059,.069),smoothstep(-1.,1.,in.ndc.y)),1.);}
 let energy=frame.env_params.z;
 let day=smoothstep(.52,.98,energy);
 let night=1.-smoothstep(.14,.49,energy);
 let t=max(0.0,dir.y);
 let horizon=mix(mix(vec3<f32>(1.47,.509,.219),vec3<f32>(.77,1.11,1.39),day),vec3<f32>(.11,.107,.345),night);
 let upper=mix(mix(vec3<f32>(.43,.123,.16),vec3<f32>(.044,.474,.98),day),vec3<f32>(.008,.014,.134),night);
 var c=mix(horizon,upper,1.-exp(-t*7.7));
 c=mix(c,mix(mix(vec3<f32>(.14,.079,.186),vec3<f32>(.018,.146,.49),day),vec3<f32>(.003,.003,.035),night),smoothstep(.2,.94,t));
 let sun=max(0.,dot(frame.sun_dir.xyz,dir));
 let halo=pow(sun,9.)*.33+pow(sun,75.)*.68+pow(sun,621.)*2.7;
 let glow=mix(mix(vec3<f32>(1.,.345,.089),vec3<f32>(1.,.743,.418),day),vec3<f32>(.154,.218,.526),night);
 // Keep a blue sky opposite the sun and a band of warm haze facing it.
 let facing=max(0.,dot(dir.xz,normalize(frame.sun_dir.xz)));
 let hazeSun=day*pow(facing,3.8)*exp(-1.84*t);
 c=mix(c,vec3<f32>(1.68,1.115,.685),hazeSun);
 c+=halo*glow;
 let time=frame.camera_pos.w;
 if night>.1 {
    let sp=dir.xz/(t+.81)*287.;
    let st=pos_hash(floor(sp));
    let pinpoint=1.-smoothstep(.056,.274,length(fract(sp)-.5));
    c+=smoothstep(.981,1.,st)*pinpoint*smoothstep(.04,.31,t)*(.62+.21*sin(st*21792.+time*1.25));
 }
 // High wind streaks, then a finite layer of sunlit cumulus. Projection is in
 // metres and remains stable while crossing the island and climbing in flight.
 let camera=frame.camera_pos.xyz;
 let upperUV=dir.xz/(t+.165)*2.6+camera.xz*.0014+vec2<f32>(time*.004,0.);
 var stream=0.;
 if t>.033 || (frame.weather.w>0. && t>0.) {
 stream=cumulus(upperUV*mix(vec2<f32>(.6,3.8),vec2<f32>(.95,1.9),day)+vec2<f32>(.13,.97)*haze(upperUV*1.14));
 c+=smoothstep(.52,.79,stream)*smoothstep(.033,.41,t)*glow*(.19-.089*day);
 }
 let shadow=mix(mix(vec3<f32>(.326,.115,.138),vec3<f32>(.264,.512,.788),day),vec3<f32>(.028,.013,.121),night);
 let pearl=mix(mix(vec3<f32>(1.86,.743,.341),vec3<f32>(1.68,1.66,1.529),day),vec3<f32>(.134,.136,.47),night);
 var trans=1.;
 var light=vec3<f32>(0.);
 if t>.013{
 let origin=camera.xz*.00273+vec2<f32>(time*.006,-time*.0028);
 let path=dir.xz/mix(sqrt(t*t+.045),.218+.835*t,day);
 let uv=origin+path*max(.31,1.45-camera.y*.00273);
 let curl=vec2<f32>(haze(uv*.78),haze(uv*.74+5.7))-.5;
 let warped=uv+curl*(.74+.12*day);
 let bulk=haze(warped*.83);
 let wind=vec2<f32>(.5,-.87);
 if bulk>.109{
 let rims=cumulus(warped*4.4+wind*time*.003);
 let densityWarp=(rims-.5)*(.177-.078*day);
 let mist=smoothstep(.013,.18,t);
 for(var i=0;i<9;i++){
 let h=f32(i)*.125;
 let p=warped+path*((.047-.025*day)*h)+vec2<f32>(-.041,.056)*h;
 let billow=haze(p*3.62+curl*.47);
 let f=bulk*.296+haze(p*1.69)*.358+billow*.218+haze(p*8.15)*.128+densityWarp;
 let density=smoothstep(.503,.637+.073*day,f-.45*(h-.32)*(h-.32))*(.47-.268*day)*mist;
 if density == 0. {continue;}
 let toSun=p+frame.sun_dir.xz*.123+path*.031;
 let cover=haze(toSun*1.66)*.62+haze(toSun*6.4)*.16+bulk*.22;
 let rim=smoothstep(.014,.196,f-cover);
 let scatter=clamp(.21+h*.93+rim*.56+(1.-cover)*.323-.21*bulk,0.,1.);
 let body=mix(shadow,pearl,scatter*scatter)+glow*(halo*.43+rim*.155)*(.32+h);
 light+=trans*body*density;
 trans*=1.-density;
 if trans<.018 {break;}
 }
 }
 }
 c=c*trans+light;
 c+=mix(glow*9.,vec3<f32>(1.1,1.3,1.8),night)*smoothstep(.99917,.99932,sun)*(.12+.88*trans)
    * (1.-smoothstep(.12,.64,frame.weather.w));
 // Two distant ranges, with parallax, irregular saddles and haze at the waterline.
 if dir.y<.29{
 for(var ridge=0;ridge<2;ridge++){
 let layer=f32(ridge);
 let span=3280.-layer*1130.;
 // Neither mountain band can cover a ray outside the noise envelope.
 let height=dir.y+camera.y/span;
 if height<-.018 || height>.180*(1.-layer*.39)+.0017 { continue; }
 let at=normalize(dir.xz+vec2<f32>(.00001))+camera.xz/span+vec2<f32>(3.79,1.3)*layer;
 let n1=haze(at*4.);
 let n2=1.-abs(haze(at*11.)*2.-1.);
 let silhouette=(.016+.102*n1*n1+.042*n2+.013*haze(at*39.)+.005*haze(at*96.)+.002*haze(at*234.))*(1.-layer*.39)-camera.y/span;
 let mask=(1.-smoothstep(silhouette-.0017,silhouette+.0017,dir.y))*smoothstep(-.018,.027,dir.y+camera.y/span);
 let rock=mix(mix(vec3<f32>(.26,.105,.113),vec3<f32>(.081,.343,.509),day),vec3<f32>(.028,.037,.13),night);
 let back=mix(rock,horizon,.36-.25*layer+.13*n2)+glow*halo*.27;
 c=mix(c,mix(back,vec3<f32>(1.32,.81,.56),hazeSun*(.69-.19*layer)),mask*.83);
 }
 }
 if frame.weather.w>0. {
    let cloud=haze(upperUV*.68+vec2<f32>(time*.016,0.));
    let rain=mix(vec3<f32>(.44,.51,.59),vec3<f32>(.059,.082,.146),smoothstep(.08,.71,t+cloud*.43));
    let flash=frame.lightning.w;
    let pulse=vec3<f32>(.089,.13,.219)*flash*(.41+cloud*.76+stream*.53);
    // Below the horizon the sky projection collapses to a line. Fade the
    // cloud texture to mist before it can stretch into vertical streaks.
    let height=smoothstep(0.,.16,t);
    let mist=vec3<f32>(.295,.36,.459)+vec3<f32>(.097,.16,.282)*flash;
    c=mix(c,mix(mist,rain*(.63+.51*stream)+pulse,height),frame.weather.w*(.84+.16*height));
    c+=lit_cloud(dir,cloud*.44+stream*.56)*height;
 }
 return vec4<f32>(storm(c,camera+dir*3500.),1.);
}
