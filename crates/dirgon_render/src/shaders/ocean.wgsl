// HDR colour and eye-space depth from the opaque pass, including the player.
@group(0) @binding(7) var behind_tex: texture_2d<f32>;

// The swell turns slowly with the wind, breaking up straight wave fronts.
fn swell_space(p: vec2<f32>, t: f32) -> vec2<f32> {
    return p + vec2<f32>(5.2, 4.7) * sin(vec2<f32>(dot(p,vec2<f32>(.027,.038))-.23*t,
                                                   dot(p,vec2<f32>(.047,-.018))+.17*t));
}

// Keep the low-frequency displacement in step with ocean::level.
fn ocean_height(p: vec2<f32>, bed: f32, t: f32) -> f32 {
    let wind = swell_space(p,t);
    let wave = 0.112 * sin(dot(wind, vec2<f32>(0.253, 0.173)) - 1.53 * t)
        + 0.068 * sin(dot(wind, vec2<f32>(0.146, -0.407)) - 1.92 * t)
        + 0.038 * sin(dot(wind, vec2<f32>(0.586, 0.304)) - 2.46 * t);
    let beach = smoothstep(-5., -0.25, bed);
    let crest = 0.5 + 0.5 * sin(1.42*t - bed*1.31 + sin(0.121*p.y + 0.056*p.x));
    return wave * (1. - 0.54*beach) + (0.47*crest*crest*crest*crest - 0.07)*beach;
}

// Project a reflected ray into the undistorted scene. Misses fade to the sky.
fn reflect_scene(p:vec3<f32>, ray:vec3<f32>, sky:vec3<f32>, depth:f32) -> vec3<f32> {
    if frame.light_info.y < 0.5 || frame.light_info.w == 0. || ray.y < 0.015 || depth > 265. {
        return sky;
    }
    let origin = frame.view_proj * vec4<f32>(p, 1.);
    let direction = frame.view_proj * vec4<f32>(ray, 0.);
    let high = frame.light_info.y > 1.;
    let steps = select(8,14,high);
    var dist = 0.18 + depth*0.012;
    var prev = 0.;
    let step_scale = select(1.94,1.56,high);
    var hit_uv = vec2<f32>(0.);
    var confidence = 0.;
    for(var i=0; i<steps; i++) {
        let h = origin + dist*direction;
        let uv = h.xy / h.w * vec2<f32>(0.5,-0.5) + 0.5;
        let edge = min(uv, 1.-uv);
        if h.w <= 0. || min(edge.x,edge.y)<0.001 {break;}
        let sample = textureLoad(behind_tex, vec2<i32>(uv * frame.screen.xy), 0);
        let z = sample.a-2.;
        let diff = h.w-z;
        if z>0. && diff>=-0.017 && diff<max(0.22, dist*0.49) {
            let fade = smoothstep(0.,0.063,min(edge.x,edge.y)) * (1.-smoothstep(128.,265.,depth));
            confidence = fade * smoothstep(0.018,0.12,dist*ray.y);
            hit_uv = uv;
            dist = 0.5*(prev+dist);
        } else if confidence>0. {break;}
        else {
            prev = dist;
            dist = dist*step_scale+0.12;
        }
    }
    if confidence<=0. {return sky;}
    let hit = textureSampleLevel(behind_tex,env_sampler,hit_uv,0.).rgb;
    return mix(sky, hit, .81*confidence);
}

// Share the island water pass, wave texture, light and scene refraction. Only
// the raised strip carries uv1.x=1. Ordinary sea vertices are left untouched.
fn breaker_position(pos:vec3<f32>, uv:vec2<f32>) -> vec3<f32> {
    let axis=normalize(pos.xz);
    let t=frame.surge.z;
    let size=frame.weather.z;
    let head=frame.surge.x;
    let base=frame.weather.xy+axis*size;
    let roll=sin(dot(base,vec2<f32>(.066,.037)) + t*1.10)
        +.73*sin(dot(base,vec2<f32>(.135,-.078))-t*1.32);
    let climb=sin(dot(base,vec2<f32>(.074,-.12))+uv.y*21.-t*2.4);
    let strength=smoothstep(0.,32.,head)*smoothstep(0.,21.,size);
    let depth=mix(-12.,head,uv.y);
    let fold=smoothstep(.32,.985,uv.y);
    let swell=fold*(1.-smoothstep(6.,76.,uv.x));
    let curl=select(uv.x, uv.x*strength*(1.+.22*roll), uv.x<0.);
    let r=size+curl+strength*(roll*.88*swell+climb*.175*fold);
    let y=depth+strength*(roll*2.2*swell+climb*.41*fold);
    let xz=frame.weather.xy+axis*max(r,.012);
    return vec3<f32>(xz.x, y, xz.y);
}

fn breaker_color(in:VsOut, footprint:f32) -> vec3<f32> {
    let p=in.world_pos;
    let t=frame.surge.z;
    let eye=frame.camera_pos.xyz;
    let dist=length(eye-p);
    let view=normalize(eye-p);
    let axis=normalize(p.xz-frame.weather.xy);
    let side=vec3<f32>(-axis.y,0.,axis.x);
    let up=smoothstep(.26,.98,in.normal.y);
    let v=p.y-t*3.7;
    // Curl two world projections around the ring instead of unwrapping it
    // at a meridian. Fine ripples give way to large currents in the distance.
    let flow=p.xz+axis*v*(.46-.46*up)+t*vec2<f32>(-.55,.61)*up;
    let lod=clamp(log2(max(.001,footprint)*11.),0.,7.);
    let layer=textureSampleLevel(normal_tex,mat_sampler,flow*.018+vec2<f32>(-.012,.023)*t,lod)-.5;
    let wall=flow*.083+layer.ba*.16+vec2<f32>(.052,-.067)*t;
    let chop=textureSampleLevel(normal_tex,mat_sampler,wall,min(lod+1.4,8.))-.5;
    let spray=textureSampleLevel(normal_tex,mat_sampler,wall*3.43+chop.ra*.14+t*.133,min(lod+2.8,8.))-.5;
    let across=normalize(cross(in.normal,side));
    let n=normalize(in.normal+side*(.44*layer.r+.34*chop.g+.19*spray.r)
        +across*(.38*layer.g+.32*chop.r+.14*spray.g));
    let sun=frame.sun_dir.xyz;
    let sparkle=pow(max(0.,dot(n,normalize(sun+view))),132.);
    let facing=clamp(dot(n,view),0.,1.);
    let fresnel=.033+.56*pow(1.-facing,4.);
    let edge=textureLoad(behind_tex,vec2<i32>(in.clip.xy),0);
    // MSAA resolves alpha over sky silhouettes as well. A negative gap
    // belongs to an incomplete sample, not a white waterline through the sky.
    let gap=edge.a-2.-in.view_depth;
    let depth=select(90.,max(0.,gap),gap>-.055);
    let distort=(layer.rg+chop.gr*.86+spray.rg*.39)*.032*smoothstep(0.,3.,depth);
    let coord=clamp(in.clip.xy*frame.screen.zw+distort,vec2<f32>(.001),vec2<f32>(.999));
    let trans=textureSampleLevel(behind_tex,env_sampler,coord,0.);
    let behind=select(trans.rgb,edge.rgb,trans.a>1. && trans.a-2.<in.view_depth);
    let plume=pos_noise(flow*.058+layer.ba*.41)+.42*chop.b+.24*spray.b;
    let fall=pos_noise(p.xz*.37+axis*.092*v+plume*.35);
    let stream=pos_noise(p.xz*.115+axis*.016*(p.y+t*9.)+layer.ba*.27);
    let air=smoothstep(.028,1.034,in.uv.y+plume*.22+fall*.064+.21*stream);
    let teal=mix(vec3<f32>(.009,.097,.24),vec3<f32>(.026,.596,.705),air);
    let blue=mix(teal,vec3<f32>(.013,.213,.372),up*.74);
    let deep=blue*(.93+plume*.63+fall*.27+.29*layer.a)
        +vec3<f32>(.02,.13,.145)*max(0.,dot(n,sun));
    let absorb=exp(-depth*vec3<f32>(.19,.102,.081));
    let refracted=mix(deep,behind,absorb*.83);
    let surface=mix(refracted,vec3<f32>(.39,.725,.98),fresnel)
        +vec3<f32>(1.4,1.63,1.8)*sparkle;
    // The lip breaks into long cascading streaks and a fine lace of foam.
    // The outer surface flattens out into the same ocean beyond the curl.
    let line=in.uv.y+.069*plume+.034*fall+.023*spray.a+.23*stream;
    let curtain=(1.-smoothstep(.1,.92,up))*smoothstep(.64,.949,line);
    let crests=smoothstep(.901,.983,line)*(1.-smoothstep(4.,22.,in.uv.x));
    let ripple=abs(chop.b+spray.a*.54+layer.a*.37);
    let bubbles=1.-smoothstep(.018,.146,ripple);
    let lace=crests*(.62+.38*bubbles)
        +curtain*(.12+.78*smoothstep(.18,.46,stream+.29*fall))*(.53+.47*bubbles)
        +smoothstep(.35,.71,plume+fall*.35)*(.09+.39*bubbles)
        +smoothstep(.38,.62,fall+layer.b*.35)*(.06+.31*bubbles);
    let lip=(1.-smoothstep(.08,1.16,depth+chop.a*.58))*(.65+.35*bubbles);
    let white=vec3<f32>(.72,.95,1.06)*(.94+plume*.15+.29*up);
    let color=mix(surface,white,clamp(lace+lip,0.,1.));
    // Keep the watched avatar visible while the camera crosses the front.
    let result=mix(color,edge.rgb,frame.surge.y*(1.-smoothstep(1.,10.,dist)));
    return mix(apply_fog(result,p,0.),edge.rgb,smoothstep(840.,3020.,dist));
}

fn ocean(in:VsOut) -> vec3<f32> {
    let area=max(length(dpdx(in.world_pos)),length(dpdy(in.world_pos)));
    if in.uv1.x>.5 && frame.surge.w>0. { return breaker_color(in,area); }
    let p = in.world_pos.xz;
    let footprint = max(length(dpdx(p)),length(dpdy(p)));
    let t = frame.light_info.z;
    let dist = in.view_depth;
    let bed = in.uv1.y;
    let view = normalize(frame.camera_pos.xyz-in.world_pos);
    let sun = frame.sun_dir.xyz;
    let day = smoothstep(0.52,0.97,frame.env_params.z);
    let night = 1.-smoothstep(0.15,0.52,frame.env_params.z);
    let sunlit = shadow_factor(in.world_pos,vec3<f32>(0.,1.,0.),dist);
    let rain=rain_at(p);
    let local_light = mix(mix(vec3<f32>(0.95,0.56,0.37),vec3<f32>(1.),day),
        vec3<f32>(0.095,0.139,0.265),night) * (0.52+0.48*sunlit) * (1.-.44*rain);
    let nearby = 1.-smoothstep(29.,180.,dist);
    // Rotate each band into a different wind direction. Texture mips replace
    // high-frequency sine stripes in both the highlight and the reflection.
    let turn = mat2x2<f32>(vec2<f32>(0.619,0.785),vec2<f32>(-0.785,0.619));
    let gust = textureSample(normal_tex,mat_sampler,turn*p/218.+t*vec2<f32>(.004,-.0021))-.5;
    let far = smoothstep(60.,305.,dist);
    let broad = textureSample(normal_tex,mat_sampler,p/38. + t*vec2<f32>(-0.013,0.006)+gust.ba*.081) - 0.5;
    let chop = textureSample(normal_tex,mat_sampler,turn*p/13.7 + t*vec2<f32>(0.011,-0.026) + broad.b*0.012) - 0.5;
    let detail = textureSample(normal_tex,mat_sampler,transpose(turn)*p/4.83 + t*vec2<f32>(0.029,0.011) + chop.b*0.008) - 0.5;
    let ripple = textureSample(normal_tex,mat_sampler,p/1.94 - t*vec2<f32>(0.021,0.034)+broad.a*0.004) - 0.5;
    let beach = smoothstep(-4.2,-0.16,bed);
    let wind = swell_space(p,t);
    let swell = vec2<f32>(0.0283,0.0194)*cos(dot(wind,vec2<f32>(0.253,0.173))-1.53*t)
        + vec2<f32>(0.0099,-0.0277)*cos(dot(wind,vec2<f32>(0.146,-0.407))-1.92*t)
        + vec2<f32>(0.0223,0.0116)*cos(dot(wind,vec2<f32>(0.586,0.304))-2.46*t);
    var slope = -swell*(1.-0.54*beach)*(1.-0.91*far) + (broad.rg * 0.181 + transpose(turn)*chop.rg*0.164
        + (turn*detail.rg*.106*band(footprint*12.)+ripple.rg*.044*band(footprint*33.))*nearby)*(1.-beach*0.38)+transpose(turn)*gust.rg*(.03+.118*far);
    if rain>0. && dist<26.{
        let rings=droplet(p*1.92,t)+droplet(p.yx*2.42+6.73,t*1.27).yx;
        slope+=rings*.235*rain*(1.-smoothstep(8.,26.,dist));
    }
    var wake = 0.;
    if dist<48. && frame.wake[0].w>0. {
        for(var i=0; i<12; i++) {
            let w = frame.wake[i];
            let diff = p-w.xy;
            let r2 = dot(diff,diff);
            if r2>12. || w.w<=0. {continue;}
            let radius = sqrt(r2+0.0001);
            let d = radius-0.115-1.42*w.z + chop.a*0.085;
            let strength = w.w*(1.-smoothstep(0.,1.95,w.z));
            slope += diff/radius * (sin(24.*d)*0.209*exp(-d*d*13.)*strength);
            wake += strength * exp(-r2/(0.061+0.27*w.z))*(1.-smoothstep(0.,1.32,w.z));
        }
    }
    // Twin bow waves peel off the hulls. The prop wash widens and breaks up astern.
    if dist < 340. && any(frame.vessels[0].zw != vec2<f32>(0.)) {
        for (var i=0; i<2; i++) {
            let boat = frame.vessels[i];
            let d = p-boat.xy;
            if dot(d,d)>2500. {continue;}
            let speed = length(boat.zw);
            let axis = boat.zw / max(.01,speed);
            let aft = -dot(d,axis);
            let side = dot(d,vec2<f32>(-axis.y,axis.x));
            let warp = broad.a*1.2 + chop.b*.73 + detail.a*.3;
            let x = abs(side)+warp*(.48+.035*max(0.,aft));
            let y = max(0.,aft+7.6);
            let ridge = x-3.06-.306*y;
            let bow = smoothstep(-8.98,-6.43,aft+warp)*(1.-smoothstep(4.,35.,aft))
                    * (1.-smoothstep(.02,.98+.08*y,abs(ridge)));
            let trail = smoothstep(4.,8.,aft)*(1.-smoothstep(10.,47.,aft+warp*2.))
                      * (1.-smoothstep(.32,1.14+.113*y,abs(x-2.91)));
            let strength = smoothstep(.05,10.6,speed)*(1.-smoothstep(210.,340.,dist));
            slope += strength*(vec2<f32>(-axis.y,axis.x)*(.28*sign(side)*bow*clamp(ridge,-1.,1.))
                            + (.39*chop.rg+.25*detail.rg)*(bow+trail));
            wake += strength*(1.52*bow+1.18*trail)*clamp(.81+detail.b+chop.a,.19,1.29);
        }
    }
    let normal = normalize(vec3<f32>(slope.x,1.,slope.y));
    let refl = reflect(-view,normal);
    let grazing = clamp(dot(view,normal),0.,1.);
    let fresnel = 0.021 + 0.91*pow(1.-grazing,5.);
    let st = in.clip.xy * frame.screen.zw;
    var bed_color = vec3<f32>(0.19,0.24,0.23)*local_light;
    var background = vec4<f32>(0.);
    var length_in_water = clamp((in.world_pos.y-bed)/max(0.16,view.y),0.,50.);
    // The alpha channel of opaque geometry contains positive view depth + 2.
    if frame.light_info.w > 0. {
        let base = textureLoad(behind_tex,vec2<i32>(in.clip.xy),0);
        background = base;
        let depth_scale = length(frame.camera_pos.xyz-in.world_pos)/max(0.01,dist);
        let d = base.a - 2. - dist;
        // A resolved MSAA pixel can mix sky with bottom. A depth in
        // front of this fragment is not a valid contact on the seabed.
        if d >= 0. {
            length_in_water = d*depth_scale;
        } else { length_in_water=55.; }
        if length_in_water < 11.95 {
            let perturb = (frame.view * vec4<f32>(slope.x,0.,slope.y,0.)).xy * vec2<f32>(1.,-1.);
            let offset = perturb * min(0.103,0.404*length_in_water/max(0.85,dist));
            let hit = textureSampleLevel(behind_tex,env_sampler,clamp(st+offset,vec2<f32>(0.001),vec2<f32>(0.999)),0.);
            let submerged = smoothstep(0.01,0.19,hit.a-2.-dist);
            bed_color = mix(base.rgb,hit.rgb,submerged);
        }
    }
    let depth = min(65.,length_in_water);
    if depth<10. && day>.02 && rain<.96 && nearby>0. {
        // Anchor caustics to the submerged hit, not the water plane.
        let bed_xz = p - view.xz*depth;
        let ray = bed_xz + sun.xz*min(depth*max(view.y,.0),5.)*.55;
        let lod = clamp(log2(max(.001, footprint*17.5)),0.,6.);
        let field = textureSampleLevel(normal_tex,mat_sampler,ray*.026+vec2<f32>(.004,-.002)*t,lod);
        let fold = textureSampleLevel(normal_tex,mat_sampler,turn*ray*.042+field.ba*.029-t*.0037,lod).b;
        let shine = 1.-smoothstep(.018,.173,abs(field.b+fold-1.));
        let clarity = smoothstep(.1,1.24,depth)*(1.-smoothstep(4.8,10.,depth));
        bed_color *= 1.+(shine-.27)*.57*day*(1.-rain)*sunlit*nearby*clarity;
    }
    let trans = exp(-vec3<f32>(0.493,0.194,0.153)*depth) * (1.-smoothstep(8.,11.95,depth));
    let lagoon = mix(vec3<f32>(0.011,0.196,0.175),vec3<f32>(0.004,0.054,0.099),
        smoothstep(1.,11.,-bed + 0.76*broad.a));
    let scatter = lagoon * local_light * (1.+0.134*broad.a+0.087*chop.a+.19*far*gust.b);
    let transmitted = bed_color*trans + scatter*(1.-trans);
    let horizon = mix(mix(vec3<f32>(0.91,0.45,0.278),vec3<f32>(0.635,0.805,0.957),day),vec3<f32>(0.065,0.056,0.247),night);
    let zenith = mix(mix(vec3<f32>(0.21,0.106,0.172),vec3<f32>(0.066,0.303,0.668),day),vec3<f32>(0.009,0.017,0.064),night);
    let cloud=pos_noise(p*.009+refl.xz*5.+vec2<f32>(t*.01,0.));
    let overcast=mix(vec3<f32>(.49,.56,.68),vec3<f32>(.073,.096,.16),smoothstep(.04,.73,refl.y+cloud*.33));
    var sky = mix(mix(horizon,zenith,smoothstep(0.,0.72,refl.y)),overcast,rain);
    if frame.lightning.w > 0. {
        sky += lit_cloud(refl,cloud+.5) * smoothstep(0.,.16,refl.y);
    }
    let mirror = reflect_scene(in.world_pos,refl,sky,dist);
    let halfway = normalize(view+sun);
    let ndh = max(dot(normal,halfway),0.);
    let spec = pow(ndh,mix(392.,1250.,nearby))*mix(1.47,4.3,nearby) + pow(ndh,201.)*0.21;
    let gloss = frame.sun_color.rgb * sunlit * spec * (0.091 + fresnel*0.48);
    let body = mix(transmitted, mirror, fresnel) + gloss;
    let shallows = max(0., in.world_pos.y-bed);
    let drift = broad.a*.205+chop.b*.097+detail.a*.061;
    let wash = shallows+drift;
    let edge = (1.-smoothstep(.015,.169,wash)) * smoothstep(.01,.21,depth);
    let fringe = 1.-smoothstep(0.,.175,abs(wash-.26));
    let breaker = smoothstep(.121,.47,in.world_pos.y+.26*chop.b)*beach;
    let lace = 1.-smoothstep(.017,.162,abs(detail.b + ripple.a*.47 + chop.a*.38));
    let spray = .24+.76*lace;
    let contact = 1.-smoothstep(.045,.29,depth+drift*.59);
    let froth = (.84*edge+.42*fringe*breaker+.41*breaker+.54*contact+.84*wake)*spray;
    let foam = vec3<f32>(.82,.944,.982)*local_light;
    let crest = mix(body,foam,clamp(froth,0.,.96));
    // Fade into the wet seabed in the last few centimetres to hide triangle seams.
    let result = mix(background.rgb,crest,smoothstep(.0,.072,depth));
    // At altitude the ocean mesh ends below the horizon. Fade into the same
    // sky pixel (alpha 1), including its clouds, mountains and storm wall.
    let air = select(mix(horizon,overcast,rain),background.rgb,background.a==1.);
    return mix(apply_fog(result,in.world_pos,0.),air,smoothstep(620.,2900.,dist));
}
