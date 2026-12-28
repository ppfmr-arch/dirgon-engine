// Dirgon opening, linear radiance into the shared HDR target.
struct Shot {
    vp: mat4x4f,
    eye_time: vec4f,
    cues: vec4f,
    parts: array<mat4x4f,12>,
}
@group(0) @binding(0) var<uniform> shot: Shot;
const FIRE = vec3f(1.0,0.163,0.014);
const ICE = vec3f(0.33,0.68,1.0);

fn hash(q: vec2f) -> f32 {
    var p=fract(vec3f(q.xyx)*vec3f(0.1031,0.1030,0.0973));
    p+=dot(p,p.yzx+33.33);
    return fract((p.x+p.y)*p.z);
}

fn noise(p: vec2f) -> f32 {
    let a=floor(p);
    let d=fract(p);
    let s=d*d*(3.-2.*d);
    return mix(mix(hash(a),hash(a+vec2f(1,0)),s.x),
               mix(hash(a+vec2f(0,1)),hash(a+1.),s.x),s.y);
}
fn bell(x:f32)->f32 {return exp(-x*x);}
fn spot(p:vec2f)->f32 {return exp(-dot(p,p));}

struct Plane {
    @builtin(position) clip: vec4f,
    @location(0) uv: vec2f,
}
@vertex fn backdrop(@builtin(vertex_index) i:u32)->Plane{
    let p=vec2f(f32(i&1u),f32(i>>1u))*4.-1.;
    return Plane(vec4f(p,0.,1.),p*vec2f(shot.cues.x,1.));
}

@fragment fn haze(in:Plane)->@location(0) vec4f{
    let t=shot.eye_time.w;
    let p=in.uv;
    let drift=vec2f(t*0.035,-t*0.043);
    let q=p*vec2f(2.5,3.3)+drift;
    let vol=noise(q+9.1);
    let mist=0.50*vol+0.30*noise(q*2.3+vol-drift)+0.14*noise(q*5.+vol)+0.06*noise(q*11.5+drift);
    let smoke=0.18+1.9*mist*mist;
    let shaft=(p.x-p.y*0.72+0.98);
    let cold=spot((p-vec2f(-0.32,0.7))*vec2f(1.2,1.13));
    let hot=spot((p-vec2f(0.3,0.06))*vec2f(1.35,2.4));
    let impact=shot.cues.z;
    let fire=(0.55+impact*6.)*smoothstep(0.75,1.96,t);
    let beam=0.009*bell(shaft*3.)+0.007*bell((shaft-0.27)*9.);
    var c=vec3f(0.001,0.002,0.0033);
    c+=smoke*(ICE*(0.042*cold+beam)+FIRE*0.073*hot*fire);
    c+=ICE*0.002*spot(p*0.82);
    c+=impact*FIRE*0.29*bell((p.y-0.11)*33.)*bell(p.x*1.7);
    return vec4f(c,1.);
}

struct MetalOut {
    @builtin(position) clip:vec4f,
    @location(0) p:vec3f,
    @location(1) normal:vec3f,
    @location(2) uv:vec3f,
    @location(3) @interpolate(flat) tag:vec2u,
}

@vertex fn plates(@location(0) p:vec3f,@location(1) n:vec3f,@location(2) tag:vec2u)->MetalOut{
    let model=shot.parts[tag.x];
    let world=model*vec4f(p,1.);
    return MetalOut(shot.vp*world,world.xyz,(model*vec4f(n,0.)).xyz,p,tag);
}

@fragment fn steel(in:MetalOut)->@location(0) vec4f{
    let t=shot.eye_time.w;
    let id=in.tag.x;
    let mat=in.tag.y;
    let p=in.uv;
    let n=normalize(in.normal);
    let v=normalize(shot.eye_time.xyz-in.p);
    let r=reflect(-v,n);
    let f=pow(1.-abs(clamp(dot(n,v),-1.,1.)),3.);
    let hit=shot.cues.z;
    let warm=smoothstep(0.10,0.97,t);
    let sub=smoothstep(2.20,2.92,t);
    // Brushed grain is locked to the plate and fades at grazing angles.
    let surface=p.xy+p.z*vec2f(0.35,0.22);
    let brush=surface*vec2f(5.,440.);
    let grain=(noise(brush)-0.5)*clamp(1.6-length(fwidth(brush))*0.25,0.,1.);
    let breakup=noise(surface*10.)*0.55+noise(surface*36.)*0.3+noise(surface*130.)*0.15;
    let scratches=1.-smoothstep(0.018,0.033,abs(noise(surface*vec2f(27.,280.)+3.)-0.35));
    let grain_factor=0.88+grain*0.38+(breakup-0.5)*0.28+0.16*hash(floor(in.clip.xy))+0.07*scratches;
    // The reflection rig travels across the surfaces after the lock.
    let axis=r.y+0.20*r.x+0.22*p.y-0.09*p.x;
    let sweep=p.x+0.42*p.y+0.52*r.x-mix(-4.4,4.8,smoothstep(2.04,4.12,t));
    let key=bell((axis-0.44)*6.)+0.52*bell((axis+0.80)*9.);
    let strip=bell(sweep*2.9)+0.5*bell((sweep-0.3)*17.);
    let fill=0.27+0.65*smoothstep(-0.45,0.67,axis);
    let window=0.065+0.92*bell((p.y-0.81)*2.12)+0.67*bell((p.y+0.22)*6.0);
    let cold=vec3f(0.72,0.85,1.);
    let color=mix(cold,vec3f(1.,0.94,0.86),smoothstep(-2.,2.,p.x));
    let ember=bell((p.y-0.42)*2.3)*warm*(0.88+hit*4.);
    let high=0.1+1.5*bell((r.x+r.y*0.36+0.53)*8.)+2.1*bell((r.y-0.87)*7.)+0.46*key;
    var c=vec3f(0.);
    if mat==0u{
        c=color*(window*(0.36+0.96*fill+0.82*key)+1.46*strip+0.18*f);
        c+=FIRE*(0.1*ember+hit*0.75);
    }else if mat==1u{
        c=cold*(high+0.27*f+2.*strip);
        c+=FIRE*(0.40+ember+hit)*max(-n.y+0.3*n.x,0.)*1.2;
    }else if mat==3u{
        c=ICE*(0.044+0.11*f+0.13*high)+FIRE*(0.23+hit)*warm*max(0.,-n.y+0.45*n.x);
    }else if mat==6u{
        c=mix(vec3f(0.86,0.92,1.),vec3f(1.45,0.39,0.07),0.86)+strip;
    }else{
        let ignite=smoothstep(-0.33,0.24,t-0.53-surface.x*0.21);
        c=FIRE*(1.41+6.*hit+0.4*breakup)*ignite;
    }
    let reveal=0.048+0.44*smoothstep(0.,1.23,t)+0.51*smoothstep(1.6,1.95,t);
    let visible=select(1.,sub,id>=6u);
    if visible<0.002 {discard;}
    return vec4f(c*grain_factor*reveal*visible,1.);
}

struct Fleck {
    @builtin(position) clip:vec4f,
    @location(0) st:vec2f,
    @location(1) light:vec3f,
}

@vertex fn embers(@builtin(vertex_index) i:u32,@builtin(instance_index) id:u32)->Fleck{
    let t=shot.eye_time.w;
    let k=f32(id);
    let a=hash(vec2f(k,3.31));
    let b=hash(vec2f(4.67,k));
    let c=hash(vec2f(k,8.25));
    let d=hash(vec2f(3.26,k));
    let v=vec2f(cos(a*6.283185),sin(a*6.283185));
    let fire=id<270u;
    let age=t-(1.841+0.14*c);
    let life=max(age,0.);
    let velocity=vec3f(v.x*1.8,v.y,0.98*(d-0.65))*(1.3+6.6*b);
    let spread=(1.-exp(-life*1.36))*0.735;
    let ballistic=vec3f(v.x*2.79,0.34+0.42*v.y,-0.23)+velocity*spread-vec3f(0.,2.46*life*life,0.);
    let center=vec3f((a-0.5)*17.+0.18*t,(b-0.5)*9.+0.16*t,5.*(c-0.83));
    let drift=vec3f(0.13*cos(t*1.24+a*75.),0.26*d*t,0.);
    let pos=select(center+drift,ballistic,fire);
    let vel=select(vec3f(0.16,0.29,0.),velocity*exp(-life*1.36)-vec3f(0.,4.92*life,0.),fire);
    let axis=normalize(vel.xy+vec2f(0.,0.0001));
    let side=vec2f(-axis.y,axis.x);
    let quad=array<vec2f,6>(vec2f(-1,-1),vec2f(1,-1),vec2f(1,1),vec2f(1,1),vec2f(-1,1),vec2f(-1,-1));
    let st=quad[i];
    let size=0.0036+0.0085*d*d;
    let offset=side*st.y*size+axis*st.x*(size+length(vel)*0.010);
    let light=select(ICE*0.16,FIRE*1.25,c>0.62)*d*(0.55+0.42*sin(a*100.+t*4.));
    let glow=smoothstep(0.,0.025,age)*(1.-smoothstep(0.08,0.45+1.24*d,age));
    let spark_light=mix(FIRE,vec3f(1.,0.59,0.11),c*c)*(2.+8.*d)*glow;
    return Fleck(shot.vp*vec4f(pos+vec3f(offset,0.),1.),st,select(light,spark_light,fire));
}

@fragment fn spark(in:Fleck)->@location(0) vec4f{
    return vec4f(in.light*bell(in.st.y*2.0)*(1.-smoothstep(0.36,1.,abs(in.st.x))),0.);
}
