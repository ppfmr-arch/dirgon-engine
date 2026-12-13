// ---- Dirgon UI: SDF rounded rects, stars, glyphs and images in pixel space ----------------
struct UiGlobals {
    screen: vec4<f32>, // w, h, 1/w, 1/h
};
@group(0) @binding(0) var<uniform> ui: UiGlobals;
@group(0) @binding(1) var atlas: texture_2d<f32>;
@group(0) @binding(2) var ui_sampler: sampler;
@group(1) @binding(0) var image: texture_2d<f32>;

struct UiIn {
    @location(0) pos: vec2<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) local: vec2<f32>,
    @location(3) color: vec4<f32>,
    @location(4) params: vec4<f32>, // half w, half h, radius, border
    @location(5) mode: f32,
};
struct UiOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) local: vec2<f32>,
    @location(2) color: vec4<f32>,
    @location(3) params: vec4<f32>,
    @location(4) mode: f32,
};

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    return select(pow((c + 0.055) / 1.055, vec3<f32>(2.4)), c / 12.92, c <= vec3<f32>(0.04045));
}

@vertex
fn vs_ui(v: UiIn) -> UiOut {
    var o: UiOut;
    let ndc = v.pos * ui.screen.zw * 2.0 - 1.0;
    o.clip = vec4<f32>(ndc.x, -ndc.y, 0.0, 1.0);
    o.uv = v.uv;
    o.local = v.local;
    o.color = vec4<f32>(srgb_to_linear(v.color.rgb), v.color.a);
    o.params = v.params;
    o.mode = v.mode;
    return o;
}

fn sd_round_rect(p: vec2<f32>, half: vec2<f32>, r: f32) -> f32 {
    let q = abs(p) - half + vec2<f32>(r);
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - r;
}

// Five-pointed star (Inigo Quilez).
fn sd_star5(p_in: vec2<f32>, r: f32, rf: f32) -> f32 {
    let k1 = vec2<f32>(0.809016994375, -0.587785252292);
    let k2 = vec2<f32>(-k1.x, k1.y);
    var p = vec2<f32>(abs(p_in.x), -p_in.y);
    p -= 2.0 * max(dot(k1, p), 0.0) * k1;
    p -= 2.0 * max(dot(k2, p), 0.0) * k2;
    p.x = abs(p.x);
    p.y -= r;
    let ba = rf * vec2<f32>(-k1.y, k1.x) - vec2<f32>(0.0, 1.0);
    let h = clamp(dot(p, ba) / dot(ba, ba), 0.0, r);
    return length(p - ba * h) * sign(p.y * ba.x - p.x * ba.y);
}

fn coverage(d: f32, border: f32) -> f32 {
    let aa = 0.75;
    if (border < 0.0) {
        // Soft shape: smooth falloff over -border px outside the edge.
        let f = -border;
        let t = clamp(1.0 - d / f, 0.0, 1.0);
        return select(t * t * (3.0 - 2.0 * t), 1.0, d <= 0.0);
    }
    var a = clamp(0.5 - d / aa, 0.0, 1.0);
    if (border > 0.0) {
        a = a * clamp(0.5 + (d + border) / aa, 0.0, 1.0);
    }
    return a;
}

// Ring segment symmetric about +Y (iq's sdArc). sc = (sin, cos) of half aperture.
fn sd_arc(p_in: vec2<f32>, sc: vec2<f32>, ra: f32, rb: f32) -> f32 {
    let p = vec2<f32>(abs(p_in.x), p_in.y);
    if (sc.y * p.x > sc.x * p.y) {
        return length(p - sc * ra) - rb;
    }
    return abs(length(p) - ra) - rb;
}

@fragment
fn fs_ui(in: UiOut) -> @location(0) vec4<f32> {
    let m = u32(in.mode + 0.5);
    let img = textureSampleBias(image, ui_sampler, in.uv, -0.18);
    let glyph = textureSampleLevel(atlas, ui_sampler, in.uv, 0.0).r;
    var c = in.color;
    if (m == 0u) {
        c.a *= coverage(sd_round_rect(in.local, in.params.xy, in.params.z), in.params.w);
    } else if (m == 1u) {
        c.a *= smoothstep(0.035, 0.985, glyph);
    } else if (m == 2u) {
        c = vec4<f32>(img.rgb * c.rgb, img.a * c.a);
        if (in.params.x > 0.0) {
            c.a *= coverage(sd_round_rect(in.local, in.params.xy, in.params.z), 0.0);
        }
    } else if (m == 3u) {
        c.a *= coverage(sd_star5(in.local, in.params.x, 0.45), in.params.w);
    } else if (m == 4u) {
        // Arc: params = (radius, half thickness, mid angle, half aperture); angle 0 = up, clockwise.
        // Screen y points down: rotate so the arc middle lies on +Y of the SDF frame.
        let a = in.params.z;
        let q = vec2<f32>(in.local.x, -in.local.y);
        let cs = cos(a);
        let sn = sin(a);
        let r = vec2<f32>(q.x * cs - q.y * sn, q.x * sn + q.y * cs);
        let h = in.params.w;
        c.a *= coverage(sd_arc(r, vec2<f32>(sin(h), cos(h)), in.params.x, in.params.y), 0.0);
    }
    if (c.a <= 0.002) { discard; }
    // Premultiplied: the pipeline's blend state picks over / additive / lighten.
    return vec4<f32>(c.rgb * c.a, c.a);
}
