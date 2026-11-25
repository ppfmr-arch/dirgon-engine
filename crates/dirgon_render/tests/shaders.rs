//! Parses and validates every WGSL module exactly as the renderer assembles them.

fn validate(name: &str, src: &str) {
    let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(src)));
    let mut v = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all());
    if let Err(e) = v.validate(&module) {
        panic!("{name}: {}", e.emit_to_string(src));
    }
}

#[test]
fn shaders_validate() {
    let common = include_str!("../src/shaders/common.wgsl");
    let main = format!(
        "{common}\n{}\n{}\n{}",
        include_str!("../src/shaders/pbr.wgsl"),
        include_str!("../src/shaders/sky.wgsl"),
        include_str!("../src/shaders/lines.wgsl")
    );
    validate("main", &main);
    validate("shadow", include_str!("../src/shaders/shadow.wgsl"));
    validate("post", include_str!("../src/shaders/post.wgsl"));
    validate("ui", include_str!("../src/shaders/ui.wgsl"));
    validate("particles", &format!("{common}\n{}", include_str!("../src/shaders/particles.wgsl")));
}
