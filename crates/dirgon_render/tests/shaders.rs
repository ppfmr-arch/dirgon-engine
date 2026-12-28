//! Parses and validates every WGSL module exactly as the renderer assembles them.

#[path = "../src/shaders/mod.rs"]
mod shaders;

fn validate(name: &str, src: &str) {
    let module = naga::front::wgsl::parse_str(src)
        .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(src)));
    for (_, ty) in module.types.iter() {
        if ty.name.as_deref() == Some("Frame") {
            let naga::TypeInner::Struct { span, .. } = ty.inner else { panic!("Frame") };
            assert_eq!(span as usize, size_of::<dirgon_render::types::FrameUniform>(), "{name}");
        }
    }
    let mut v = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    if let Err(e) = v.validate(&module) {
        panic!("{name}: {}", e.emit_to_string(src));
    }
}

#[test]
fn shaders_validate() {
    validate("main", shaders::MAIN);
    validate("particles", shaders::PARTICLES);
    validate("obscurance", &shaders::obscurance(1));
    validate("obscurance_msaa", &shaders::obscurance(4));
    validate("shadow", shaders::SHADOW);
    validate("ident", include_str!("../src/shaders/ident.wgsl"));
    validate("post", include_str!("../src/shaders/post.wgsl"));
    validate("ui", include_str!("../src/shaders/ui.wgsl"));
}
