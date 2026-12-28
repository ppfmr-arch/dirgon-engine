//! Shared by pipeline creation and offline validation.
pub const MAIN: &str = concat!(
    include_str!("common.wgsl"),
    "\n",
    include_str!("skin.wgsl"),
    "\n",
    include_str!("wind.wgsl"),
    "\n",
    include_str!("pbr.wgsl"),
    "\n",
    include_str!("ocean.wgsl"),
    "\n",
    include_str!("sky.wgsl"),
    "\n",
    include_str!("lines.wgsl"),
);
pub const SHADOW: &str = concat!(
    include_str!("skin.wgsl"),
    "\n",
    include_str!("wind.wgsl"),
    "\n",
    include_str!("shadow.wgsl"),
);
pub const PARTICLES: &str = concat!(
    include_str!("common.wgsl"),
    "\n",
    include_str!("particles.wgsl")
);

pub fn obscurance(msaa: u32) -> std::borrow::Cow<'static, str> {
    let src = concat!(include_str!("common.wgsl"), "\n", include_str!("obscurance.wgsl"));
    if msaa > 1 {
        src.into()
    } else {
        src.replace("texture_depth_multisampled_2d", "texture_depth_2d")
            .into()
    }
}
