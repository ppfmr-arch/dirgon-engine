struct SkinIn {
    @location(8) joints: vec4<u32>,
    @location(9) weights: vec4<f32>,
};

// Most of a dressed character follows one bone. Keep all four influences at seams.
fn skin_matrix(base: u32, s: SkinIn) -> mat4x4<f32> {
    let joint = joint_palette[base + s.joints.x];
    if all(s.weights == vec4<f32>(1., 0., 0., 0.)) {
        return joint;
    }
    let pair = joint * s.weights.x + joint_palette[base + s.joints.y] * s.weights.y;
    if all(s.weights.zw == vec2<f32>(0.)) {
        return pair;
    }
    return pair + joint_palette[base + s.joints.z] * s.weights.z
                + joint_palette[base + s.joints.w] * s.weights.w;
}
