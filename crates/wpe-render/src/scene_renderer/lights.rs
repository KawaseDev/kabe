//! Light uniforms, for the packed layout of the older image shaders and the `g_LPoint_*` arrays
//! the generated `PerformLighting_V1` reads.

use super::*;

pub(super) fn bind_lights(
    gl: &glow::Context,
    prog: &GlProgram,
    scene: &SceneData,
    props: &UserProperties,
    time: f32,
) {
    if prog.has_uniform("g_LightAmbientColor") {
        prog.set_vec3(gl, "g_LightAmbientColor", scene.general.ambient_color.resolve(props));
    }
    if prog.has_uniform("g_LightSkylightColor") {
        prog.set_vec3(gl, "g_LightSkylightColor", scene.general.skylight_color.resolve(props));
    }
    let reads_lights = ["g_LightsPosition", "g_LightsColorPremultiplied", "g_LightsColorRadius", "g_LPoint_Origin"]
        .iter()
        .any(|name| prog.has_uniform(name));
    if !reads_lights {
        return;
    }

    let mut position = [Vec3::ZERO; 4];
    let mut color_radius = [Vec4::ZERO; 4];
    let mut premultiplied = [Vec4::ZERO; 3];
    let mut origin_exponent = [Vec4::ZERO; 4];
    let lights = scene
        .lights
        .iter()
        .filter(|l| l.visible.resolve(props) && l.light.ends_with("point"));
    for (i, l) in lights.take(4).enumerate() {
        let origin = l.origin.resolve_at(props, time);
        let color = l.color.resolve(props) * l.intensity.resolve(props);
        let radius = l.radius.resolve(props).max(1.0);
        position[i] = origin;
        color_radius[i] = color.extend(radius);
        origin_exponent[i] = origin.extend(l.exponent.resolve(props));
        // the falloff is normalized by the radius
        let color = color * radius * radius;
        if i < 3 {
            premultiplied[i] = color.extend(0.0);
        } else {
            // WE packs light 3 RGB into the .w components of slots 0..3
            premultiplied[0].w = color.x;
            premultiplied[1].w = color.y;
            premultiplied[2].w = color.z;
        }
    }
    prog.set_vec3_array(gl, "g_LightsPosition", &position);
    prog.set_vec4_array(gl, "g_LightsColorRadius", &color_radius);
    prog.set_vec4_array(gl, "g_LightsColorPremultiplied", &premultiplied);
    prog.set_vec4_array(gl, "g_LPoint_Origin", &origin_exponent);
    prog.set_vec4_array(gl, "g_LPoint_Color", &color_radius);
}
