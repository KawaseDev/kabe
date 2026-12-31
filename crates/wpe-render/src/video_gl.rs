//! Shows CPU decoded video by uploading its YUV planes and converting them in the shader.

use std::sync::Arc;

use anyhow::{Result, anyhow};
use glam::{Mat3, Vec2, Vec3};
use glow::HasContext;
use wpe_core::ScalingMode;
use wpe_video::YuvFrame;

use crate::shader_gl::GlProgram;

const VERT: &str = r#"#version 450 core
uniform vec2 u_UvScale;
out vec2 v_Uv;
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    v_Uv = (vec2(p.x, 1.0 - p.y) - 0.5) * u_UvScale + 0.5;
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
"#;

const FRAG: &str = r#"#version 450 core
uniform sampler2D g_Texture0;
uniform sampler2D g_Texture1;
uniform sampler2D g_Texture2;
uniform mat3 u_YuvToRgb;
uniform vec3 u_Offset;
uniform vec2 u_ChromaShift;
uniform int u_Nv12;
in vec2 v_Uv;
out vec4 o_Color;
void main() {
    if (v_Uv != clamp(v_Uv, 0.0, 1.0)) {
        o_Color = vec4(0.0, 0.0, 0.0, 1.0);
        return;
    }
    vec2 chroma = v_Uv + u_ChromaShift;
    vec2 uv = texture(g_Texture1, chroma).rg;
    if (u_Nv12 == 0) {
        uv.y = texture(g_Texture2, chroma).r;
    }
    o_Color = vec4(u_YuvToRgb * (vec3(texture(g_Texture0, v_Uv).r, uv) - u_Offset), 1.0);
}
"#;

pub struct YuvPresenter {
    gl: Arc<glow::Context>,
    program: GlProgram,
    vao: glow::VertexArray,
    planes: [glow::Texture; 3],
    /// Size and plane count the textures are allocated for.
    layout: (u32, u32, usize),
    yuv_to_rgb: Mat3,
    offset: Vec3,
}

impl YuvPresenter {
    pub fn new(gl: Arc<glow::Context>) -> Result<Self> {
        let program = GlProgram::compile_builtin(&gl, VERT, FRAG)?;
        let create = || unsafe { gl.create_texture() }.map_err(|e| anyhow!("create video texture: {e}"));
        let planes = [create()?, create()?, create()?];
        let vao = unsafe { gl.create_vertex_array() }.map_err(|e| anyhow!("create video VAO: {e}"))?;
        Ok(Self {
            gl,
            program,
            vao,
            planes,
            layout: (0, 0, 0),
            yuv_to_rgb: Mat3::IDENTITY,
            offset: Vec3::ZERO,
        })
    }

    pub fn upload(&mut self, frame: &YuvFrame<'_>) {
        let gl = &self.gl;
        let layout = (frame.width, frame.height, frame.planes.len());
        unsafe {
            gl.active_texture(glow::TEXTURE0);
            gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 1);
            for (i, (bytes, stride)) in frame.planes.iter().enumerate() {
                let two_channels = i == 1 && frame.planes.len() == 2;
                let (internal, format, texel) = if two_channels {
                    (glow::RG8, glow::RG, 2)
                } else {
                    (glow::R8, glow::RED, 1)
                };
                let shrink = if i == 0 { 1 } else { 2 };
                let (w, h) = (frame.width.div_ceil(shrink) as i32, frame.height.div_ceil(shrink) as i32);

                gl.bind_texture(glow::TEXTURE_2D, Some(self.planes[i]));
                if self.layout != layout {
                    for (name, value) in [
                        (glow::TEXTURE_MIN_FILTER, glow::LINEAR),
                        (glow::TEXTURE_MAG_FILTER, glow::LINEAR),
                        (glow::TEXTURE_WRAP_S, glow::CLAMP_TO_EDGE),
                        (glow::TEXTURE_WRAP_T, glow::CLAMP_TO_EDGE),
                        (glow::TEXTURE_MAX_LEVEL, 0),
                    ] {
                        gl.tex_parameter_i32(glow::TEXTURE_2D, name, value as i32);
                    }
                    gl.tex_image_2d(
                        glow::TEXTURE_2D,
                        0,
                        internal as i32,
                        w,
                        h,
                        0,
                        format,
                        glow::UNSIGNED_BYTE,
                        glow::PixelUnpackData::Slice(None),
                    );
                }
                gl.pixel_store_i32(glow::UNPACK_ROW_LENGTH, (stride / texel) as i32);
                gl.tex_sub_image_2d(
                    glow::TEXTURE_2D,
                    0,
                    0,
                    0,
                    w,
                    h,
                    format,
                    glow::UNSIGNED_BYTE,
                    glow::PixelUnpackData::Slice(Some(bytes)),
                );
            }
            gl.pixel_store_i32(glow::UNPACK_ROW_LENGTH, 0);
            gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 4);
            gl.bind_texture(glow::TEXTURE_2D, None);
        }
        self.layout = layout;
        (self.yuv_to_rgb, self.offset) = yuv_to_rgb(frame.matrix, frame.full_range);
    }

    /// Draw the last uploaded frame into the current window surface.
    pub fn draw(&self, dst_w: u32, dst_h: u32, scaling: ScalingMode) {
        let (width, height, planes) = self.layout;
        let gl = &self.gl;
        unsafe {
            gl.bind_framebuffer(glow::FRAMEBUFFER, None);
            gl.viewport(0, 0, dst_w as i32, dst_h as i32);
            gl.disable(glow::BLEND);
            gl.disable(glow::DEPTH_TEST);
            for (i, tex) in self.planes.iter().enumerate() {
                gl.active_texture(glow::TEXTURE0 + i as u32);
                gl.bind_texture(glow::TEXTURE_2D, Some(*tex));
            }
            self.program.bind(gl);
            self.program.set_vec2(gl, "u_UvScale", uv_scale((width, height), (dst_w, dst_h), scaling));
            self.program.set_mat3(gl, "u_YuvToRgb", &self.yuv_to_rgb);
            self.program.set_vec3(gl, "u_Offset", self.offset);
            // chroma samples sit on the left luma sample of each pair, not between them
            self.program.set_vec2(gl, "u_ChromaShift", Vec2::new(0.5 / width.max(1) as f32, 0.0));
            self.program.set_i32(gl, "u_Nv12", i32::from(planes == 2));
            gl.bind_vertex_array(Some(self.vao));
            gl.draw_arrays(glow::TRIANGLES, 0, 3);
            gl.bind_vertex_array(None);
        }
    }
}

impl Drop for YuvPresenter {
    fn drop(&mut self) {
        unsafe {
            for tex in self.planes {
                self.gl.delete_texture(tex);
            }
            self.gl.delete_vertex_array(self.vao);
            self.gl.delete_program(self.program.program);
        }
    }
}

fn uv_scale(src: (u32, u32), dst: (u32, u32), scaling: ScalingMode) -> Vec2 {
    let aspect = |(w, h): (u32, u32)| w.max(1) as f32 / h.max(1) as f32;
    let ratio = aspect(dst) / aspect(src);
    match scaling {
        ScalingMode::Stretch => Vec2::ONE,
        ScalingMode::Fit => Vec2::new(ratio.max(1.0), (1.0 / ratio).max(1.0)),
        ScalingMode::Fill | ScalingMode::Default => Vec2::new(ratio.min(1.0), (1.0 / ratio).min(1.0)),
    }
}

/// Matrix and offset for `rgb = matrix * (yuv - offset)` on 0..1 samples.
fn yuv_to_rgb(matrix: i32, full_range: bool) -> (Mat3, Vec3) {
    let (kr, kb) = match matrix {
        601 => (0.299, 0.114),
        2020 => (0.2627, 0.0593),
        _ => (0.2126, 0.0722),
    };
    let kg = 1.0 - kr - kb;
    let (black, y_gain, c_gain) = if full_range {
        (0.0, 1.0, 1.0)
    } else {
        (16.0 / 255.0, 255.0 / 219.0, 255.0 / 224.0)
    };
    let (cb, cr) = (2.0 * (1.0 - kb) * c_gain, 2.0 * (1.0 - kr) * c_gain);
    let m = Mat3::from_cols(
        Vec3::splat(y_gain),
        Vec3::new(0.0, -cb * kb / kg, cb),
        Vec3::new(cr, -cr * kr / kg, 0.0),
    );
    (m, Vec3::new(black, 128.0 / 255.0, 128.0 / 255.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn yuv_matrix_maps_reference_colours() {
        // limited range BT.709 red, green, blue and white
        for (yuv, rgb) in [
            ([63.0, 102.0, 240.0], Vec3::X),
            ([173.0, 42.0, 26.0], Vec3::Y),
            ([32.0, 240.0, 118.0], Vec3::Z),
            ([235.0, 128.0, 128.0], Vec3::ONE),
        ] {
            let (m, offset) = yuv_to_rgb(709, false);
            let got = m * (Vec3::from(yuv) / 255.0 - offset);
            assert!((got - rgb).abs().max_element() < 0.01, "{yuv:?} -> {got}");
        }
    }

    #[test]
    fn fill_crops_and_fit_adds_bars() {
        let (src, dst) = ((3240, 2160), (2560, 1440));
        let fill = uv_scale(src, dst, ScalingMode::Fill);
        assert!(fill.x == 1.0 && fill.y < 1.0);
        let fit = uv_scale(src, dst, ScalingMode::Fit);
        assert!(fit.x > 1.0 && fit.y == 1.0);
        assert_eq!(uv_scale(src, dst, ScalingMode::Stretch), Vec2::ONE);
    }
}
