use ahash::AHashMap;
use anyhow::{Result, anyhow, bail};
use glow::HasContext;

/// An offscreen OpenGL framebuffer paired with its RGBA8 or RGBA16F color texture.
#[derive(Debug, Clone, Copy)]
pub struct Fbo {
    pub fbo: glow::Framebuffer,
    pub tex: glow::Texture,
    pub width: u32,
    pub height: u32,
    pub is_float: bool,
}

impl Fbo {
    /// Allocate a fresh color-only FBO with linear filtering and edge clamping.
    pub fn allocate(gl: &glow::Context, width: u32, height: u32, is_float: bool) -> Result<Self> {
        let w = width.max(1);
        let h = height.max(1);

        unsafe {
            let tex = gl
                .create_texture()
                .map_err(|e| anyhow!("glCreateTexture failed: {e}"))?;
            gl.bind_texture(glow::TEXTURE_2D, Some(tex));

            let (internal_fmt, data_type) = if is_float {
                (glow::RGBA16F as i32, glow::HALF_FLOAT)
            } else {
                (glow::RGBA8 as i32, glow::UNSIGNED_BYTE)
            };

            gl.tex_image_2d(
                glow::TEXTURE_2D,
                0,
                internal_fmt,
                w as i32,
                h as i32,
                0,
                glow::RGBA,
                data_type,
                glow::PixelUnpackData::Slice(None),
            );
            gl.tex_parameter_i32(
                glow::TEXTURE_2D,
                glow::TEXTURE_MIN_FILTER,
                glow::LINEAR as i32,
            );
            gl.tex_parameter_i32(
                glow::TEXTURE_2D,
                glow::TEXTURE_MAG_FILTER,
                glow::LINEAR as i32,
            );
            gl.tex_parameter_i32(
                glow::TEXTURE_2D,
                glow::TEXTURE_WRAP_S,
                glow::CLAMP_TO_EDGE as i32,
            );
            gl.tex_parameter_i32(
                glow::TEXTURE_2D,
                glow::TEXTURE_WRAP_T,
                glow::CLAMP_TO_EDGE as i32,
            );
            gl.bind_texture(glow::TEXTURE_2D, None);

            let fbo = gl
                .create_framebuffer()
                .map_err(|e| anyhow!("glCreateFramebuffer failed: {e}"))?;
            gl.bind_framebuffer(glow::FRAMEBUFFER, Some(fbo));
            gl.framebuffer_texture_2d(
                glow::FRAMEBUFFER,
                glow::COLOR_ATTACHMENT0,
                glow::TEXTURE_2D,
                Some(tex),
                0,
            );
            let status = gl.check_framebuffer_status(glow::FRAMEBUFFER);
            gl.bind_framebuffer(glow::FRAMEBUFFER, None);

            if status != glow::FRAMEBUFFER_COMPLETE {
                gl.delete_framebuffer(fbo);
                gl.delete_texture(tex);
                bail!("FBO ({w}x{h}, float={is_float}) incomplete: status 0x{status:x}");
            }

            Ok(Self {
                fbo,
                tex,
                width: w,
                height: h,
                is_float,
            })
        }
    }

    pub fn set_wrap(&self, gl: &glow::Context, mode: u32) {
        unsafe {
            gl.bind_texture(glow::TEXTURE_2D, Some(self.tex));
            gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_WRAP_S, mode as i32);
            gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_WRAP_T, mode as i32);
        }
    }

    pub fn destroy(self, gl: &glow::Context) {
        unsafe {
            gl.delete_framebuffer(self.fbo);
            gl.delete_texture(self.tex);
        }
    }
}

/// Pooled offscreen framebuffer allocator keyed by `(width, height, is_float)`.
/// Eliminates redundant VRAM allocations and per-layer duplicate FBOs across scenes.
pub struct FboPool {
    idle: AHashMap<(u32, u32, bool), Vec<(Fbo, u64)>>,
    frame_index: u64,
}

impl Default for FboPool {
    fn default() -> Self {
        Self::new()
    }
}

impl FboPool {
    pub fn new() -> Self {
        Self {
            idle: AHashMap::new(),
            frame_index: 0,
        }
    }

    /// Acquire a pooled FBO matching `(width, height, is_float)` or allocate a new one.
    pub fn acquire(
        &mut self,
        gl: &glow::Context,
        width: u32,
        height: u32,
        is_float: bool,
    ) -> Result<Fbo> {
        let w = width.max(1);
        let h = height.max(1);
        let key = (w, h, is_float);
        if let Some(bucket) = self.idle.get_mut(&key) {
            if let Some((fbo, _)) = bucket.pop() {
                return Ok(fbo);
            }
        }
        Fbo::allocate(gl, w, h, is_float)
    }

    /// Return an FBO to the idle pool for reuse on subsequent layers/frames.
    pub fn release(&mut self, fbo: Fbo) {
        let key = (fbo.width, fbo.height, fbo.is_float);
        self.idle
            .entry(key)
            .or_default()
            .push((fbo, self.frame_index));
    }

    /// Advance internal frame clock (call once per rendered frame).
    pub fn next_frame(&mut self) {
        self.frame_index = self.frame_index.wrapping_add(1);
    }

    /// Free idle FBOs that have not been reused within `max_idle_frames` frames.
    pub fn gc_unused(&mut self, gl: &glow::Context, max_idle_frames: u64) {
        let now = self.frame_index;
        self.idle.retain(|_, bucket| {
            let mut i = 0;
            while i < bucket.len() {
                if now.saturating_sub(bucket[i].1) > max_idle_frames {
                    let (fbo, _) = bucket.swap_remove(i);
                    fbo.destroy(gl);
                } else {
                    i += 1;
                }
            }
            !bucket.is_empty()
        });
    }

    /// Destroy all pooled FBOs (call on renderer teardown).
    pub fn destroy_all(&mut self, gl: &glow::Context) {
        for (_, bucket) in self.idle.drain() {
            for (fbo, _) in bucket {
                fbo.destroy(gl);
            }
        }
    }

    /// Total number of currently cached idle FBOs in the pool.
    pub fn pooled_count(&self) -> usize {
        self.idle.values().map(|v| v.len()).sum()
    }
}

/// Smart effect FBO sizing helper:
/// - Clamps base layer dimensions to `min(layer_size, scene_render_size)` so oversized 4K/8K
///   textures never burn fillrate offscreen.
/// - Applies WE's `effect.json` FBO `scale` divisor (`scale=2` -> half-res, `scale=4` -> quarter-res).
/// - Automatically scales blur/bloom/godray/water passes by `min(perf_effect_scale, 0.5)` and
///   applies adaptive GPU budget scaling `dynamic_scale` when frames approach budget.
#[allow(clippy::too_many_arguments)]
pub fn compute_effect_fbo_size(
    layer_w: u32,
    layer_h: u32,
    scene_w: u32,
    scene_h: u32,
    fbo_scale_divisor: f32,
    perf_effect_scale: f32,
    is_blur_or_bloom: bool,
    dynamic_scale: f32,
) -> (u32, u32) {
    let base_w = layer_w.min(scene_w).max(1) as f32;
    let base_h = layer_h.min(scene_h).max(1) as f32;

    let div = if fbo_scale_divisor.is_finite() && fbo_scale_divisor > 0.0 {
        fbo_scale_divisor.max(1.0)
    } else {
        1.0
    };

    let dyn_s = if dynamic_scale.is_finite() {
        dynamic_scale.clamp(0.25, 1.0)
    } else {
        1.0
    };

    let perf_s = if perf_effect_scale.is_finite() {
        perf_effect_scale.clamp(0.25, 1.0)
    } else {
        1.0
    };

    let scale_mult = if is_blur_or_bloom {
        perf_s.min(0.5) * dyn_s
    } else if div <= 1.01 {
        // Non-blur full-res effect passes respect perf_effect_scale & adaptive dynamic scaling.
        (perf_s.max(0.75) * dyn_s).min(1.0)
    } else {
        dyn_s
    };

    let out_w = ((base_w / div) * scale_mult).round().max(1.0) as u32;
    let out_h = ((base_h / div) * scale_mult).round().max(1.0) as u32;
    (out_w.min(scene_w.max(1)), out_h.min(scene_h.max(1)))
}
