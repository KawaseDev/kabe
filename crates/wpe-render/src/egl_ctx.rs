use std::cell::Cell;
use std::ffi::{CStr, c_void};
use std::os::fd::AsRawFd;
use std::sync::Arc;

use anyhow::{Context, Result, anyhow, bail};
use glow::HasContext;
use khronos_egl as egl;
use tracing::{debug, info, warn};
use wpe_video::DmaBufFrame;

// EGL platform & extension constants
const EGL_PLATFORM_WAYLAND_KHR: egl::Enum = 0x31D8;
const EGL_PLATFORM_SURFACELESS_MESA: egl::Enum = 0x31DD;

const EGL_CONTEXT_MAJOR_VERSION_KHR: egl::Int = 0x3098;
const EGL_CONTEXT_MINOR_VERSION_KHR: egl::Int = 0x30FB;
const EGL_CONTEXT_OPENGL_PROFILE_MASK_KHR: egl::Int = 0x30FD;
const EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT_KHR: egl::Int = 0x0000_0001;

// EGL_EXT_image_dma_buf_import / modifiers constants
const EGL_LINUX_DMA_BUF_EXT: u32 = 0x3270;
const EGL_WIDTH: egl::Int = 0x3057;
const EGL_HEIGHT: egl::Int = 0x3056;
const EGL_LINUX_DRM_FOURCC_EXT: egl::Int = 0x3271;
const EGL_DMA_BUF_PLANE0_FD_EXT: egl::Int = 0x3272;
const EGL_DMA_BUF_PLANE0_OFFSET_EXT: egl::Int = 0x3273;
const EGL_DMA_BUF_PLANE0_PITCH_EXT: egl::Int = 0x3274;
const EGL_DMA_BUF_PLANE1_FD_EXT: egl::Int = 0x3275;
const EGL_DMA_BUF_PLANE1_OFFSET_EXT: egl::Int = 0x3276;
const EGL_DMA_BUF_PLANE1_PITCH_EXT: egl::Int = 0x3277;
const EGL_DMA_BUF_PLANE2_FD_EXT: egl::Int = 0x3278;
const EGL_DMA_BUF_PLANE2_OFFSET_EXT: egl::Int = 0x3279;
const EGL_DMA_BUF_PLANE2_PITCH_EXT: egl::Int = 0x327A;
const EGL_DMA_BUF_PLANE3_FD_EXT: egl::Int = 0x3440;
const EGL_DMA_BUF_PLANE3_OFFSET_EXT: egl::Int = 0x3441;
const EGL_DMA_BUF_PLANE3_PITCH_EXT: egl::Int = 0x3442;
const EGL_DMA_BUF_PLANE0_MODIFIER_LO_EXT: egl::Int = 0x3443;
const EGL_DMA_BUF_PLANE0_MODIFIER_HI_EXT: egl::Int = 0x3444;
const EGL_DMA_BUF_PLANE1_MODIFIER_LO_EXT: egl::Int = 0x3445;
const EGL_DMA_BUF_PLANE1_MODIFIER_HI_EXT: egl::Int = 0x3446;
const EGL_DMA_BUF_PLANE2_MODIFIER_LO_EXT: egl::Int = 0x3447;
const EGL_DMA_BUF_PLANE2_MODIFIER_HI_EXT: egl::Int = 0x3448;
const EGL_DMA_BUF_PLANE3_MODIFIER_LO_EXT: egl::Int = 0x3449;
const EGL_DMA_BUF_PLANE3_MODIFIER_HI_EXT: egl::Int = 0x344A;

const DRM_FORMAT_MOD_INVALID: u64 = 0x00FF_FFFF_FFFF_FFFF;
const GL_TEXTURE_EXTERNAL_OES: u32 = 0x8D65;

type EglGetPlatformDisplayExtFn =
    unsafe extern "C" fn(egl::Enum, *mut c_void, *const egl::Int) -> egl::EGLDisplay;
type EglCreateImageKhrFn = unsafe extern "C" fn(
    egl::EGLDisplay,
    egl::EGLContext,
    u32,
    *mut c_void,
    *const egl::Int,
) -> *mut c_void;
type EglDestroyImageKhrFn = unsafe extern "C" fn(egl::EGLDisplay, *mut c_void) -> egl::Boolean;
type GlEglImageTargetTexture2dOesFn = unsafe extern "C" fn(u32, *mut c_void);

/// Target EGL surface descriptor for rendering or presentation.
#[derive(Debug, Clone, Copy)]
pub enum EglSurfaceTarget {
    Surfaceless,
    Window(egl::Surface),
    PBuffer(egl::Surface),
}

/// Zero-copy DMABUF texture imported via `EGL_EXT_image_dma_buf_import`.
#[derive(Debug)]
pub struct ImportedDmaBuf {
    pub texture: glow::Texture,
    pub egl_image: *mut c_void,
    pub target: u32,
    pub width: u32,
    pub height: u32,
}

/// Cloneable, zero-lifetime handle for importing VA-API DMABUF frames directly into
/// OpenGL `GL_TEXTURE_2D` via `EGL_EXT_image_dma_buf_import` + `GL_OES_EGL_image`.
#[derive(Clone)]
pub struct EglDmaBufImporter {
    _egl: Arc<egl::DynamicInstance<egl::EGL1_4>>,
    display_ptr: *mut c_void,
    egl_create_image_khr: EglCreateImageKhrFn,
    egl_destroy_image_khr: EglDestroyImageKhrFn,
    gl_egl_image_target_tex2d: GlEglImageTargetTexture2dOesFn,
}

impl std::fmt::Debug for EglDmaBufImporter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EglDmaBufImporter")
            .field("display_ptr", &self.display_ptr)
            .finish()
    }
}

impl EglDmaBufImporter {
    /// Import a single-plane RGB VA-API DMABUF frame (e.g. `XR24` / `AR24`) directly into
    /// an existing OpenGL `GL_TEXTURE_2D` texture object without any CPU copy or mipmap gen.
    ///
    /// Returns the newly created `EGLImageKHR` handle on success. Callers MUST keep both
    /// the returned `EGLImageKHR` and the backing [`DmaBufFrame`] alive while the GPU may
    /// sample from `tex`, and destroy the previous image via [`Self::destroy_image`] only
    /// AFTER a new image has been bound (or the texture has been deleted).
    pub fn import_dmabuf_into_tex2d(
        &self,
        gl: &glow::Context,
        tex: glow::Texture,
        dmabuf: &DmaBufFrame,
        flags: wpe_formats::TexFlags,
    ) -> Result<*mut c_void> {
        if dmabuf.planes.len() != 1 || dmabuf.fds.is_empty() {
            bail!(
                "GL_TEXTURE_2D DMABUF import requires single-plane RGB format (got fourcc={}, planes={})",
                dmabuf.fourcc_str(),
                dmabuf.planes.len()
            );
        }

        let attrs = build_dmabuf_egl_attrs(dmabuf)?;
        let egl_image = unsafe {
            (self.egl_create_image_khr)(
                self.display_ptr,
                std::ptr::null_mut(),
                EGL_LINUX_DMA_BUF_EXT,
                std::ptr::null_mut(),
                attrs.as_ptr(),
            )
        };
        if egl_image.is_null() {
            bail!(
                "eglCreateImageKHR(EGL_LINUX_DMA_BUF_EXT, fourcc={}) failed",
                dmabuf.fourcc_str()
            );
        }

        let wrap = if flags.contains(wpe_formats::TexFlags::CLAMP_UVS_BORDER) {
            glow::CLAMP_TO_BORDER as i32
        } else if flags.contains(wpe_formats::TexFlags::CLAMP_UVS) {
            glow::CLAMP_TO_EDGE as i32
        } else {
            glow::REPEAT as i32
        };
        let filter = if flags.contains(wpe_formats::TexFlags::NO_INTERPOLATION) {
            glow::NEAREST as i32
        } else {
            glow::LINEAR as i32
        };

        unsafe {
            while gl.get_error() != glow::NO_ERROR {}
            gl.bind_texture(glow::TEXTURE_2D, Some(tex));
            gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MAX_LEVEL, 0);
            gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MIN_FILTER, filter);
            gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MAG_FILTER, filter);
            gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_WRAP_S, wrap);
            gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_WRAP_T, wrap);
            (self.gl_egl_image_target_tex2d)(glow::TEXTURE_2D, egl_image);
            let err = gl.get_error();
            gl.bind_texture(glow::TEXTURE_2D, None);
            if err != glow::NO_ERROR {
                (self.egl_destroy_image_khr)(self.display_ptr, egl_image);
                bail!(
                    "glEGLImageTargetTexture2DOES(GL_TEXTURE_2D, fourcc={}) failed with GL error 0x{err:x}",
                    dmabuf.fourcc_str()
                );
            }
        }

        Ok(egl_image)
    }

    /// Destroy an `EGLImageKHR` handle returned by [`Self::import_dmabuf_into_tex2d`].
    pub fn destroy_image(&self, egl_image: *mut c_void) {
        if !egl_image.is_null() {
            unsafe {
                (self.egl_destroy_image_khr)(self.display_ptr, egl_image);
            }
        }
    }
}

/// OpenGL 4.5+ Core EGL context manager supporting both Wayland window surfaces
/// and surfaceless/headless offscreen rendering.
pub struct EglContext {
    egl: Arc<egl::DynamicInstance<egl::EGL1_4>>,
    display: egl::Display,
    config: egl::Config,
    context: egl::Context,
    fallback_pbuffer: Option<egl::Surface>,
    surfaceless: bool,
    /// Bound window surface, `None` while surfaceless.
    current: Cell<Option<egl::Surface>>,
    gl: Arc<glow::Context>,
    egl_create_image_khr: Option<EglCreateImageKhrFn>,
    egl_destroy_image_khr: Option<EglDestroyImageKhrFn>,
    gl_egl_image_target_tex2d: Option<GlEglImageTargetTexture2dOesFn>,
}

impl EglContext {
    /// Create a desktop OpenGL 4.5+ Core EGL context attached to a Wayland `wl_display`.
    /// Supports surfaceless (`EGL_NO_SURFACE`) offscreen rendering plus zero-stall
    /// per-monitor `wl_egl_window` presentation.
    pub fn new_wayland(wl_display: *mut libc::c_void) -> Result<Self> {
        if wl_display.is_null() {
            bail!("wl_display pointer is null");
        }
        let egl_inst = load_egl()?;
        let display = get_platform_display(&egl_inst, EGL_PLATFORM_WAYLAND_KHR, wl_display)
            .or_else(|_| unsafe {
                egl_inst
                    .get_display(wl_display)
                    .ok_or_else(|| anyhow!("eglGetDisplay(wl_display) returned null"))
            })?;

        Self::init_with_display(egl_inst, display, true)
    }

    /// Create a headless OpenGL 4.5+ Core EGL context using `EGL_PLATFORM_SURFACELESS_MESA`
    /// with automatic fallback to `EGL_DEFAULT_DISPLAY` + 1x1 PBuffer.
    pub fn new_headless() -> Result<Self> {
        let egl_inst = load_egl()?;

        // 1. Prefer EGL_PLATFORM_SURFACELESS_MESA (no Wayland/X11 dependency at all).
        if let Ok(display) = get_platform_display(
            &egl_inst,
            EGL_PLATFORM_SURFACELESS_MESA,
            egl::DEFAULT_DISPLAY,
        ) {
            match Self::init_with_display(egl_inst, display, false) {
                Ok(ctx) => return Ok(ctx),
                Err(err) => {
                    warn!(error = %err, "EGL_PLATFORM_SURFACELESS_MESA init failed; trying default display");
                }
            }
        }

        // 2. Fallback: reload EGL instance and try EGL_DEFAULT_DISPLAY + PBuffer.
        let egl_inst = load_egl()?;
        let display = unsafe {
            egl_inst
                .get_display(egl::DEFAULT_DISPLAY)
                .ok_or_else(|| anyhow!("eglGetDisplay(EGL_DEFAULT_DISPLAY) returned null"))?
        };
        Self::init_with_display(egl_inst, display, false)
    }

    fn init_with_display(
        egl_inst: egl::DynamicInstance<egl::EGL1_4>,
        display: egl::Display,
        for_window: bool,
    ) -> Result<Self> {
        let (major, minor) = egl_inst
            .initialize(display)
            .context("eglInitialize failed")?;
        debug!(egl_major = major, egl_minor = minor, "initialized EGL");

        egl_inst
            .bind_api(egl::OPENGL_API)
            .context("eglBindAPI(EGL_OPENGL_API) failed")?;

        let exts = egl_inst
            .query_string(Some(display), egl::EXTENSIONS)
            .ok()
            .and_then(|c| c.to_str().ok())
            .unwrap_or("")
            .to_string();
        let has_surfaceless = exts.split_whitespace().any(|e| e == "EGL_KHR_surfaceless_context");

        let config = choose_gl_config(&egl_inst, display, for_window)?;
        let context = create_core_context(&egl_inst, display, config)?;

        // Try surfaceless make_current first if supported; otherwise create a 1x1 PBuffer.
        let (surfaceless, fallback_pbuffer) = if has_surfaceless
            && egl_inst
                .make_current(display, None, None, Some(context))
                .is_ok()
        {
            (true, None)
        } else {
            let pbuf_attribs = [egl::WIDTH, 1, egl::HEIGHT, 1, egl::NONE];
            let pbuf = egl_inst
                .create_pbuffer_surface(display, config, &pbuf_attribs)
                .context("failed to create fallback 1x1 EGL PBuffer surface")?;
            egl_inst
                .make_current(display, Some(pbuf), Some(pbuf), Some(context))
                .context("eglMakeCurrent failed with PBuffer surface")?;
            (false, Some(pbuf))
        };

        let gl = unsafe {
            glow::Context::from_loader_function(|name| {
                egl_inst
                    .get_proc_address(name)
                    .map_or(std::ptr::null(), |f| f as *const c_void)
            })
        };

        let gl_version = unsafe { gl.get_parameter_string(glow::VERSION) };
        let gl_renderer = unsafe { gl.get_parameter_string(glow::RENDERER) };
        info!(
            gl_version = %gl_version,
            gl_renderer = %gl_renderer,
            surfaceless,
            "OpenGL Core context ready"
        );

        let egl_create_image_khr = egl_inst
            .get_proc_address("eglCreateImageKHR")
            .map(|f| unsafe { std::mem::transmute::<extern "system" fn(), EglCreateImageKhrFn>(f) });
        let egl_destroy_image_khr = egl_inst
            .get_proc_address("eglDestroyImageKHR")
            .map(|f| unsafe { std::mem::transmute::<extern "system" fn(), EglDestroyImageKhrFn>(f) });
        let gl_egl_image_target_tex2d = egl_inst
            .get_proc_address("glEGLImageTargetTexture2DOES")
            .map(|f| unsafe {
                std::mem::transmute::<extern "system" fn(), GlEglImageTargetTexture2dOesFn>(f)
            });

        Ok(Self {
            egl: Arc::new(egl_inst),
            display,
            config,
            context,
            fallback_pbuffer,
            surfaceless,
            current: Cell::new(None),
            gl: Arc::new(gl),
            egl_create_image_khr,
            egl_destroy_image_khr,
            gl_egl_image_target_tex2d,
        })
    }

    /// Create an EGL window surface from a Wayland `wl_egl_window*`.
    pub fn create_window_surface(&self, wl_egl_window: *mut libc::c_void) -> Result<egl::Surface> {
        if wl_egl_window.is_null() {
            bail!("wl_egl_window pointer is null");
        }
        let surface = unsafe {
            self.egl
                .create_window_surface(self.display, self.config, wl_egl_window, None)
                .context("eglCreateWindowSurface failed")?
        };
        Ok(surface)
    }

    /// Destroy an EGL surface previously created with [`Self::create_window_surface`].
    pub fn destroy_surface(&self, surface: egl::Surface) -> Result<()> {
        if self.current.get() == Some(surface) {
            self.make_current(None)?;
        }
        self.egl
            .destroy_surface(self.display, surface)
            .context("eglDestroySurface failed")
    }

    /// Make this context current on `surface` (or surfaceless/fallback PBuffer when `None`).
    /// Also sets `eglSwapInterval(0)` when binding a window surface so multi-monitor pacing
    /// is never blocked by EGL driver swap waits.
    pub fn make_current(&self, surface: Option<egl::Surface>) -> Result<()> {
        // surfaceless is always bound again, another context may have been current in between
        if surface.is_some() && self.current.get() == surface {
            return Ok(());
        }
        let target = match surface {
            Some(s) => Some(s),
            None if self.surfaceless => None,
            None => self.fallback_pbuffer,
        };
        self.egl
            .make_current(self.display, target, target, Some(self.context))
            .context("eglMakeCurrent failed")?;
        self.current.set(surface);
        if surface.is_some() {
            let _ = self.egl.swap_interval(self.display, 0);
        }
        Ok(())
    }

    /// Swap buffers for a window surface with zero-block swap interval (`0`).
    pub fn swap_buffers(&self, surface: egl::Surface) -> Result<()> {
        self.egl
            .swap_buffers(self.display, surface)
            .context("eglSwapBuffers failed")
    }

    /// Block until the GPU is done, only for offline measuring.
    pub fn finish(&self) {
        unsafe { glow::HasContext::finish(&*self.gl) };
    }

    /// Access the shared OpenGL 4.5+ Core (`glow`) context.
    pub fn gl(&self) -> &Arc<glow::Context> {
        &self.gl
    }

    /// Whether surfaceless (`EGL_NO_SURFACE`) rendering is active.
    pub fn is_surfaceless(&self) -> bool {
        self.surfaceless
    }

    /// Return a cloneable zero-copy DMABUF -> `EGLImageKHR` -> `GL_TEXTURE_2D` importer
    /// when the active EGL/OpenGL driver exposes `eglCreateImageKHR`, `eglDestroyImageKHR`,
    /// and `glEGLImageTargetTexture2DOES`.
    pub fn dmabuf_importer(&self) -> Option<EglDmaBufImporter> {
        Some(EglDmaBufImporter {
            _egl: Arc::clone(&self.egl),
            display_ptr: self.display.as_ptr(),
            egl_create_image_khr: self.egl_create_image_khr?,
            egl_destroy_image_khr: self.egl_destroy_image_khr?,
            gl_egl_image_target_tex2d: self.gl_egl_image_target_tex2d?,
        })
    }

    /// Import a VA-API zero-copy DMABUF frame into an OpenGL texture using
    /// `eglCreateImageKHR(EGL_LINUX_DMA_BUF_EXT)` + `glEGLImageTargetTexture2DOES`.
    ///
    /// Returns `Err` if DMABUF EGL image import is unsupported on the active driver/format,
    /// allowing callers to cleanly fall back to RGBA texture upload.
    pub fn import_dmabuf_texture(
        &self,
        dmabuf: &DmaBufFrame,
        existing_tex: Option<glow::Texture>,
        use_external_oes: bool,
    ) -> Result<ImportedDmaBuf> {
        let create_image = self
            .egl_create_image_khr
            .ok_or_else(|| anyhow!("eglCreateImageKHR unavailable"))?;
        let target_tex2d = self
            .gl_egl_image_target_tex2d
            .ok_or_else(|| anyhow!("glEGLImageTargetTexture2DOES unavailable"))?;

        let attrs = build_dmabuf_egl_attrs(dmabuf)?;

        let egl_image = unsafe {
            create_image(
                self.display.as_ptr(),
                std::ptr::null_mut(),
                EGL_LINUX_DMA_BUF_EXT,
                std::ptr::null_mut(),
                attrs.as_ptr(),
            )
        };
        if egl_image.is_null() {
            bail!(
                "eglCreateImageKHR(EGL_LINUX_DMA_BUF_EXT, fourcc={}) failed",
                dmabuf.fourcc_str()
            );
        }

        let target = if use_external_oes {
            GL_TEXTURE_EXTERNAL_OES
        } else {
            glow::TEXTURE_2D
        };

        let tex = match existing_tex {
            Some(t) => t,
            None => unsafe {
                self.gl
                    .create_texture()
                    .map_err(|e| anyhow!("glCreateTexture failed: {e}"))?
            },
        };

        unsafe {
            // Drain any stale GL error before checking target upload.
            while self.gl.get_error() != glow::NO_ERROR {}
            self.gl.bind_texture(target, Some(tex));
            self.gl
                .tex_parameter_i32(target, glow::TEXTURE_MIN_FILTER, glow::LINEAR as i32);
            self.gl
                .tex_parameter_i32(target, glow::TEXTURE_MAG_FILTER, glow::LINEAR as i32);
            self.gl
                .tex_parameter_i32(target, glow::TEXTURE_WRAP_S, glow::CLAMP_TO_EDGE as i32);
            self.gl
                .tex_parameter_i32(target, glow::TEXTURE_WRAP_T, glow::CLAMP_TO_EDGE as i32);
            target_tex2d(target, egl_image);
            let err = self.gl.get_error();
            self.gl.bind_texture(target, None);
            if err != glow::NO_ERROR {
                if existing_tex.is_none() {
                    self.gl.delete_texture(tex);
                }
                if let Some(destroy) = self.egl_destroy_image_khr {
                    destroy(self.display.as_ptr(), egl_image);
                }
                bail!("glEGLImageTargetTexture2DOES failed with GL error 0x{err:x}");
            }
        }

        Ok(ImportedDmaBuf {
            texture: tex,
            egl_image,
            target,
            width: dmabuf.width,
            height: dmabuf.height,
        })
    }

    /// Destroy an `EGLImageKHR` handle returned by [`Self::import_dmabuf_texture`].
    pub fn destroy_dmabuf_image(&self, egl_image: *mut c_void) {
        if !egl_image.is_null() {
            if let Some(destroy) = self.egl_destroy_image_khr {
                unsafe {
                    destroy(self.display.as_ptr(), egl_image);
                }
            }
        }
    }
}

impl Drop for EglContext {
    fn drop(&mut self) {
        let _ = self.egl.make_current(self.display, None, None, None);
        if let Some(pbuf) = self.fallback_pbuffer.take() {
            let _ = self.egl.destroy_surface(self.display, pbuf);
        }
        let _ = self.egl.destroy_context(self.display, self.context);
        let _ = self.egl.terminate(self.display);
    }
}

fn build_dmabuf_egl_attrs(dmabuf: &DmaBufFrame) -> Result<Vec<egl::Int>> {
    if dmabuf.planes.is_empty() || dmabuf.fds.is_empty() {
        bail!("DMABUF frame has no planes/fds");
    }

    const PLANE_KEYS: [(egl::Int, egl::Int, egl::Int, egl::Int, egl::Int); 4] = [
        (
            EGL_DMA_BUF_PLANE0_FD_EXT,
            EGL_DMA_BUF_PLANE0_OFFSET_EXT,
            EGL_DMA_BUF_PLANE0_PITCH_EXT,
            EGL_DMA_BUF_PLANE0_MODIFIER_LO_EXT,
            EGL_DMA_BUF_PLANE0_MODIFIER_HI_EXT,
        ),
        (
            EGL_DMA_BUF_PLANE1_FD_EXT,
            EGL_DMA_BUF_PLANE1_OFFSET_EXT,
            EGL_DMA_BUF_PLANE1_PITCH_EXT,
            EGL_DMA_BUF_PLANE1_MODIFIER_LO_EXT,
            EGL_DMA_BUF_PLANE1_MODIFIER_HI_EXT,
        ),
        (
            EGL_DMA_BUF_PLANE2_FD_EXT,
            EGL_DMA_BUF_PLANE2_OFFSET_EXT,
            EGL_DMA_BUF_PLANE2_PITCH_EXT,
            EGL_DMA_BUF_PLANE2_MODIFIER_LO_EXT,
            EGL_DMA_BUF_PLANE2_MODIFIER_HI_EXT,
        ),
        (
            EGL_DMA_BUF_PLANE3_FD_EXT,
            EGL_DMA_BUF_PLANE3_OFFSET_EXT,
            EGL_DMA_BUF_PLANE3_PITCH_EXT,
            EGL_DMA_BUF_PLANE3_MODIFIER_LO_EXT,
            EGL_DMA_BUF_PLANE3_MODIFIER_HI_EXT,
        ),
    ];

    let mut attrs: Vec<egl::Int> = Vec::with_capacity(6 + dmabuf.planes.len() * 10 + 1);
    attrs.extend_from_slice(&[
        EGL_WIDTH,
        dmabuf.width as egl::Int,
        EGL_HEIGHT,
        dmabuf.height as egl::Int,
        EGL_LINUX_DRM_FOURCC_EXT,
        dmabuf.fourcc as egl::Int,
    ]);

    for (idx, plane) in dmabuf.planes.iter().take(4).enumerate() {
        let Some(fd) = dmabuf.fds.get(plane.fd_index) else {
            bail!(
                "DMABUF plane {idx} fd_index {} out of bounds",
                plane.fd_index
            );
        };
        let (k_fd, k_off, k_pitch, k_mod_lo, k_mod_hi) = PLANE_KEYS[idx];
        attrs.extend_from_slice(&[
            k_fd,
            fd.as_raw_fd(),
            k_off,
            plane.offset as egl::Int,
            k_pitch,
            plane.stride as egl::Int,
        ]);
        if plane.modifier != DRM_FORMAT_MOD_INVALID {
            attrs.extend_from_slice(&[
                k_mod_lo,
                (plane.modifier & 0xFFFF_FFFF) as egl::Int,
                k_mod_hi,
                (plane.modifier >> 32) as egl::Int,
            ]);
        }
    }
    attrs.push(egl::NONE);
    Ok(attrs)
}

fn load_egl() -> Result<egl::DynamicInstance<egl::EGL1_4>> {
    unsafe { egl::DynamicInstance::<egl::EGL1_4>::load_required() }
        .context("failed to dynamically load libEGL.so.1")
}

fn get_platform_display(
    egl_inst: &egl::DynamicInstance<egl::EGL1_4>,
    platform: egl::Enum,
    native_display: *mut c_void,
) -> Result<egl::Display> {
    let proc = egl_inst
        .get_proc_address("eglGetPlatformDisplayEXT")
        .ok_or_else(|| anyhow!("eglGetPlatformDisplayEXT not available"))?;
    let func: EglGetPlatformDisplayExtFn = unsafe { std::mem::transmute(proc) };
    let raw = unsafe { func(platform, native_display, std::ptr::null()) };
    if raw.is_null() {
        bail!("eglGetPlatformDisplayEXT(0x{platform:x}) returned EGL_NO_DISPLAY");
    }
    Ok(unsafe { egl::Display::from_ptr(raw) })
}

fn choose_gl_config(
    egl_inst: &egl::DynamicInstance<egl::EGL1_4>,
    display: egl::Display,
    for_window: bool,
) -> Result<egl::Config> {
    let surface_bit = if for_window {
        egl::WINDOW_BIT
    } else {
        egl::PBUFFER_BIT
    };

    let candidates: [&[egl::Int]; 3] = [
        &[
            egl::SURFACE_TYPE,
            surface_bit,
            egl::RENDERABLE_TYPE,
            egl::OPENGL_BIT,
            egl::RED_SIZE,
            8,
            egl::GREEN_SIZE,
            8,
            egl::BLUE_SIZE,
            8,
            egl::ALPHA_SIZE,
            8,
            egl::NONE,
        ],
        &[
            egl::RENDERABLE_TYPE,
            egl::OPENGL_BIT,
            egl::RED_SIZE,
            8,
            egl::GREEN_SIZE,
            8,
            egl::BLUE_SIZE,
            8,
            egl::ALPHA_SIZE,
            8,
            egl::NONE,
        ],
        &[
            egl::RENDERABLE_TYPE,
            egl::OPENGL_BIT,
            egl::RED_SIZE,
            8,
            egl::GREEN_SIZE,
            8,
            egl::BLUE_SIZE,
            8,
            egl::NONE,
        ],
    ];

    for attribs in candidates {
        if let Ok(Some(cfg)) = egl_inst.choose_first_config(display, attribs) {
            return Ok(cfg);
        }
    }

    // Last resort: query any OpenGL-capable config.
    let mut all = Vec::new();
    let count = egl_inst
        .get_config_count(display)
        .context("eglGetConfigs(count) failed")?;
    if count > 0 {
        all.reserve(count);
        egl_inst
            .get_configs(display, &mut all)
            .context("eglGetConfigs failed")?;
        if let Some(first) = all.into_iter().next() {
            return Ok(first);
        }
    }

    bail!("no suitable EGL OpenGL config found")
}

fn create_core_context(
    egl_inst: &egl::DynamicInstance<egl::EGL1_4>,
    display: egl::Display,
    config: egl::Config,
) -> Result<egl::Context> {
    const VERSIONS: [(egl::Int, egl::Int); 4] = [(4, 6), (4, 5), (4, 3), (3, 3)];
    let mut last_err = None;
    for (maj, min) in VERSIONS {
        let attribs = [
            EGL_CONTEXT_MAJOR_VERSION_KHR,
            maj,
            EGL_CONTEXT_MINOR_VERSION_KHR,
            min,
            EGL_CONTEXT_OPENGL_PROFILE_MASK_KHR,
            EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT_KHR,
            egl::NONE,
        ];
        match egl_inst.create_context(display, config, None, &attribs) {
            Ok(ctx) => {
                debug!(major = maj, minor = min, "created OpenGL Core EGL context");
                return Ok(ctx);
            }
            Err(e) => {
                last_err = Some(e);
            }
        }
    }
    Err(anyhow!(
        "failed to create OpenGL Core EGL context: {:?}",
        last_err
    ))
}

#[allow(dead_code)]
fn _cstr_lossy(ptr: *const libc::c_char) -> String {
    if ptr.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(ptr) }.to_string_lossy().into_owned()
    }
}
