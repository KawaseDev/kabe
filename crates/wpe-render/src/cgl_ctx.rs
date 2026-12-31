use std::ffi::{CString, c_int, c_void};
use std::sync::Arc;

use anyhow::{Result, anyhow, bail};
use glow::HasContext;
use tracing::info;
use wpe_video::DmaBufFrame;

// macOS CGL constants (OpenGL/CGLTypes.h)
const K_CGL_PFA_ACCELERATED: u32 = 73;
const K_CGL_PFA_ALLOW_OFFLINE_RENDERERS: u32 = 96;
const K_CGL_PFA_OPENGL_PROFILE: u32 = 99;
const K_CGL_PFA_SUPPORTS_AUTOMATIC_GRAPHICS_SWITCHING: u32 = 101;
const K_CGL_OGL_PVERSION_GL4_CORE: u32 = 0x4100;
const K_CGL_OGL_PVERSION_3_2_CORE: u32 = 0x3200;

const GL_TEXTURE_RECTANGLE: u32 = 0x84F5;
const GL_BGRA: u32 = 0x80E1;
const GL_UNSIGNED_INT_8_8_8_8_REV: u32 = 0x8367;

type CGLPixelFormatObj = *mut c_void;
type CGLContextObj = *mut c_void;
type CGLError = i32;

#[link(name = "OpenGL", kind = "framework")]
unsafe extern "C" {
    fn CGLChoosePixelFormat(
        attribs: *const u32,
        pix: *mut CGLPixelFormatObj,
        npix: *mut c_int,
    ) -> CGLError;
    fn CGLDestroyPixelFormat(pix: CGLPixelFormatObj) -> CGLError;
    fn CGLCreateContext(
        pix: CGLPixelFormatObj,
        share: CGLContextObj,
        ctx: *mut CGLContextObj,
    ) -> CGLError;
    fn CGLDestroyContext(ctx: CGLContextObj) -> CGLError;
    fn CGLSetCurrentContext(ctx: CGLContextObj) -> CGLError;
    fn CGLTexImageIOSurface2D(
        ctx: CGLContextObj,
        target: u32,
        internal_format: u32,
        width: c_int,
        height: c_int,
        format: u32,
        type_: u32,
        io_surface: *mut c_void,
        plane: u32,
    ) -> CGLError;
}

/// Target surface descriptor (macOS always renders offscreen via FBO / IOSurface).
#[derive(Debug, Clone, Copy)]
pub enum EglSurfaceTarget {
    Surfaceless,
}

/// Unused on macOS (DMABUF is Linux/VA-API specific; macOS uses IOSurface).
#[derive(Debug)]
pub struct ImportedDmaBuf {
    pub texture: glow::Texture,
    pub egl_image: *mut c_void,
    pub target: u32,
    pub width: u32,
    pub height: u32,
}

/// Placeholder DMABUF importer type on macOS so shared renderer code stays cfg-free.
#[derive(Clone, Debug)]
pub struct EglDmaBufImporter;

impl EglDmaBufImporter {
    pub fn import_dmabuf_into_tex2d(
        &self,
        _gl: &glow::Context,
        _tex: glow::Texture,
        _dmabuf: &DmaBufFrame,
        _flags: wpe_formats::TexFlags,
    ) -> Result<*mut c_void> {
        bail!("DMABUF EGLImage import is not available on macOS")
    }

    pub fn destroy_image(&self, _egl_image: *mut c_void) {}
}

/// macOS OpenGL 4.1 Core CGL context supporting headless offscreen rendering and
/// zero-copy `IOSurface` framebuffer targets (`CGLTexImageIOSurface2D`).
pub struct EglContext {
    ctx: CGLContextObj,
    gl_lib: *mut c_void,
    gl: Arc<glow::Context>,
}

impl EglContext {
    /// Create a hardware-accelerated OpenGL 4.1 Core CGL context on macOS.
    /// Uses automatic graphics switching so dual-GPU Macs stay on the integrated GPU
    /// and Apple Silicon uses Metal-backed OpenGL 4.1 Core.
    pub fn new_headless() -> Result<Self> {
        let mut pix: CGLPixelFormatObj = std::ptr::null_mut();
        let mut npix: c_int = 0;

        let profiles = [
            // Prefer power-efficient OpenGL 4.1 Core with automatic GPU switching.
            &[
                K_CGL_PFA_OPENGL_PROFILE,
                K_CGL_OGL_PVERSION_GL4_CORE,
                K_CGL_PFA_ACCELERATED,
                K_CGL_PFA_ALLOW_OFFLINE_RENDERERS,
                K_CGL_PFA_SUPPORTS_AUTOMATIC_GRAPHICS_SWITCHING,
                0,
            ][..],
            &[
                K_CGL_PFA_OPENGL_PROFILE,
                K_CGL_OGL_PVERSION_GL4_CORE,
                K_CGL_PFA_ACCELERATED,
                K_CGL_PFA_ALLOW_OFFLINE_RENDERERS,
                0,
            ][..],
            &[
                K_CGL_PFA_OPENGL_PROFILE,
                K_CGL_OGL_PVERSION_3_2_CORE,
                K_CGL_PFA_ACCELERATED,
                0,
            ][..],
        ];

        let mut last_err = 0;
        for attrs in profiles {
            let err = unsafe { CGLChoosePixelFormat(attrs.as_ptr(), &mut pix, &mut npix) };
            if err == 0 && !pix.is_null() {
                break;
            }
            last_err = err;
            pix = std::ptr::null_mut();
        }
        if pix.is_null() {
            bail!("CGLChoosePixelFormat failed for OpenGL 4.1 Core (error {last_err})");
        }

        let mut ctx: CGLContextObj = std::ptr::null_mut();
        let err = unsafe { CGLCreateContext(pix, std::ptr::null_mut(), &mut ctx) };
        unsafe {
            CGLDestroyPixelFormat(pix);
        }
        if err != 0 || ctx.is_null() {
            bail!("CGLCreateContext failed (error {err})");
        }

        let err = unsafe { CGLSetCurrentContext(ctx) };
        if err != 0 {
            unsafe {
                CGLDestroyContext(ctx);
            }
            bail!("CGLSetCurrentContext failed (error {err})");
        }

        let fw_path =
            CString::new("/System/Library/Frameworks/OpenGL.framework/OpenGL").unwrap();
        let gl_lib = unsafe { libc::dlopen(fw_path.as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL) };
        if gl_lib.is_null() {
            unsafe {
                CGLSetCurrentContext(std::ptr::null_mut());
                CGLDestroyContext(ctx);
            }
            bail!("failed to dlopen OpenGL.framework");
        }

        let gl = unsafe {
            glow::Context::from_loader_function(|name| {
                let Ok(cname) = CString::new(name) else {
                    return std::ptr::null();
                };
                let sym = libc::dlsym(gl_lib, cname.as_ptr());
                if !sym.is_null() {
                    return sym as *const c_void;
                }
                if let Some(core_name) = name.strip_suffix("EXT") {
                    if let Ok(ccore) = CString::new(core_name) {
                        return libc::dlsym(gl_lib, ccore.as_ptr()) as *const c_void;
                    }
                }
                std::ptr::null()
            })
        };

        let gl_version = unsafe { gl.get_parameter_string(glow::VERSION) };
        let gl_renderer = unsafe { gl.get_parameter_string(glow::RENDERER) };
        info!(
            gl_version = %gl_version,
            gl_renderer = %gl_renderer,
            "macOS OpenGL Core CGL context ready"
        );

        Ok(Self {
            ctx,
            gl_lib,
            gl: Arc::new(gl),
        })
    }

    /// Make this CGL context current on the calling thread.
    pub fn make_current(&self, _surface: Option<()>) -> Result<()> {
        let err = unsafe { CGLSetCurrentContext(self.ctx) };
        if err != 0 {
            bail!("CGLSetCurrentContext failed (error {err})");
        }
        Ok(())
    }

    /// Block until the GPU is done, only for offline measuring.
    pub fn finish(&self) {
        unsafe { glow::HasContext::finish(&*self.gl) };
    }

    /// Access the shared OpenGL 4.1 Core (`glow`) context.
    pub fn gl(&self) -> &Arc<glow::Context> {
        &self.gl
    }

    pub fn is_surfaceless(&self) -> bool {
        true
    }

    pub fn dmabuf_importer(&self) -> Option<EglDmaBufImporter> {
        None
    }

    /// Bind an `IOSurfaceRef` (BGRA8) directly to an OpenGL `GL_TEXTURE_RECTANGLE` object
    /// via `CGLTexImageIOSurface2D`, enabling zero-copy GPU rendering to a CoreAnimation layer.
    pub fn bind_iosurface_to_fbo(
        &self,
        iosurface: *mut c_void,
        width: u32,
        height: u32,
    ) -> Result<(glow::Framebuffer, glow::Texture)> {
        if iosurface.is_null() {
            bail!("IOSurfaceRef is null");
        }
        self.make_current(None)?;
        unsafe {
            let tex = self
                .gl
                .create_texture()
                .map_err(|e| anyhow!("glCreateTexture failed for IOSurface: {e}"))?;
            self.gl.bind_texture(GL_TEXTURE_RECTANGLE, Some(tex));
            let err = CGLTexImageIOSurface2D(
                self.ctx,
                GL_TEXTURE_RECTANGLE,
                glow::RGBA,
                width as c_int,
                height as c_int,
                GL_BGRA,
                GL_UNSIGNED_INT_8_8_8_8_REV,
                iosurface,
                0,
            );
            self.gl.bind_texture(GL_TEXTURE_RECTANGLE, None);
            if err != 0 {
                self.gl.delete_texture(tex);
                bail!("CGLTexImageIOSurface2D({width}x{height}) failed with CGL error {err}");
            }

            let fbo = self
                .gl
                .create_framebuffer()
                .map_err(|e| anyhow!("glCreateFramebuffer failed for IOSurface: {e}"))?;
            self.gl.bind_framebuffer(glow::FRAMEBUFFER, Some(fbo));
            self.gl.framebuffer_texture_2d(
                glow::FRAMEBUFFER,
                glow::COLOR_ATTACHMENT0,
                GL_TEXTURE_RECTANGLE,
                Some(tex),
                0,
            );
            let status = self.gl.check_framebuffer_status(glow::FRAMEBUFFER);
            self.gl.bind_framebuffer(glow::FRAMEBUFFER, None);
            if status != glow::FRAMEBUFFER_COMPLETE {
                self.gl.delete_framebuffer(fbo);
                self.gl.delete_texture(tex);
                bail!("IOSurface FBO ({width}x{height}) incomplete: status 0x{status:x}");
            }
            Ok((fbo, tex))
        }
    }
}

impl Drop for EglContext {
    fn drop(&mut self) {
        unsafe {
            CGLSetCurrentContext(std::ptr::null_mut());
            if !self.ctx.is_null() {
                CGLDestroyContext(self.ctx);
                self.ctx = std::ptr::null_mut();
            }
            if !self.gl_lib.is_null() {
                libc::dlclose(self.gl_lib);
                self.gl_lib = std::ptr::null_mut();
            }
        }
    }
}
