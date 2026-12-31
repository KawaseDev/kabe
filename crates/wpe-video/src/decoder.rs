use std::ffi::{CStr, CString, c_char};
use std::os::fd::{FromRawFd, OwnedFd};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::pin::Pin;

use anyhow::{Context, Result, anyhow, bail};
use tracing::{debug, warn};

const WPE_MAX_DMABUF_OBJECTS: usize = 4;
const WPE_MAX_DMABUF_PLANES: usize = 4;

#[repr(C)]
struct WpeVideoCtx {
    _private: [u8; 0],
}

#[repr(C)]
struct WpeVideoInfoC {
    width: u32,
    height: u32,
    fps: f64,
    hw_accel: i32,
    hw_backend: i32,
    codec_name: [c_char; 64],
    duration: f64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct WpeFrameMetaC {
    width: u32,
    height: u32,
    out_width: u32,
    out_height: u32,
    pts_sec: f64,
    duration_sec: f64,
    is_hw_vaapi: i32,
    hw_backend: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct WpeDmaBufPlaneDescC {
    object_index: u32,
    offset: u32,
    pitch: u32,
    modifier: u64,
    layer_drm_format: u32,
}

#[repr(C)]
struct WpeDmaBufDescC {
    width: u32,
    height: u32,
    surface_width: u32,
    surface_height: u32,
    fourcc: u32,
    num_objects: u32,
    object_fds: [i32; WPE_MAX_DMABUF_OBJECTS],
    object_sizes: [u32; WPE_MAX_DMABUF_OBJECTS],
    object_modifiers: [u64; WPE_MAX_DMABUF_OBJECTS],
    num_layers: u32,
    num_planes: u32,
    planes: [WpeDmaBufPlaneDescC; WPE_MAX_DMABUF_PLANES],
}

unsafe extern "C" {
    fn wpe_vid_open_file(
        path: *const c_char,
        try_vaapi: i32,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> *mut WpeVideoCtx;

    fn wpe_vid_open_memory(
        data: *const u8,
        len: usize,
        try_vaapi: i32,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> *mut WpeVideoCtx;

    fn wpe_vid_get_info(ctx: *const WpeVideoCtx, out_info: *mut WpeVideoInfoC) -> i32;

    fn wpe_vid_set_max_output_size(ctx: *mut WpeVideoCtx, max_w: u32, max_h: u32);

    fn wpe_vid_decode_next(
        ctx: *mut WpeVideoCtx,
        out_meta: *mut WpeFrameMetaC,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> i32;

    fn wpe_vid_export_dmabuf(
        ctx: *mut WpeVideoCtx,
        out_desc: *mut WpeDmaBufDescC,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> i32;

    fn wpe_vid_get_rgba(
        ctx: *mut WpeVideoCtx,
        out_rgba_buf: *mut u8,
        out_buf_len: usize,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> i32;

    fn wpe_vid_close(ctx: *mut WpeVideoCtx);
}

#[cfg(not(target_os = "macos"))]
unsafe extern "C" {
    fn wpe_vid_header_duration(path: *const c_char) -> f64;

    fn wpe_vid_seek(ctx: *mut WpeVideoCtx, seconds: f64) -> i32;

    fn wpe_vid_get_yuv(
        ctx: *mut WpeVideoCtx,
        out: *mut WpeYuvDescC,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> i32;
}

// the AVFoundation shim has none of these yet, callers treat it as "not available"
#[cfg(target_os = "macos")]
unsafe fn wpe_vid_header_duration(_path: *const c_char) -> f64 {
    0.0
}

#[cfg(target_os = "macos")]
unsafe fn wpe_vid_seek(_ctx: *mut WpeVideoCtx, _seconds: f64) -> i32 {
    -1
}

#[cfg(target_os = "macos")]
unsafe fn wpe_vid_get_yuv(
    _ctx: *mut WpeVideoCtx,
    _out: *mut WpeYuvDescC,
    _err_buf: *mut c_char,
    _err_buf_len: usize,
) -> i32 {
    -1
}

#[repr(C)]
struct WpeYuvDescC {
    width: u32,
    height: u32,
    data: [*const u8; 3],
    stride: [i32; 3],
    num_planes: i32,
    full_range: i32,
    matrix: i32,
}

fn c_err_to_string(buf: &[c_char]) -> String {
    // SAFETY: C shim always null-terminates `buf` via snprintf, and we also
    // initialize `buf` to all zeros before passing it to C.
    let cstr = unsafe { CStr::from_ptr(buf.as_ptr()) };
    cstr.to_string_lossy().into_owned()
}

/// Active hardware video decoding backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HwBackend {
    /// Multithreaded software CPU decode.
    None,
    /// AMD / Intel VA-API decode with zero-copy VPP DMABUF export.
    Vaapi,
    /// NVIDIA NVDEC (`AV_HWDEVICE_TYPE_CUDA`) hardware decode.
    Nvdec,
    /// Apple VideoToolbox / AVFoundation Media Engine hardware decode.
    VideoToolbox,
}

impl HwBackend {
    fn from_raw(raw: i32) -> Self {
        match raw {
            1 => Self::Vaapi,
            2 => Self::Nvdec,
            3 => Self::VideoToolbox,
            _ => Self::None,
        }
    }
}

impl std::fmt::Display for HwBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::None => f.write_str("software"),
            Self::Vaapi => f.write_str("vaapi"),
            Self::Nvdec => f.write_str("nvdec"),
            Self::VideoToolbox => f.write_str("videotoolbox"),
        }
    }
}

/// Static stream metadata reported by a [`VideoDecoder`].
#[derive(Debug, Clone)]
pub struct VideoInfo {
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub codec_name: String,
    pub hw_accel: bool,
    pub hw_backend: HwBackend,
    /// `0.0` when the container does not say.
    pub duration_sec: f64,
}

/// Plane layout metadata within a zero-copy [`DmaBufFrame`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DmaBufPlane {
    pub fd_index: usize,
    pub offset: u32,
    pub stride: u32,
    pub modifier: u64,
}

/// Zero-copy DRM PRIME DMABUF frame exported directly from a VA-API hardware
/// surface. All exported file descriptors are automatically closed on `Drop`.
#[derive(Debug)]
pub struct DmaBufFrame {
    pub width: u32,
    pub height: u32,
    pub fourcc: u32,
    pub fds: Vec<OwnedFd>,
    pub planes: Vec<DmaBufPlane>,
    pub pts_sec: f64,
    pub duration_sec: f64,
}

impl DmaBufFrame {
    /// Human-readable 4-character DRM fourcc string (e.g. `"NV12"`, `"P010"`).
    pub fn fourcc_str(&self) -> String {
        let bytes = self.fourcc.to_le_bytes();
        bytes
            .iter()
            .map(|&b| {
                if b.is_ascii_graphic() || b == b' ' {
                    b as char
                } else {
                    '?'
                }
            })
            .collect()
    }
}

/// A decoded video frame: either a zero-copy GPU DMABUF or CPU RGBA8 pixels.
#[derive(Debug)]
pub enum DecodedFrame {
    DmaBuf(DmaBufFrame),
    Rgba {
        width: u32,
        height: u32,
        data: Vec<u8>,
        pts_sec: f64,
        duration_sec: f64,
    },
}

impl DecodedFrame {
    pub fn width(&self) -> u32 {
        match self {
            DecodedFrame::DmaBuf(f) => f.width,
            DecodedFrame::Rgba { width, .. } => *width,
        }
    }

    pub fn height(&self) -> u32 {
        match self {
            DecodedFrame::DmaBuf(f) => f.height,
            DecodedFrame::Rgba { height, .. } => *height,
        }
    }

    pub fn pts_sec(&self) -> f64 {
        match self {
            DecodedFrame::DmaBuf(f) => f.pts_sec,
            DecodedFrame::Rgba { pts_sec, .. } => *pts_sec,
        }
    }

    pub fn duration_sec(&self) -> f64 {
        match self {
            DecodedFrame::DmaBuf(f) => f.duration_sec,
            DecodedFrame::Rgba { duration_sec, .. } => *duration_sec,
        }
    }

    pub fn is_dmabuf(&self) -> bool {
        matches!(self, DecodedFrame::DmaBuf(_))
    }
}

/// The planes of a CPU frame as the decoder left them, 4:2:0 with one (NV12) or two chroma planes.
pub struct YuvFrame<'a> {
    pub width: u32,
    pub height: u32,
    /// Bytes and stride of each plane.
    pub planes: Vec<(&'a [u8], u32)>,
    pub full_range: bool,
    /// Colour matrix as a BT number: 601, 709 or 2020.
    pub matrix: i32,
}

/// Hardware-accelerated (VA-API zero-copy DMABUF) video decoder with automatic
/// multithreaded software fallback and seamless looping.
pub struct VideoDecoder {
    ctx: *mut WpeVideoCtx,
    // Kept alive & address-stable for the lifetime of `ctx` when opened from memory.
    // `Drop::drop` closes `ctx` BEFORE this field is dropped.
    _memory_buf: Option<Pin<Box<[u8]>>>,
    current: Option<WpeFrameMetaC>,
}

// SAFETY: Each `VideoDecoder` owns its FFmpeg/VA-API context exclusively with
// no shared mutable globals (logging init is guarded by `pthread_once`).
unsafe impl Send for VideoDecoder {}

impl Drop for VideoDecoder {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            unsafe {
                wpe_vid_close(self.ctx);
            }
            self.ctx = std::ptr::null_mut();
        }
    }
}

impl VideoDecoder {
    /// Length in seconds from the container header, without opening a decoder.
    pub fn header_duration(path: &Path) -> Option<f64> {
        let c_path = CString::new(path.as_os_str().as_bytes()).ok()?;
        let duration = unsafe { wpe_vid_header_duration(c_path.as_ptr()) };
        (duration > 0.0).then_some(duration)
    }

    /// Open a video file from disk. When `prefer_vaapi` is true, attempts
    /// AMD/Intel/Mesa VA-API hardware decode on `/dev/dri/renderD128` and
    /// gracefully falls back to CPU decode if unavailable.
    pub fn open_file(path: &Path, prefer_vaapi: bool) -> Result<Self> {
        let c_path = CString::new(path.as_os_str().as_bytes())
            .with_context(|| format!("video path contains interior NUL byte: {}", path.display()))?;
        let mut err_buf = [0 as c_char; 256];

        let ctx = unsafe {
            wpe_vid_open_file(
                c_path.as_ptr(),
                i32::from(prefer_vaapi),
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };

        if ctx.is_null() {
            bail!(
                "failed to open video `{}`: {}",
                path.display(),
                c_err_to_string(&err_buf)
            );
        }

        let decoder = Self {
            ctx,
            _memory_buf: None,
            current: None,
        };
        let info = decoder.info();
        debug!(
            path = %path.display(),
            width = info.width,
            height = info.height,
            fps = info.fps,
            codec = %info.codec_name,
            hw_accel = info.hw_accel,
            "opened video file"
        );
        Ok(decoder)
    }

    /// Open an in-memory video container (e.g. embedded MP4 `.tex` video bytes)
    /// via custom seekable `AVIOContext`.
    pub fn open_memory(bytes: Vec<u8>, prefer_vaapi: bool) -> Result<Self> {
        if bytes.is_empty() {
            bail!("cannot open video from empty memory buffer");
        }

        let pinned: Pin<Box<[u8]>> = Pin::new(bytes.into_boxed_slice());
        let ptr = pinned.as_ptr();
        let len = pinned.len();
        let mut err_buf = [0 as c_char; 256];

        let ctx = unsafe {
            wpe_vid_open_memory(
                ptr,
                len,
                i32::from(prefer_vaapi),
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };

        if ctx.is_null() {
            bail!(
                "failed to open in-memory video ({len} bytes): {}",
                c_err_to_string(&err_buf)
            );
        }

        let decoder = Self {
            ctx,
            _memory_buf: Some(pinned),
            current: None,
        };
        let info = decoder.info();
        debug!(
            bytes = len,
            width = info.width,
            height = info.height,
            fps = info.fps,
            codec = %info.codec_name,
            hw_accel = info.hw_accel,
            "opened in-memory video"
        );
        Ok(decoder)
    }

    /// Return current video stream metadata (dimensions, frame rate, codec, hardware backend).
    pub fn info(&self) -> VideoInfo {
        let mut raw = WpeVideoInfoC {
            width: 0,
            height: 0,
            fps: 30.0,
            hw_accel: 0,
            hw_backend: 0,
            codec_name: [0; 64],
            duration: 0.0,
        };

        let rc = unsafe { wpe_vid_get_info(self.ctx, &mut raw) };
        if rc != 0 {
            return VideoInfo {
                width: 0,
                height: 0,
                fps: 30.0,
                codec_name: "unknown".to_string(),
                hw_accel: false,
                hw_backend: HwBackend::None,
                duration_sec: 0.0,
            };
        }

        let codec_name = unsafe { CStr::from_ptr(raw.codec_name.as_ptr()) }
            .to_string_lossy()
            .into_owned();

        VideoInfo {
            width: raw.width,
            height: raw.height,
            fps: raw.fps,
            codec_name,
            hw_accel: raw.hw_accel != 0,
            hw_backend: HwBackend::from_raw(raw.hw_backend),
            duration_sec: raw.duration,
        }
    }

    /// Continue at the keyframe at or before `seconds`.
    pub fn seek(&mut self, seconds: f64) {
        // SAFETY: `ctx` is valid for the lifetime of the decoder.
        if unsafe { wpe_vid_seek(self.ctx, seconds) } != 0 {
            warn!(seconds, "could not seek in video texture");
        }
    }

    /// Cap the maximum output dimensions while preserving aspect ratio
    /// (downscale only; never upscales). Applies to both VA-API VPP DMABUF
    /// export and NVDEC/software RGBA conversion. Passing `(0, 0)` disables
    /// the cap and exports at native coded resolution.
    pub fn set_max_output_size(&mut self, max_w: u32, max_h: u32) {
        unsafe {
            wpe_vid_set_max_output_size(self.ctx, max_w, max_h);
        }
    }

    /// Decode the next frame (looping seamlessly on EOF) and export it as a
    /// zero-copy [`DmaBufFrame`] when VA-API is active, or RGBA8 (hardware-decoded
    /// via NVDEC on NVIDIA or software CPU otherwise).
    pub fn next_frame_dmabuf(&mut self) -> Result<DecodedFrame> {
        self.advance()?;
        self.current_frame(true)
    }

    /// Decode the next frame without converting or exporting it, returns how long it lasts in seconds.
    pub fn advance(&mut self) -> Result<f64> {
        let meta = self.decode_next_raw()?;
        self.current = Some(meta);
        Ok(meta.duration_sec)
    }

    /// The frame [`Self::advance`] stopped at, as DMABUF where possible and allowed.
    pub fn current_frame(&mut self, allow_dmabuf: bool) -> Result<DecodedFrame> {
        let meta = self.current.context("no frame decoded yet")?;

        if allow_dmabuf && meta.is_hw_vaapi != 0 {
            match self.export_current_dmabuf(&meta) {
                Ok(dmabuf) => return Ok(DecodedFrame::DmaBuf(dmabuf)),
                Err(err) => {
                    warn!(
                        error = %err,
                        "VA-API DMABUF export failed; falling back to RGBA transfer for this frame"
                    );
                }
            }
        }

        let out_w = if meta.out_width > 0 { meta.out_width } else { meta.width };
        let out_h = if meta.out_height > 0 { meta.out_height } else { meta.height };
        let data = self.read_current_rgba(out_w, out_h)?;
        Ok(DecodedFrame::Rgba {
            width: out_w,
            height: out_h,
            data,
            pts_sec: meta.pts_sec,
            duration_sec: meta.duration_sec,
        })
    }

    /// The raw planes of the frame [`Self::advance`] stopped at, for conversion on the GPU.
    pub fn current_planes(&mut self) -> Result<YuvFrame<'_>> {
        let mut desc = WpeYuvDescC {
            width: 0,
            height: 0,
            data: [std::ptr::null(); 3],
            stride: [0; 3],
            num_planes: 0,
            full_range: 0,
            matrix: 0,
        };
        let mut err_buf = [0 as c_char; 256];
        let rc = unsafe { wpe_vid_get_yuv(self.ctx, &mut desc, err_buf.as_mut_ptr(), err_buf.len()) };
        if rc != 0 {
            bail!("YUV frame unavailable: {}", c_err_to_string(&err_buf));
        }

        let mut planes = Vec::with_capacity(3);
        for i in 0..desc.num_planes as usize {
            let rows = if i == 0 { desc.height } else { desc.height.div_ceil(2) };
            let stride = u32::try_from(desc.stride[i]).context("bottom-up video frame")?;
            // SAFETY: libavutil frame planes hold `stride * rows` bytes and stay alive until the
            // decoder is used again, which needs `&mut self`.
            let bytes = unsafe { std::slice::from_raw_parts(desc.data[i], stride as usize * rows as usize) };
            planes.push((bytes, stride));
        }
        Ok(YuvFrame {
            width: desc.width,
            height: desc.height,
            planes,
            full_range: desc.full_range != 0,
            matrix: desc.matrix,
        })
    }

    /// Decode the next frame (looping seamlessly on EOF) and convert it to
    /// tightly-packed RGBA8 bytes (honoring `set_max_output_size`).
    /// Returns `(width, height, rgba_bytes, pts_sec)`.
    pub fn next_frame_rgba(&mut self) -> Result<(u32, u32, Vec<u8>, f64)> {
        let mut buf = Vec::new();
        let (w, h, pts_sec) = self.next_frame_rgba_into(&mut buf)?;
        Ok((w, h, buf, pts_sec))
    }

    /// Zero-reallocation variant of [`Self::next_frame_rgba`] that writes the decoded
    /// RGBA8 pixels directly into caller-owned `buf` (reusing its allocation across frames).
    /// Returns `(width, height, pts_sec)`.
    pub fn next_frame_rgba_into(&mut self, buf: &mut Vec<u8>) -> Result<(u32, u32, f64)> {
        let meta = self.decode_next_raw()?;
        let out_w = if meta.out_width > 0 { meta.out_width } else { meta.width };
        let out_h = if meta.out_height > 0 { meta.out_height } else { meta.height };
        self.read_current_rgba_into(out_w, out_h, buf)?;
        Ok((out_w, out_h, meta.pts_sec))
    }

    fn decode_next_raw(&mut self) -> Result<WpeFrameMetaC> {
        let mut meta = WpeFrameMetaC {
            width: 0,
            height: 0,
            out_width: 0,
            out_height: 0,
            pts_sec: 0.0,
            duration_sec: 0.0,
            is_hw_vaapi: 0,
            hw_backend: 0,
        };
        let mut err_buf = [0 as c_char; 256];

        let rc = unsafe {
            wpe_vid_decode_next(self.ctx, &mut meta, err_buf.as_mut_ptr(), err_buf.len())
        };
        if rc != 0 {
            bail!("video decode failed: {}", c_err_to_string(&err_buf));
        }
        if meta.width == 0 || meta.height == 0 {
            bail!("decoded frame has zero dimensions ({}x{})", meta.width, meta.height);
        }
        Ok(meta)
    }

    fn export_current_dmabuf(&mut self, meta: &WpeFrameMetaC) -> Result<DmaBufFrame> {
        let mut desc = WpeDmaBufDescC {
            width: 0,
            height: 0,
            surface_width: 0,
            surface_height: 0,
            fourcc: 0,
            num_objects: 0,
            object_fds: [-1; WPE_MAX_DMABUF_OBJECTS],
            object_sizes: [0; WPE_MAX_DMABUF_OBJECTS],
            object_modifiers: [0; WPE_MAX_DMABUF_OBJECTS],
            num_layers: 0,
            num_planes: 0,
            planes: [WpeDmaBufPlaneDescC {
                object_index: 0,
                offset: 0,
                pitch: 0,
                modifier: 0,
                layer_drm_format: 0,
            }; WPE_MAX_DMABUF_PLANES],
        };
        let mut err_buf = [0 as c_char; 256];

        let rc = unsafe {
            wpe_vid_export_dmabuf(self.ctx, &mut desc, err_buf.as_mut_ptr(), err_buf.len())
        };
        if rc != 0 {
            bail!("DMABUF export failed: {}", c_err_to_string(&err_buf));
        }

        // Immediately wrap every returned fd into OwnedFd so no fd can ever leak
        // even if a later validation check returns Err.
        let num_objects = (desc.num_objects as usize).min(WPE_MAX_DMABUF_OBJECTS);
        let mut fds = Vec::with_capacity(num_objects);
        for &raw_fd in &desc.object_fds[..num_objects] {
            if raw_fd >= 0 {
                // SAFETY: `raw_fd` was freshly exported by `vaExportSurfaceHandle`
                // and ownership was transferred to the caller.
                let owned = unsafe { OwnedFd::from_raw_fd(raw_fd) };
                fds.push(owned);
            }
        }

        if fds.len() != num_objects || fds.is_empty() {
            bail!(
                "invalid exported DMABUF object fds (expected {num_objects}, got {})",
                fds.len()
            );
        }

        let num_planes = (desc.num_planes as usize).min(WPE_MAX_DMABUF_PLANES);
        if num_planes == 0 {
            bail!("exported DMABUF has 0 planes");
        }

        let mut planes = Vec::with_capacity(num_planes);
        for plane in &desc.planes[..num_planes] {
            let fd_index = plane.object_index as usize;
            if fd_index >= fds.len() {
                return Err(anyhow!(
                    "DMABUF plane references out-of-range fd_index {fd_index} (num_fds={})",
                    fds.len()
                ));
            }
            planes.push(DmaBufPlane {
                fd_index,
                offset: plane.offset,
                stride: plane.pitch,
                modifier: plane.modifier,
            });
        }

        Ok(DmaBufFrame {
            width: desc.width,
            height: desc.height,
            fourcc: desc.fourcc,
            fds,
            planes,
            pts_sec: meta.pts_sec,
            duration_sec: meta.duration_sec,
        })
    }

    fn read_current_rgba(&mut self, width: u32, height: u32) -> Result<Vec<u8>> {
        let mut buf = Vec::new();
        self.read_current_rgba_into(width, height, &mut buf)?;
        Ok(buf)
    }

    fn read_current_rgba_into(
        &mut self,
        width: u32,
        height: u32,
        buf: &mut Vec<u8>,
    ) -> Result<()> {
        let len = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(4))
            .ok_or_else(|| anyhow!("RGBA buffer size overflow for {width}x{height}"))?;

        if buf.len() != len {
            buf.resize(len, 0);
        }
        let mut err_buf = [0 as c_char; 256];

        let rc = unsafe {
            wpe_vid_get_rgba(
                self.ctx,
                buf.as_mut_ptr(),
                buf.len(),
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if rc != 0 {
            bail!("RGBA conversion failed: {}", c_err_to_string(&err_buf));
        }

        Ok(())
    }
}
