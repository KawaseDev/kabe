use std::ffi::CString;
use std::os::fd::{AsFd, FromRawFd, OwnedFd};
use std::ptr::{self, NonNull};

use anyhow::{Context, Result, bail};
use wayland_client::protocol::wl_buffer::WlBuffer;
use wayland_client::protocol::wl_shm::{self, WlShm};
use wayland_client::protocol::wl_shm_pool::WlShmPool;
use wayland_client::{Dispatch, QueueHandle};
use wayland_protocols::wp::linux_dmabuf::zv1::client::zwp_linux_buffer_params_v1::{
    self, ZwpLinuxBufferParamsV1,
};
use wayland_protocols::wp::linux_dmabuf::zv1::client::zwp_linux_dmabuf_v1::ZwpLinuxDmabufV1;
use wayland_protocols::wp::viewporter::client::wp_viewport::WpViewport;
use wpe_core::ScalingMode;
use wpe_video::DmaBufFrame;

/// Sentinel DRM modifier meaning "implicit / driver-chosen tiling" (`DRM_FORMAT_MOD_INVALID`).
pub const DRM_FORMAT_MOD_INVALID: u64 = 0x00ff_ffff_ffff_ffff;

/// Linear DRM layout modifier (`DRM_FORMAT_MOD_LINEAR`).
pub const DRM_FORMAT_MOD_LINEAR: u64 = 0;

/// User-data tag attached to every `wl_buffer` created by `wpe-wayland` so
/// `wl_buffer.release` can either destroy one-shot DMABUF buffers or recycle SHM slots.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BufferTag {
    DmaBuf { output_idx: usize },
    Shm { output_idx: usize, slot_idx: usize },
}

/// Hardware compositor viewport crop + destination geometry for `wp_viewporter`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViewportTransform {
    /// Source crop X in buffer-local coordinates (`>= 0.0`).
    pub src_x: f64,
    /// Source crop Y in buffer-local coordinates (`>= 0.0`).
    pub src_y: f64,
    /// Source crop width in buffer-local coordinates (`> 0.0`, `src_x + src_width <= src_w`).
    pub src_width: f64,
    /// Source crop height in buffer-local coordinates (`> 0.0`, `src_y + src_height <= src_h`).
    pub src_height: f64,
    /// Destination surface logical width (`>= 1`).
    pub dst_width: i32,
    /// Destination surface logical height (`>= 1`).
    pub dst_height: i32,
    /// Optional centered horizontal offset when `dst_width < output_width` (e.g. `Fit`).
    pub dst_offset_x: i32,
    /// Optional centered vertical offset when `dst_height < output_height` (e.g. `Fit`).
    pub dst_offset_y: i32,
}

/// Floor a non-negative floating coordinate to Wayland `wl_fixed` (1/256) granularity.
#[inline]
fn floor_wl_fixed(v: f64) -> f64 {
    (v.max(0.0) * 256.0).floor() / 256.0
}

/// Compute exact `wp_viewport` source crop and destination dimensions for a given
/// source buffer size `(src_w, src_h)`, logical output size `(dst_w, dst_h)`, and [`ScalingMode`].
///
/// Guarantees Wayland `wp_viewporter` invariants:
/// - `src_x >= 0.0`, `src_y >= 0.0`
/// - `src_width > 0.0`, `src_height > 0.0`
/// - `src_x + src_width <= src_w as f64` and `src_y + src_height <= src_h as f64` even after
///   `wl_fixed` 24.8 quantization (prevents `wp_viewport::out_of_buffer` protocol errors).
/// - `dst_width >= 1`, `dst_height >= 1`
pub fn compute_viewport_transform(
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    scaling: ScalingMode,
) -> ViewportTransform {
    let sw = src_w.max(1) as f64;
    let sh = src_h.max(1) as f64;
    let dw = dst_w.max(1) as f64;
    let dh = dst_h.max(1) as f64;

    let src_aspect = sw / sh;
    let dst_aspect = dw / dh;

    match scaling {
        ScalingMode::Fill | ScalingMode::Default => {
            let (raw_x, raw_y, raw_w, raw_h) = if (src_aspect - dst_aspect).abs() < 1e-6 {
                (0.0, 0.0, sw, sh)
            } else if src_aspect > dst_aspect {
                // Source is wider than output: preserve full height, crop left/right equally.
                let crop_w = (sh * dst_aspect).clamp(1.0, sw);
                let crop_x = ((sw - crop_w) * 0.5).max(0.0);
                (crop_x, 0.0, crop_w, sh)
            } else {
                // Source is taller/narrower than output: preserve full width, crop top/bottom equally.
                let crop_h = (sw / dst_aspect).clamp(1.0, sh);
                let crop_y = ((sh - crop_h) * 0.5).max(0.0);
                (0.0, crop_y, sw, crop_h)
            };

            let src_x = floor_wl_fixed(raw_x).min((sw - 1.0).max(0.0));
            let src_y = floor_wl_fixed(raw_y).min((sh - 1.0).max(0.0));
            let max_w = (sw - src_x).max(1.0 / 256.0);
            let max_h = (sh - src_y).max(1.0 / 256.0);
            let src_width = floor_wl_fixed(raw_w).clamp(1.0 / 256.0, max_w);
            let src_height = floor_wl_fixed(raw_h).clamp(1.0 / 256.0, max_h);

            ViewportTransform {
                src_x,
                src_y,
                src_width,
                src_height,
                dst_width: dst_w.max(1) as i32,
                dst_height: dst_h.max(1) as i32,
                dst_offset_x: 0,
                dst_offset_y: 0,
            }
        }
        ScalingMode::Stretch => ViewportTransform {
            src_x: 0.0,
            src_y: 0.0,
            src_width: sw,
            src_height: sh,
            dst_width: dst_w.max(1) as i32,
            dst_height: dst_h.max(1) as i32,
            dst_offset_x: 0,
            dst_offset_y: 0,
        },
        ScalingMode::Fit => {
            let (out_w, out_h) = if (src_aspect - dst_aspect).abs() < 1e-6 {
                (dst_w.max(1) as i32, dst_h.max(1) as i32)
            } else if src_aspect > dst_aspect {
                // Source wider than output: fit width, letterbox top/bottom.
                let w = dst_w.max(1) as i32;
                let h = (dw / src_aspect).round().clamp(1.0, dh) as i32;
                (w, h)
            } else {
                // Source taller than output: fit height, pillarbox left/right.
                let h = dst_h.max(1) as i32;
                let w = (dh * src_aspect).round().clamp(1.0, dw) as i32;
                (w, h)
            };

            let dst_offset_x = ((dst_w.max(1) as i32) - out_w) / 2;
            let dst_offset_y = ((dst_h.max(1) as i32) - out_h) / 2;

            ViewportTransform {
                src_x: 0.0,
                src_y: 0.0,
                src_width: sw,
                src_height: sh,
                dst_width: out_w,
                dst_height: out_h,
                dst_offset_x,
                dst_offset_y,
            }
        }
    }
}

/// Apply a [`ViewportTransform`] to a `wp_viewport` object (zero GPU shader cost).
pub fn apply_viewport(viewport: &WpViewport, tf: ViewportTransform) {
    viewport.set_source(tf.src_x, tf.src_y, tf.src_width, tf.src_height);
    viewport.set_destination(tf.dst_width, tf.dst_height);
}

/// Create a zero-copy `wl_buffer` directly from a VA-API exported [`DmaBufFrame`]
/// using `zwp_linux_dmabuf_v1` + `create_immed`.
///
/// The temporary `zwp_linux_buffer_params_v1` object is immediately destroyed after
/// `create_immed` as required by the Wayland linux-dmabuf specification.
pub fn create_dmabuf_wl_buffer<D>(
    dmabuf: &ZwpLinuxDmabufV1,
    frame: &DmaBufFrame,
    qh: &QueueHandle<D>,
    output_idx: usize,
) -> Result<WlBuffer>
where
    D: Dispatch<ZwpLinuxBufferParamsV1, ()> + Dispatch<WlBuffer, BufferTag> + 'static,
{
    if frame.width == 0 || frame.height == 0 {
        bail!("invalid DMABUF dimensions {}x{}", frame.width, frame.height);
    }
    if frame.fds.is_empty() || frame.planes.is_empty() {
        bail!(
            "DMABUF frame has empty fds ({}) or planes ({})",
            frame.fds.len(),
            frame.planes.len()
        );
    }
    if frame.width > i32::MAX as u32 || frame.height > i32::MAX as u32 {
        bail!(
            "DMABUF dimensions exceed Wayland i32 limit: {}x{}",
            frame.width,
            frame.height
        );
    }

    // Validate all plane fd indices before issuing any Wayland protocol requests.
    for (idx, plane) in frame.planes.iter().enumerate() {
        if plane.fd_index >= frame.fds.len() {
            bail!(
                "DMABUF plane {idx} references out-of-range fd_index {} (num_fds={})",
                plane.fd_index,
                frame.fds.len()
            );
        }
        if plane.stride == 0 {
            bail!("DMABUF plane {idx} has zero stride");
        }
    }

    let params = dmabuf.create_params(qh, ());
    for (plane_idx, plane) in frame.planes.iter().enumerate() {
        let fd = frame.fds[plane.fd_index].as_fd();
        let mod_hi = (plane.modifier >> 32) as u32;
        let mod_lo = (plane.modifier & 0xffff_ffff) as u32;
        params.add(
            fd,
            plane_idx as u32,
            plane.offset,
            plane.stride,
            mod_hi,
            mod_lo,
        );
    }

    let buffer = params.create_immed(
        frame.width as i32,
        frame.height as i32,
        frame.fourcc,
        zwp_linux_buffer_params_v1::Flags::empty(),
        qh,
        BufferTag::DmaBuf { output_idx },
    );

    // Spec requires destroying params right after `create_immed`.
    params.destroy();

    Ok(buffer)
}

/// One memory-mapped `wl_shm` buffer slot backed by an anonymous `memfd`.
struct ShmSlot {
    _fd: OwnedFd,
    mmap_ptr: NonNull<u8>,
    byte_len: usize,
    width: u32,
    height: u32,
    pool: WlShmPool,
    buffer: WlBuffer,
    busy: bool,
}

impl ShmSlot {
    fn new<D>(
        shm: &WlShm,
        qh: &QueueHandle<D>,
        output_idx: usize,
        slot_idx: usize,
        width: u32,
        height: u32,
    ) -> Result<Self>
    where
        D: Dispatch<WlShmPool, ()> + Dispatch<WlBuffer, BufferTag> + 'static,
    {
        if width == 0 || height == 0 {
            bail!("invalid SHM buffer dimensions {width}x{height}");
        }
        let stride = width
            .checked_mul(4)
            .ok_or_else(|| anyhow::anyhow!("SHM stride overflow for width {width}"))?;
        let byte_len = (stride as usize)
            .checked_mul(height as usize)
            .ok_or_else(|| anyhow::anyhow!("SHM size overflow for {width}x{height}"))?;
        if byte_len > i32::MAX as usize {
            bail!("SHM buffer size {byte_len} exceeds Wayland i32 pool limit");
        }

        let name = CString::new(format!("wpe-shm-{output_idx}-{slot_idx}"))
            .context("create memfd name")?;
        let raw_fd = unsafe { libc::memfd_create(name.as_ptr(), libc::MFD_CLOEXEC) };
        if raw_fd < 0 {
            return Err(std::io::Error::last_os_error()).context("memfd_create failed");
        }
        // SAFETY: `raw_fd` is a freshly created valid fd owned exclusively by us.
        let fd = unsafe { OwnedFd::from_raw_fd(raw_fd) };

        let rc = unsafe { libc::ftruncate(raw_fd, byte_len as libc::off_t) };
        if rc != 0 {
            return Err(std::io::Error::last_os_error()).context("ftruncate memfd failed");
        }

        let mapped = unsafe {
            libc::mmap(
                ptr::null_mut(),
                byte_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                raw_fd,
                0,
            )
        };
        if mapped == libc::MAP_FAILED || mapped.is_null() {
            return Err(std::io::Error::last_os_error()).context("mmap memfd failed");
        }
        let mmap_ptr = NonNull::new(mapped as *mut u8)
            .ok_or_else(|| anyhow::anyhow!("mmap returned null pointer"))?;

        let pool = shm.create_pool(fd.as_fd(), byte_len as i32, qh, ());
        let buffer = pool.create_buffer(
            0,
            width as i32,
            height as i32,
            stride as i32,
            wl_shm::Format::Xrgb8888,
            qh,
            BufferTag::Shm {
                output_idx,
                slot_idx,
            },
        );

        Ok(Self {
            _fd: fd,
            mmap_ptr,
            byte_len,
            width,
            height,
            pool,
            buffer,
            busy: false,
        })
    }

    fn write_rgba_as_xrgb8888(&mut self, rgba: &[u8]) -> Result<()> {
        if rgba.len() < self.byte_len {
            bail!(
                "RGBA slice too small for {}x{} ({} bytes < {} required)",
                self.width,
                self.height,
                rgba.len(),
                self.byte_len
            );
        }
        // SAFETY: `mmap_ptr` is valid for `byte_len` bytes, exclusively written when `!self.busy`.
        let dst = unsafe { std::slice::from_raw_parts_mut(self.mmap_ptr.as_ptr(), self.byte_len) };
        rgba_to_xrgb8888_le(&rgba[..self.byte_len], dst);
        Ok(())
    }
}

impl Drop for ShmSlot {
    fn drop(&mut self) {
        self.buffer.destroy();
        self.pool.destroy();
        unsafe {
            libc::munmap(self.mmap_ptr.as_ptr() as *mut libc::c_void, self.byte_len);
        }
    }
}

/// Convert tightly-packed RGBA8 pixels (`[R, G, B, A]`) into little-endian Wayland
/// `WL_SHM_FORMAT_XRGB8888` pixels (`[B, G, R, 0xFF]`).
#[inline]
pub fn rgba_to_xrgb8888_le(rgba: &[u8], dst: &mut [u8]) {
    for (src_px, dst_px) in rgba.chunks_exact(4).zip(dst.chunks_exact_mut(4)) {
        dst_px[0] = src_px[2]; // B
        dst_px[1] = src_px[1]; // G
        dst_px[2] = src_px[0]; // R
        dst_px[3] = 0xff; // X (opaque)
    }
}

/// Double-buffered `wl_shm` fallback ring for an output surface.
#[derive(Default)]
pub struct ShmBufferRing {
    slots: [Option<ShmSlot>; 2],
    next_slot: usize,
}

impl ShmBufferRing {
    /// Upload RGBA8 pixels into a free (or freshly allocated) `wl_shm` slot and return its `WlBuffer`.
    pub fn upload_rgba<D>(
        &mut self,
        shm: &WlShm,
        qh: &QueueHandle<D>,
        output_idx: usize,
        width: u32,
        height: u32,
        rgba: &[u8],
    ) -> Result<WlBuffer>
    where
        D: Dispatch<WlShmPool, ()> + Dispatch<WlBuffer, BufferTag> + 'static,
    {
        // Prefer an idle slot; if both are busy, rotate cleanly.
        let chosen = if self.slots[0].as_ref().is_none_or(|s| !s.busy) {
            0
        } else if self.slots[1].as_ref().is_none_or(|s| !s.busy) {
            1
        } else {
            let idx = self.next_slot % 2;
            self.next_slot = (idx + 1) % 2;
            idx
        };

        let needs_alloc = match self.slots[chosen].as_ref() {
            Some(slot) => slot.width != width || slot.height != height,
            None => true,
        };

        if needs_alloc {
            self.slots[chosen] = None;
            let slot = ShmSlot::new(shm, qh, output_idx, chosen, width, height)?;
            self.slots[chosen] = Some(slot);
        }

        let slot = self.slots[chosen]
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("internal SHM slot missing"))?;
        slot.write_rgba_as_xrgb8888(rgba)?;
        slot.busy = true;
        Ok(slot.buffer.clone())
    }

    /// Mark a slot as released after `wl_buffer.release` arrives from the compositor.
    pub fn mark_released(&mut self, slot_idx: usize) {
        if let Some(Some(slot)) = self.slots.get_mut(slot_idx) {
            slot.busy = false;
        }
    }
}
