#[cfg(not(target_os = "macos"))]
use std::f32::consts::TAU;
#[cfg(not(target_os = "macos"))]
use std::ffi::{CString, c_char, c_int, c_void};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::thread::JoinHandle;
#[cfg(not(target_os = "macos"))]
use std::thread;

use tracing::debug;
#[cfg(not(target_os = "macos"))]
use tracing::warn;

/// Snapshot of smoothed left/right audio spectrum bands matching Wallpaper Engine's
/// `g_AudioSpectrum16/32/64Left/Right` uniforms and SceneScript 16-band buffers.
#[derive(Debug, Clone, Copy)]
pub struct AudioSpectrum {
    pub left_16: [f32; 16],
    pub right_16: [f32; 16],
    pub left_32: [f32; 32],
    pub right_32: [f32; 32],
    pub left_64: [f32; 64],
    pub right_64: [f32; 64],
}

impl Default for AudioSpectrum {
    fn default() -> Self {
        Self {
            left_16: [0.0; 16],
            right_16: [0.0; 16],
            left_32: [0.0; 32],
            right_32: [0.0; 32],
            left_64: [0.0; 64],
            right_64: [0.0; 64],
        }
    }
}

impl AudioSpectrum {
    /// Average audio intensity across low-mid bands (for particle audio reactivity).
    pub fn average_level(&self) -> f32 {
        let mut sum = 0.0f32;
        for i in 0..16 {
            sum += 0.5 * (self.left_16[i] + self.right_16[i]);
        }
        (sum / 16.0).clamp(0.0, 1.0)
    }
}

// PulseAudio Simple API ABI definitions (loaded dynamically via libpulse-simple.so.0)
#[cfg(not(target_os = "macos"))]
#[repr(C)]
struct PaSampleSpec {
    format: c_int,
    rate: u32,
    channels: u8,
}

#[cfg(not(target_os = "macos"))]
#[repr(C)]
struct PaBufferAttr {
    maxlength: u32,
    tlength: u32,
    prebuf: u32,
    minreq: u32,
    fragsize: u32,
}

#[cfg(not(target_os = "macos"))]
const PA_SAMPLE_FLOAT32LE: c_int = 5;
#[cfg(not(target_os = "macos"))]
const PA_STREAM_RECORD: c_int = 2;

#[cfg(not(target_os = "macos"))]
type PaSimpleNewFn = unsafe extern "C" fn(
    server: *const c_char,
    name: *const c_char,
    dir: c_int,
    dev: *const c_char,
    stream_name: *const c_char,
    ss: *const PaSampleSpec,
    map: *const c_void,
    attr: *const PaBufferAttr,
    error: *mut c_int,
) -> *mut c_void;

#[cfg(not(target_os = "macos"))]
type PaSimpleReadFn =
    unsafe extern "C" fn(s: *mut c_void, data: *mut c_void, bytes: usize, error: *mut c_int) -> c_int;

#[cfg(not(target_os = "macos"))]
type PaSimpleFreeFn = unsafe extern "C" fn(s: *mut c_void);

/// Optional lightweight audio spectrum capture using dynamically loaded `libpulse-simple.so.0`.
/// Does nothing (zero threads, zero CPU) when disabled or when PulseAudio/PipeWire is unavailable.
pub struct AudioCapture {
    shared: Arc<RwLock<AudioSpectrum>>,
    running: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
    active: bool,
}

impl AudioCapture {
    /// Start audio capture ONLY when `enabled` is true. Gracefully falls back to zeroed
    /// spectrum if `libpulse-simple.so.0` or the desktop monitor source is unavailable.
    pub fn new(enabled: bool) -> Self {
        let shared = Arc::new(RwLock::new(AudioSpectrum::default()));
        let running = Arc::new(AtomicBool::new(false));

        if !enabled {
            return Self {
                shared,
                running,
                thread: None,
                active: false,
            };
        }

        #[cfg(target_os = "macos")]
        {
            // System audio loopback on macOS requires Screen Recording / Audio Tap permission.
            // Keep zero threads and zero battery drain by returning inactive spectrum cleanly.
            debug!("audio spectrum capture not active on macOS; using zeroed spectrum");
            return Self {
                shared,
                running,
                thread: None,
                active: false,
            };
        }

        // Probe libpulse-simple before spawning a background thread.
        #[cfg(not(target_os = "macos"))]
        {
        let lib_ok = unsafe { libloading::Library::new("libpulse-simple.so.0") }.is_ok();
        if !lib_ok {
            debug!("libpulse-simple.so.0 unavailable; using zeroed audio spectrum");
            return Self {
                shared,
                running,
                thread: None,
                active: false,
            };
        }

        running.store(true, Ordering::Release);
        let shared_bg = shared.clone();
        let running_bg = running.clone();

        let handle = thread::Builder::new()
            .name("wpe-audio".into())
            .spawn(move || {
                audio_worker(shared_bg, running_bg);
            })
            .ok();

        let active = handle.is_some();
        if !active {
            running.store(false, Ordering::Release);
        }

        Self {
            shared,
            running,
            thread: handle,
            active,
        }
        }
    }

    pub fn is_active(&self) -> bool {
        self.active
    }

    /// Return a fast snapshot of the current audio spectrum (non-blocking fallback to zero).
    pub fn snapshot(&self) -> AudioSpectrum {
        if !self.active {
            return AudioSpectrum::default();
        }
        self.shared
            .try_read()
            .map(|g| *g)
            .unwrap_or_default()
    }
}

impl Drop for AudioCapture {
    fn drop(&mut self) {
        self.running.store(false, Ordering::Release);
        // Do not block indefinitely if pa_simple_read is waiting on silent audio sink;
        // detach cleanly if thread doesn't exit immediately.
        let _ = self.thread.take();
    }
}

#[cfg(not(target_os = "macos"))]
fn audio_worker(shared: Arc<RwLock<AudioSpectrum>>, running: Arc<AtomicBool>) {
    let Ok(lib) = (unsafe { libloading::Library::new("libpulse-simple.so.0") }) else {
        return;
    };

    let (pa_new, pa_read, pa_free) = unsafe {
        let Ok(n) = lib.get::<PaSimpleNewFn>(b"pa_simple_new\0") else {
            return;
        };
        let Ok(r) = lib.get::<PaSimpleReadFn>(b"pa_simple_read\0") else {
            return;
        };
        let Ok(f) = lib.get::<PaSimpleFreeFn>(b"pa_simple_free\0") else {
            return;
        };
        (*n, *r, *f)
    };

    let app_name = CString::new("kabe").unwrap();
    let stream_name = CString::new("wallpaper-spectrum").unwrap();
    let monitor_dev = CString::new("@DEFAULT_MONITOR@").unwrap();

    let ss = PaSampleSpec {
        format: PA_SAMPLE_FLOAT32LE,
        rate: 44100,
        channels: 2,
    };

    const FFT_N: usize = 256;
    let buf_bytes = (FFT_N * 2 * std::mem::size_of::<f32>()) as u32;
    let attr = PaBufferAttr {
        maxlength: buf_bytes * 4,
        tlength: u32::MAX,
        prebuf: u32::MAX,
        minreq: u32::MAX,
        fragsize: buf_bytes,
    };

    let mut err: c_int = 0;
    let handle = unsafe {
        pa_new(
            std::ptr::null(),
            app_name.as_ptr(),
            PA_STREAM_RECORD,
            monitor_dev.as_ptr(),
            stream_name.as_ptr(),
            &ss,
            std::ptr::null(),
            &attr,
            &mut err,
        )
    };

    if handle.is_null() {
        warn!(pa_err = err, "PulseAudio @DEFAULT_MONITOR@ unavailable; audio spectrum disabled");
        return;
    }

    debug!("PulseAudio desktop monitor audio spectrum capture started");

    // Precompute Hann window for 256-point FFT.
    let mut hann = [0.0f32; FFT_N];
    for (i, w) in hann.iter_mut().enumerate() {
        *w = 0.5 * (1.0 - (TAU * (i as f32) / ((FFT_N - 1) as f32)).cos());
    }

    let mut interleaved = [0.0f32; FFT_N * 2];
    let mut re_l = [0.0f32; FFT_N];
    let mut im_l = [0.0f32; FFT_N];
    let mut re_r = [0.0f32; FFT_N];
    let mut im_r = [0.0f32; FFT_N];
    let mut smoothed = AudioSpectrum::default();

    while running.load(Ordering::Acquire) {
        let rc = unsafe {
            pa_read(
                handle,
                interleaved.as_mut_ptr() as *mut c_void,
                std::mem::size_of_val(&interleaved),
                &mut err,
            )
        };
        if rc < 0 {
            break;
        }

        for i in 0..FFT_N {
            re_l[i] = interleaved[i * 2] * hann[i];
            im_l[i] = 0.0;
            re_r[i] = interleaved[i * 2 + 1] * hann[i];
            im_r[i] = 0.0;
        }

        fft_radix2_inplace(&mut re_l, &mut im_l);
        fft_radix2_inplace(&mut re_r, &mut im_r);

        // Collapse 128 positive frequencies into 64, 32, and 16 smoothed bands.
        let mut raw_l64 = [0.0f32; 64];
        let mut raw_r64 = [0.0f32; 64];
        let inv_n = 1.0 / (FFT_N as f32 * 0.25);

        for b in 0..64 {
            let k0 = b * 2;
            let k1 = k0 + 1;
            let ml = ((re_l[k0].hypot(im_l[k0]) + re_l[k1].hypot(im_l[k1])) * 0.5 * inv_n)
                .sqrt()
                .clamp(0.0, 1.0);
            let mr = ((re_r[k0].hypot(im_r[k0]) + re_r[k1].hypot(im_r[k1])) * 0.5 * inv_n)
                .sqrt()
                .clamp(0.0, 1.0);
            raw_l64[b] = ml;
            raw_r64[b] = mr;
        }

        for i in 0..64 {
            let alpha = if raw_l64[i] > smoothed.left_64[i] { 0.45 } else { 0.15 };
            smoothed.left_64[i] += (raw_l64[i] - smoothed.left_64[i]) * alpha;
            let alpha_r = if raw_r64[i] > smoothed.right_64[i] { 0.45 } else { 0.15 };
            smoothed.right_64[i] += (raw_r64[i] - smoothed.right_64[i]) * alpha_r;
        }
        for i in 0..32 {
            smoothed.left_32[i] = 0.5 * (smoothed.left_64[i * 2] + smoothed.left_64[i * 2 + 1]);
            smoothed.right_32[i] = 0.5 * (smoothed.right_64[i * 2] + smoothed.right_64[i * 2 + 1]);
        }
        for i in 0..16 {
            smoothed.left_16[i] = 0.5 * (smoothed.left_32[i * 2] + smoothed.left_32[i * 2 + 1]);
            smoothed.right_16[i] = 0.5 * (smoothed.right_32[i * 2] + smoothed.right_32[i * 2 + 1]);
        }

        if let Ok(mut guard) = shared.write() {
            *guard = smoothed;
        }
    }

    unsafe {
        pa_free(handle);
    }
}

/// In-place iterative radix-2 Cooley-Tukey FFT (`n` must be a power of 2).
#[cfg(not(target_os = "macos"))]
fn fft_radix2_inplace(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    debug_assert!(n.is_power_of_two() && im.len() == n);

    // Bit-reversal permutation
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let angle_step = -TAU / (len as f32);
        let (w_sin, w_cos) = angle_step.sin_cos();

        let mut start = 0usize;
        while start < n {
            let mut wr = 1.0f32;
            let mut wi = 0.0f32;
            for k in 0..half {
                let i0 = start + k;
                let i1 = i0 + half;
                let tr = wr * re[i1] - wi * im[i1];
                let ti = wr * im[i1] + wi * re[i1];
                re[i1] = re[i0] - tr;
                im[i1] = im[i0] - ti;
                re[i0] += tr;
                im[i0] += ti;

                let next_wr = wr * w_cos - wi * w_sin;
                wi = wr * w_sin + wi * w_cos;
                wr = next_wr;
            }
            start += len;
        }
        len <<= 1;
    }
}
