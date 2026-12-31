#[cfg(not(target_os = "macos"))]
use std::f32::consts::TAU;
#[cfg(not(target_os = "macos"))]
use std::ffi::{CString, c_char, c_int, c_void};
use std::io::{BufRead, BufReader};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::Duration;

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
    paused: Arc<(Mutex<bool>, Condvar)>,
    thread: Option<JoinHandle<()>>,
    active: bool,
}

impl AudioCapture {
    /// Start audio capture ONLY when `enabled` is true. Gracefully falls back to zeroed
    /// spectrum if `libpulse-simple.so.0` or the desktop monitor source is unavailable.
    pub fn new(enabled: bool) -> Self {
        let shared = Arc::new(RwLock::new(AudioSpectrum::default()));
        let running = Arc::new(AtomicBool::new(false));
        let paused = Arc::new((Mutex::new(false), Condvar::new()));

        if !enabled {
            return Self {
                shared,
                running,
                paused,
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
                paused,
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
                paused,
                thread: None,
                active: false,
            };
        }

        running.store(true, Ordering::Release);
        let shared_bg = shared.clone();
        let running_bg = running.clone();
        let paused_bg = paused.clone();

        let handle = thread::Builder::new()
            .name("wpe-audio".into())
            .spawn(move || {
                while running_bg.load(Ordering::Acquire) {
                    if !audio_worker(&shared_bg, &running_bg, &paused_bg) {
                        break;
                    }
                    if let Ok(guard) = paused_bg.0.lock() {
                        drop(paused_bg.1.wait_while(guard, |paused| *paused));
                    }
                }
            })
            .ok();

        let active = handle.is_some();
        if !active {
            running.store(false, Ordering::Release);
        }

        Self {
            shared,
            running,
            paused,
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
        self.shared.read().map(|g| *g).unwrap_or_default()
    }

    /// Closes the recording stream while paused, so the sound server has nothing to feed.
    pub fn set_paused(&self, paused: bool) {
        if let Ok(mut guard) = self.paused.0.lock() {
            *guard = paused;
        }
        self.paused.1.notify_all();
    }
}

impl Drop for AudioCapture {
    fn drop(&mut self) {
        self.running.store(false, Ordering::Release);
        self.set_paused(false);
        // Do not block indefinitely if pa_simple_read is waiting on silent audio sink;
        // detach cleanly if thread doesn't exit immediately.
        let _ = self.thread.take();
    }
}

/// Records until stopped, paused or failed. Returns true when it should start again after a pause.
#[cfg(not(target_os = "macos"))]
fn audio_worker(
    shared: &RwLock<AudioSpectrum>,
    running: &AtomicBool,
    paused: &(Mutex<bool>, Condvar),
) -> bool {
    let Ok(lib) = (unsafe { libloading::Library::new("libpulse-simple.so.0") }) else {
        return false;
    };

    let (pa_new, pa_read, pa_free) = unsafe {
        let Ok(n) = lib.get::<PaSimpleNewFn>(b"pa_simple_new\0") else {
            return false;
        };
        let Ok(r) = lib.get::<PaSimpleReadFn>(b"pa_simple_read\0") else {
            return false;
        };
        let Ok(f) = lib.get::<PaSimpleFreeFn>(b"pa_simple_free\0") else {
            return false;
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
        return false;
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

    let is_paused = || paused.0.lock().is_ok_and(|p| *p);
    let mut failed = false;
    while running.load(Ordering::Acquire) && !is_paused() {
        let rc = unsafe {
            pa_read(
                handle,
                interleaved.as_mut_ptr() as *mut c_void,
                std::mem::size_of_val(&interleaved),
                &mut err,
            )
        };
        if rc < 0 {
            failed = true;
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
    !failed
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

/// Lightweight background monitor detecting whether another desktop app is actively playing
/// audio (for `--noautomute` / auto-mute-when-other-audio-plays).
///
/// Asks `pactl list sink-inputs` whenever `pactl subscribe` reports a stream change (works on both
/// PulseAudio and PipeWire), skips this process's own PID / `kabe` streams, and checks `Corked: no`.
/// Fails gracefully to `false` if `pactl` is unavailable.
pub struct OtherAudioMonitor {
    playing: Arc<AtomicBool>,
    subscription: Option<Child>,
    thread: Option<JoinHandle<()>>,
}

impl OtherAudioMonitor {
    /// Starts watching ONLY when `enabled` is true (zero threads when disabled).
    /// `on_change` runs on the watcher thread whenever the answer flips.
    #[must_use]
    pub fn new(enabled: bool, on_change: impl Fn() + Send + 'static) -> Self {
        let playing = Arc::new(AtomicBool::new(false));
        let mut monitor = Self { playing: playing.clone(), subscription: None, thread: None };
        if !enabled {
            return monitor;
        }

        let mut command = Command::new("pactl");
        command.arg("subscribe").stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::null());
        let mut child = match command.spawn() {
            Ok(child) => child,
            Err(err) => {
                debug!(error = %err, "pactl unavailable; OtherAudioMonitor disabled");
                return monitor;
            }
        };
        let Some(events) = child.stdout.take() else {
            return monitor;
        };

        monitor.subscription = Some(child);
        monitor.thread = thread::Builder::new()
            .name("wpe-other-audio".into())
            .spawn(move || {
                let own_pid = std::process::id();
                let refresh = || {
                    let now = query_other_audio_playing(own_pid);
                    if playing.swap(now, Ordering::AcqRel) != now {
                        on_change();
                    }
                };
                refresh();
                let mut events = BufReader::with_capacity(16 * 1024, events);
                loop {
                    let relevant = match events.fill_buf() {
                        Ok([]) | Err(_) => break,
                        Ok(chunk) => contains(chunk, b"sink-input"),
                    };
                    let len = events.buffer().len();
                    events.consume(len);
                    if relevant {
                        // a volume slider sends bursts, let them pile up in the pipe
                        thread::sleep(Duration::from_millis(200));
                        refresh();
                    }
                }
            })
            .ok();
        monitor
    }

    #[must_use]
    pub fn is_active(&self) -> bool {
        self.thread.is_some()
    }

    /// Returns `true` if another (non-`kabe`) application currently has an uncorked, unmuted sink input.
    #[must_use]
    pub fn is_other_app_playing(&self) -> bool {
        self.playing.load(Ordering::Acquire)
    }
}

impl Drop for OtherAudioMonitor {
    fn drop(&mut self) {
        // the end of its output also ends the thread
        if let Some(mut child) = self.subscription.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|w| w == needle)
}

fn query_other_audio_playing(own_pid: u32) -> bool {
    let Ok(output) = Command::new("pactl").args(["list", "sink-inputs"]).output() else {
        return false;
    };
    if !output.status.success() {
        return false;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    parse_pactl_sink_inputs(&stdout, own_pid)
}

fn parse_pactl_sink_inputs(output: &str, own_pid: u32) -> bool {
    let own_pid_str = own_pid.to_string();
    let mut in_block = false;
    let mut uncorked = false;
    let mut muted = false;
    let mut is_self = false;

    let flush = |in_blk: bool, unc: bool, mutd: bool, me: bool| -> bool {
        in_blk && unc && !mutd && !me
    };

    for raw_line in output.lines() {
        let line = raw_line.trim();
        if line.starts_with("Sink Input #") {
            if flush(in_block, uncorked, muted, is_self) {
                return true;
            }
            in_block = true;
            uncorked = false;
            muted = false;
            is_self = false;
            continue;
        }
        if !in_block {
            continue;
        }

        if let Some(val) = line.strip_prefix("Corked:") {
            uncorked = val.trim().eq_ignore_ascii_case("no");
        } else if let Some(val) = line.strip_prefix("Mute:") {
            muted = val.trim().eq_ignore_ascii_case("yes");
        } else if let Some(val) = line.strip_prefix("application.process.id =") {
            let pid = val.trim().trim_matches('"');
            if pid == own_pid_str {
                is_self = true;
            }
        } else if let Some(val) = line.strip_prefix("application.name =") {
            let name = val.trim().trim_matches('"');
            if name.eq_ignore_ascii_case("kabe") {
                is_self = true;
            }
        }
    }

    flush(in_block, uncorked, muted, is_self)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pactl_parser_skips_self_and_corked_streams() {
        let sample = r#"
Sink Input #12
	Corked: no
	Mute: no
	Properties:
		application.name = "kabe"
		application.process.id = "999"

Sink Input #15
	Corked: yes
	Mute: no
	Properties:
		application.name = "Spotify"
		application.process.id = "1234"

Sink Input #19
	Corked: no
	Mute: yes
	Properties:
		application.name = "Firefox"
		application.process.id = "5678"
"#;
        assert!(!parse_pactl_sink_inputs(sample, 999));

        let with_other = format!(
            "{sample}\nSink Input #22\n\tCorked: no\n\tMute: no\n\tProperties:\n\t\tapplication.name = \"mpv\"\n\t\tapplication.process.id = \"4242\"\n"
        );
        assert!(parse_pactl_sink_inputs(&with_other, 999));
        // If mpv IS our own PID, ignore it.
        assert!(!parse_pactl_sink_inputs(&with_other, 4242));
    }
}
