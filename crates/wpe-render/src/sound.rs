//! Ambient scene sound playback (`kind=Sound` objects in `scene.json`).
//!
//! Streams `.mp3`, `.ogg`/Vorbis, `.wav`, and `.flac` tracks via `symphonia` 0.5 as 48 kHz
//! stereo `f32` PCM (decoded block by block on the mixer thread) and mixes them to PulseAudio/PipeWire via dynamically
//! loaded `libpulse-simple.so.0` (zero extra native link dependencies).
//!
//! Fails gracefully to a silent no-op if `libpulse-simple.so.0` or an audio daemon is unavailable.

use std::collections::HashMap;
use std::ffi::{CString, c_char, c_int, c_void};
use std::io::Cursor;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Result, anyhow};
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::{CODEC_TYPE_NULL, Decoder, DecoderOptions};
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::{FormatOptions, FormatReader};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;
use tracing::{debug, warn};

/// Target output sample rate used for mixing and PulseAudio playback.
pub const TARGET_SAMPLE_RATE: u32 = 48_000;
const CHANNELS: usize = 2;
const MIX_FRAMES: usize = 1024; // ~21.3 ms per chunk at 48 kHz

// PulseAudio Simple API ABI definitions (loaded dynamically via libpulse-simple.so.0).
#[repr(C)]
struct PaSampleSpec {
    format: c_int,
    rate: u32,
    channels: u8,
}

#[repr(C)]
struct PaBufferAttr {
    maxlength: u32,
    tlength: u32,
    prebuf: u32,
    minreq: u32,
    fragsize: u32,
}

const PA_STREAM_PLAYBACK: c_int = 1;
const PA_SAMPLE_FLOAT32LE: c_int = 5;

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

type PaSimpleWriteFn = unsafe extern "C" fn(
    s: *mut c_void,
    data: *const c_void,
    bytes: usize,
    error: *mut c_int,
) -> c_int;

type PaSimpleFreeFn = unsafe extern "C" fn(s: *mut c_void);

/// Wallpaper Engine `playbackmode` for a `kind=Sound` scene object.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SoundPlaybackMode {
    /// Loop continuously (`"loop"`).
    #[default]
    Loop,
    /// Pick tracks randomly and repeat (`"random"`).
    Random,
    /// Play once (`"single"`).
    Single,
}

impl SoundPlaybackMode {
    /// Parses a `scene.json` `playbackmode` string (`"loop"`, `"random"`, `"single"`).
    #[must_use]
    pub fn parse_str(raw: Option<&str>) -> Self {
        match raw.unwrap_or("loop").trim().to_ascii_lowercase().as_str() {
            "random" => Self::Random,
            "single" => Self::Single,
            _ => Self::Loop,
        }
    }
}

/// One sound layer's raw encoded audio payloads extracted from a scene `.pkg` or folder.
#[derive(Debug, Clone)]
pub struct SoundLayerSpec {
    /// Index of the scene object, scripts control the layer by it.
    pub layer: usize,
    /// Layer name (used by SceneScript `trigger_layer(name)`).
    pub name: String,
    /// Raw encoded audio file bytes (`.mp3`, `.ogg`, `.wav`, `.flac`).
    pub tracks: Vec<Vec<u8>>,
    /// Per-layer volume (`0.0..=1.0`).
    pub volume: f32,
    /// Playback repetition mode.
    pub mode: SoundPlaybackMode,
    /// When `true`, stay silent until explicitly triggered via [`SceneSoundPlayer::trigger_layer`].
    pub start_silent: bool,
}

/// Encoded audio file bytes shared between ambient playback and one-shot triggers.
type EncodedTrack = Arc<[u8]>;

/// Runtime state of a single ambient sound layer inside the mixer.
pub struct SoundLayer {
    layer: usize,
    pub name: String,
    tracks: Vec<EncodedTrack>,
    pub volume: f32,
    pub mode: SoundPlaybackMode,
    pub start_silent: bool,
    active: bool,
    current_track: usize,
    /// Decoder of `tracks[current_track]`, opened when playback reaches it.
    stream: Option<TrackStream>,
}

impl SoundLayer {
    fn mix_into(&mut self, out: &mut [f32], frames: usize, rng: &mut u64) {
        if !self.active || self.tracks.is_empty() || self.volume <= 1e-5 {
            return;
        }
        let vol = self.volume.clamp(0.0, 1.0);
        let mut written = 0usize;

        let mut empty_tracks = 0;

        while written < frames && self.active {
            if self.stream.is_none() {
                let track = &self.tracks[self.current_track % self.tracks.len()];
                self.stream = TrackStream::open(track).ok();
            }
            let mixed = self
                .stream
                .as_mut()
                .map_or(0, |s| s.mix_into(&mut out[written * CHANNELS..frames * CHANNELS], vol));
            written += mixed;
            empty_tracks = if mixed > 0 { 0 } else { empty_tracks + 1 };
            if empty_tracks > self.tracks.len() {
                self.active = false;
            } else if written < frames && !self.advance_track(rng) {
                break;
            }
        }
    }

    fn advance_track(&mut self, rng: &mut u64) -> bool {
        self.stream = None;
        match self.mode {
            SoundPlaybackMode::Loop => {
                self.current_track = (self.current_track + 1) % self.tracks.len();
                true
            }
            SoundPlaybackMode::Random => {
                if self.tracks.len() > 1 {
                    let mut next = (xorshift64(rng) as usize) % self.tracks.len();
                    if next == self.current_track {
                        next = (next + 1) % self.tracks.len();
                    }
                    self.current_track = next;
                }
                true
            }
            SoundPlaybackMode::Single => {
                if self.current_track + 1 < self.tracks.len() {
                    self.current_track += 1;
                    true
                } else {
                    self.active = false;
                    false
                }
            }
        }
    }
}

struct OneShot {
    stream: TrackStream,
    volume: f32,
}

impl OneShot {
    fn mix_into(&mut self, out: &mut [f32]) -> bool {
        self.stream.mix_into(out, self.volume.clamp(0.0, 1.0)) * CHANNELS == out.len()
    }
}

struct MixerState {
    layers: Vec<SoundLayer>,
    layer_lookup: HashMap<String, usize>,
    next_trigger: HashMap<String, usize>,
    one_shots: Vec<OneShot>,
    rng: u64,
}

impl MixerState {
    fn has_playing(&self) -> bool {
        !self.one_shots.is_empty() || self.layers.iter().any(|l| l.active && l.volume > 1e-5)
    }

    fn mix_block(&mut self, out: &mut [f32], frames: usize, master_volume: f32) {
        let sample_count = frames * CHANNELS;
        out[..sample_count].fill(0.0);

        for layer in &mut self.layers {
            layer.mix_into(&mut out[..sample_count], frames, &mut self.rng);
        }
        self.one_shots
            .retain_mut(|s| s.mix_into(&mut out[..sample_count]));

        if master_volume <= 1e-5 {
            out[..sample_count].fill(0.0);
            return;
        }
        for s in &mut out[..sample_count] {
            *s = (*s * master_volume).clamp(-1.0, 1.0);
        }
    }
}

fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    if x == 0 {
        x = 0x9E37_79B9_7F4A_7C15;
    }
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

/// Decodes one audio file (`.mp3`, `.ogg`/Vorbis, `.wav`, `.flac`) packet by packet into stereo
/// `f32` PCM resampled to `TARGET_SAMPLE_RATE` (48 kHz).
struct TrackStream {
    format: Box<dyn FormatReader>,
    decoder: Box<dyn Decoder>,
    track_id: u32,
    sample_buf: Option<SampleBuffer<f32>>,
    src_rate: u32,
    /// Decoded stereo source frames that are still needed, `src[0]` is source frame `src_start`.
    src: Vec<f32>,
    src_start: usize,
    /// Output frames produced so far.
    out_frame: usize,
    ended: bool,
}

impl TrackStream {
    fn open(bytes: &EncodedTrack) -> Result<Self> {
        if bytes.is_empty() {
            return Err(anyhow!("audio payload is empty"));
        }

        let mut hint = Hint::new();
        if bytes.len() >= 4 {
            if &bytes[0..4] == b"RIFF" {
                hint.with_extension("wav");
            } else if &bytes[0..4] == b"OggS" {
                hint.with_extension("ogg");
            } else if &bytes[0..4] == b"fLaC" {
                hint.with_extension("flac");
            } else if &bytes[0..3] == b"ID3" || (bytes[0] == 0xFF && (bytes[1] & 0xE0) == 0xE0) {
                hint.with_extension("mp3");
            }
        }

        let mss = MediaSourceStream::new(Box::new(Cursor::new(Arc::clone(bytes))), Default::default());
        let format = symphonia::default::get_probe()
            .format(
                &hint,
                mss,
                &FormatOptions::default(),
                &MetadataOptions::default(),
            )
            .map_err(|e| anyhow!("failed to probe audio format: {e}"))?
            .format;
        let track = format
            .tracks()
            .iter()
            .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
            .ok_or_else(|| anyhow!("no decodable audio track found"))?;
        let decoder = symphonia::default::get_codecs()
            .make(&track.codec_params, &DecoderOptions::default())
            .map_err(|e| anyhow!("failed to create audio decoder: {e}"))?;

        Ok(Self {
            track_id: track.id,
            src_rate: track.codec_params.sample_rate.unwrap_or(TARGET_SAMPLE_RATE).max(1),
            format,
            decoder,
            sample_buf: None,
            src: Vec::new(),
            src_start: 0,
            out_frame: 0,
            ended: false,
        })
    }

    /// Adds up to `out.len() / 2` frames to `out`. Returns less than that only at the end of the track.
    fn mix_into(&mut self, out: &mut [f32], vol: f32) -> usize {
        let frames = out.len() / CHANNELS;
        let mut written = 0;
        while written < frames {
            let ratio = f64::from(self.src_rate) / f64::from(TARGET_SAMPLE_RATE);
            let src_end = self.src_start + self.src.len() / CHANNELS;
            let src_pos = self.out_frame as f64 * ratio;
            let idx0 = src_pos as usize;
            if idx0 + 1 >= src_end {
                if !self.ended {
                    self.src.drain(..(idx0.min(src_end) - self.src_start) * CHANNELS);
                    self.src_start = idx0.min(src_end);
                    self.decode_packet();
                    continue;
                }
                if (self.out_frame as f64) >= (src_end as f64 / ratio).round() || self.src.is_empty() {
                    break;
                }
            }
            let last = self.src.len() / CHANNELS - 1;
            let i0 = (idx0 - self.src_start).min(last);
            let i1 = (i0 + 1).min(last);
            let frac = (src_pos - idx0 as f64) as f32;
            for ch in 0..CHANNELS {
                out[written * CHANNELS + ch] +=
                    (self.src[i0 * CHANNELS + ch] * (1.0 - frac) + self.src[i1 * CHANNELS + ch] * frac) * vol;
            }
            self.out_frame += 1;
            written += 1;
        }
        written
    }

    /// Appends the next packet to `src`, or sets `ended`.
    fn decode_packet(&mut self) {
        let Ok(packet) = self.format.next_packet() else {
            self.ended = true;
            return;
        };
        if packet.track_id() != self.track_id {
            return;
        }
        let decoded = match self.decoder.decode(&packet) {
            Ok(d) => d,
            Err(SymphoniaError::IoError(_) | SymphoniaError::DecodeError(_)) => return,
            Err(_) => {
                self.ended = true;
                return;
            }
        };

        let spec = *decoded.spec();
        let ch = spec.channels.count().max(1);
        self.src_rate = spec.rate.max(1);
        if self.sample_buf.as_ref().is_none_or(|b| b.capacity() < decoded.frames() * ch) {
            self.sample_buf = Some(SampleBuffer::new(decoded.capacity() as u64, spec));
        }
        let Some(buf) = self.sample_buf.as_mut() else {
            return;
        };
        buf.copy_interleaved_ref(decoded);
        for frame in buf.samples().chunks_exact(ch) {
            let (l, r) = match frame {
                [mono] => (*mono, *mono),
                [l, r] => (*l, *r),
                _ => {
                    let extra = frame[2..].iter().sum::<f32>() * (0.5 / (ch - 2) as f32);
                    (frame[0] + extra, frame[1] + extra)
                }
            };
            self.src.extend_from_slice(&[l, r]);
        }
    }
}

/// Decodes arbitrary supported audio bytes (`.mp3`, `.ogg`/Vorbis, `.wav`, `.flac`) into
/// interleaved stereo `f32` PCM resampled to `TARGET_SAMPLE_RATE` (48 kHz).
pub fn decode_audio_to_stereo_f32(bytes: &[u8]) -> Result<Vec<f32>> {
    let mut stream = TrackStream::open(&bytes.into())?;
    let mut stereo = Vec::new();
    loop {
        let start = stereo.len();
        stereo.resize(start + MIX_FRAMES * CHANNELS, 0.0);
        let frames = stream.mix_into(&mut stereo[start..], 1.0);
        if frames < MIX_FRAMES {
            stereo.truncate(start + frames * CHANNELS);
            break;
        }
    }
    if stereo.is_empty() {
        return Err(anyhow!("decoded audio stream contained zero samples"));
    }
    Ok(stereo)
}

/// Manages live mixing & playback of all `kind=Sound` layers in an active scene wallpaper.
///
/// Opens `libpulse-simple.so.0` lazily on a background thread only when at least one track
/// decodes cleanly, and falls back gracefully to a silent no-op if unavailable.
pub struct SceneSoundPlayer {
    mixer: Arc<Mutex<MixerState>>,
    running: Arc<AtomicBool>,
    paused: Arc<AtomicBool>,
    muted: Arc<AtomicBool>,
    master_volume_bits: Arc<AtomicU32>,
    wake: Arc<(Mutex<()>, Condvar)>,
    thread: Option<JoinHandle<()>>,
    layer_count: usize,
    output_active: bool,
}

impl SceneSoundPlayer {
    /// Starts ambient sound playback for `specs` at `master_volume` (`0.0..=1.0`).
    #[must_use]
    pub fn start(specs: Vec<SoundLayerSpec>, master_volume: f32, start_paused: bool) -> Self {
        let master = master_volume.clamp(0.0, 1.0);
        let seed = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0xCAFE_BABE_1234_5678);

        let mut layers = Vec::new();
        let mut layer_lookup = HashMap::new();
        let mut next_trigger = HashMap::new();
        let mut rng = seed ^ 0x5A5A_5A5A_5A5A_5A5A;

        for spec in specs {
            if spec.tracks.is_empty() {
                continue;
            }
            let mut tracks: Vec<EncodedTrack> = Vec::with_capacity(spec.tracks.len());
            for raw in spec.tracks {
                let track = EncodedTrack::from(raw);
                match TrackStream::open(&track) {
                    Ok(_) => tracks.push(track),
                    Err(err) => {
                        warn!(layer = %spec.name, error = %err, "failed to decode scene sound track");
                    }
                }
            }
            if tracks.is_empty() {
                continue;
            }

            let start_idx = if spec.mode == SoundPlaybackMode::Random && tracks.len() > 1 {
                (xorshift64(&mut rng) as usize) % tracks.len()
            } else {
                0
            };

            let idx = layers.len();
            layer_lookup.insert(spec.name.clone(), idx);
            next_trigger.insert(spec.name.clone(), 0);
            layers.push(SoundLayer {
                layer: spec.layer,
                name: spec.name,
                tracks,
                volume: spec.volume.clamp(0.0, 1.0),
                mode: spec.mode,
                start_silent: spec.start_silent,
                active: !spec.start_silent,
                current_track: start_idx,
                stream: None,
            });
        }

        let layer_count = layers.len();
        let mixer = Arc::new(Mutex::new(MixerState {
            layers,
            layer_lookup,
            next_trigger,
            one_shots: Vec::new(),
            rng,
        }));
        let running = Arc::new(AtomicBool::new(false));
        let paused = Arc::new(AtomicBool::new(start_paused));
        let muted = Arc::new(AtomicBool::new(false));
        let master_volume_bits = Arc::new(AtomicU32::new(master.to_bits()));
        let wake = Arc::new((Mutex::new(()), Condvar::new()));

        if layer_count == 0 {
            return Self {
                mixer,
                running,
                paused,
                muted,
                master_volume_bits,
                wake,
                thread: None,
                layer_count: 0,
                output_active: false,
            };
        }

        // Probe libpulse-simple before spawning the background mixer thread.
        let lib_ok = unsafe { libloading::Library::new("libpulse-simple.so.0") }.is_ok();
        if !lib_ok {
            debug!("libpulse-simple.so.0 unavailable; scene sound playback disabled");
            return Self {
                mixer,
                running,
                paused,
                muted,
                master_volume_bits,
                wake,
                thread: None,
                layer_count,
                output_active: false,
            };
        }

        running.store(true, Ordering::Release);
        let mixer_bg = Arc::clone(&mixer);
        let running_bg = Arc::clone(&running);
        let paused_bg = Arc::clone(&paused);
        let muted_bg = Arc::clone(&muted);
        let vol_bg = Arc::clone(&master_volume_bits);
        let wake_bg = Arc::clone(&wake);

        let thread = thread::Builder::new()
            .name("wpe-sound".into())
            .spawn(move || {
                sound_worker(mixer_bg, running_bg, paused_bg, muted_bg, vol_bg, wake_bg);
            })
            .ok();

        let output_active = thread.is_some();
        if !output_active {
            running.store(false, Ordering::Release);
        }

        Self {
            mixer,
            running,
            paused,
            muted,
            master_volume_bits,
            wake,
            thread,
            layer_count,
            output_active,
        }
    }

    /// Triggers a one-shot instance of the named `kind=Sound` layer (for SceneScript `layer.play()`).
    pub fn trigger_layer(&mut self, name: &str) {
        if self.is_paused() || self.is_muted() || self.master_volume() <= 1e-4 {
            return;
        }
        if let Ok(mut guard) = self.mixer.lock() {
            let Some(&layer_idx) = guard.layer_lookup.get(name) else {
                return;
            };
            let track_count = guard.layers[layer_idx].tracks.len();
            if track_count == 0 {
                return;
            }
            let counter = guard.next_trigger.entry(name.to_string()).or_insert(0);
            let t_idx = *counter % track_count;
            *counter = counter.wrapping_add(1);
            let track = Arc::clone(&guard.layers[layer_idx].tracks[t_idx]);
            let volume = guard.layers[layer_idx].volume;
            if let Ok(stream) = TrackStream::open(&track) {
                guard.one_shots.push(OneShot { stream, volume });
            }
        }
        self.notify_worker();
    }

    fn change_layer(&self, layer: usize, change: impl FnOnce(&mut SoundLayer)) {
        if let Ok(mut mixer) = self.mixer.lock()
            && let Some(l) = mixer.layers.iter_mut().find(|l| l.layer == layer)
        {
            change(l);
        }
        self.notify_worker();
    }

    /// Start a layer, or resume it when it was paused.
    pub fn play_layer(&mut self, layer: usize) {
        self.change_layer(layer, |l| {
            if !l.active && l.stream.is_none() && l.mode == SoundPlaybackMode::Single {
                l.current_track = 0;
            }
            l.active = true;
        });
    }

    pub fn pause_layer(&mut self, layer: usize) {
        self.change_layer(layer, |l| l.active = false);
    }

    pub fn stop_layer(&mut self, layer: usize) {
        self.change_layer(layer, |l| {
            l.active = false;
            l.stream = None;
        });
    }

    /// Updates a layer's volume (`0.0..=1.0`).
    pub fn set_layer_volume(&mut self, layer: usize, volume: f32) {
        self.change_layer(layer, |l| l.volume = volume.clamp(0.0, 1.0));
    }

    /// Layers that were stopped or played to their end.
    #[must_use]
    pub fn stopped_layers(&self) -> Vec<usize> {
        self.mixer.lock().map_or_else(
            |_| Vec::new(),
            |m| m.layers.iter().filter(|l| !l.active && l.stream.is_none()).map(|l| l.layer).collect(),
        )
    }

    /// Updates master output volume (`0.0..=1.0`).
    pub fn set_master_volume(&mut self, volume: f32) {
        self.master_volume_bits
            .store(volume.clamp(0.0, 1.0).to_bits(), Ordering::Release);
        self.notify_worker();
    }

    /// Returns the current master volume (`0.0..=1.0`).
    #[must_use]
    pub fn master_volume(&self) -> f32 {
        f32::from_bits(self.master_volume_bits.load(Ordering::Acquire))
    }

    /// Mutes or unmutes output without resetting playback cursors.
    pub fn set_muted(&mut self, muted: bool) {
        self.muted.store(muted, Ordering::Release);
        self.notify_worker();
    }

    #[must_use]
    pub fn is_muted(&self) -> bool {
        self.muted.load(Ordering::Acquire)
    }

    /// Pauses or resumes all sound layers cleanly.
    pub fn set_paused(&mut self, paused: bool) {
        self.paused.store(paused, Ordering::Release);
        self.notify_worker();
    }

    #[must_use]
    pub fn is_paused(&self) -> bool {
        self.paused.load(Ordering::Acquire)
    }

    /// Whether a PulseAudio/PipeWire playback stream was successfully launched.
    #[must_use]
    pub fn is_output_active(&self) -> bool {
        self.output_active
    }

    /// Number of loaded sound layers (ambient + triggerable).
    #[must_use]
    pub fn active_layer_count(&self) -> usize {
        self.layer_count
    }

    /// Stops all sound layers and joins the background mixer thread cleanly.
    pub fn stop(&mut self) {
        self.running.store(false, Ordering::Release);
        self.notify_worker();
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
        if let Ok(mut guard) = self.mixer.lock() {
            guard.layers.clear();
            guard.layer_lookup.clear();
            guard.next_trigger.clear();
            guard.one_shots.clear();
        }
        self.layer_count = 0;
        self.output_active = false;
    }

    fn notify_worker(&self) {
        let (lock, cvar) = &*self.wake;
        if let Ok(_g) = lock.lock() {
            cvar.notify_all();
        }
    }
}

impl Drop for SceneSoundPlayer {
    fn drop(&mut self) {
        self.stop();
    }
}

fn sound_worker(
    mixer: Arc<Mutex<MixerState>>,
    running: Arc<AtomicBool>,
    paused: Arc<AtomicBool>,
    muted: Arc<AtomicBool>,
    master_volume_bits: Arc<AtomicU32>,
    wake: Arc<(Mutex<()>, Condvar)>,
) {
    let Ok(lib) = (unsafe { libloading::Library::new("libpulse-simple.so.0") }) else {
        return;
    };

    let (pa_new, pa_write, pa_free) = unsafe {
        let Ok(n) = lib.get::<PaSimpleNewFn>(b"pa_simple_new\0") else {
            return;
        };
        let Ok(w) = lib.get::<PaSimpleWriteFn>(b"pa_simple_write\0") else {
            return;
        };
        let Ok(f) = lib.get::<PaSimpleFreeFn>(b"pa_simple_free\0") else {
            return;
        };
        (*n, *w, *f)
    };

    let app_name = CString::new("kabe").unwrap();
    let stream_name = CString::new("wallpaper-sound").unwrap();

    let ss = PaSampleSpec {
        format: PA_SAMPLE_FLOAT32LE,
        rate: TARGET_SAMPLE_RATE,
        channels: CHANNELS as u8,
    };
    let chunk_bytes = (MIX_FRAMES * CHANNELS * std::mem::size_of::<f32>()) as u32;
    let attr = PaBufferAttr {
        maxlength: chunk_bytes * 6,
        tlength: chunk_bytes * 4,
        prebuf: chunk_bytes * 2,
        minreq: chunk_bytes,
        fragsize: u32::MAX,
    };

    let mut err: c_int = 0;
    // opened on the first audible block, a silent wallpaper never talks to the audio daemon
    let mut handle: *mut c_void = std::ptr::null_mut();
    let mut mix_buf = vec![0.0f32; MIX_FRAMES * CHANNELS];
    loop {
        let master = {
            let (lock, cvar) = &*wake;
            let Ok(mut guard) = lock.lock() else {
                break;
            };
            loop {
                if !running.load(Ordering::Acquire) {
                    if !handle.is_null() {
                        unsafe { pa_free(handle) };
                    }
                    return;
                }
                let master = f32::from_bits(master_volume_bits.load(Ordering::Acquire));
                if !paused.load(Ordering::Acquire)
                    && !muted.load(Ordering::Acquire)
                    && mixer.lock().is_ok_and(|m| m.has_playing())
                {
                    break master;
                }
                let silenced = paused.load(Ordering::Acquire) || muted.load(Ordering::Acquire);
                if silenced && !handle.is_null() {
                    // an open stream keeps the sound server running even without data
                    unsafe { pa_free(handle) };
                    handle = std::ptr::null_mut();
                }
                let Ok(g) = cvar.wait(guard) else {
                    return;
                };
                guard = g;
            }
        };

        if handle.is_null() {
            handle = unsafe {
                pa_new(
                    std::ptr::null(),
                    app_name.as_ptr(),
                    PA_STREAM_PLAYBACK,
                    std::ptr::null(),
                    stream_name.as_ptr(),
                    &ss,
                    std::ptr::null(),
                    &attr,
                    &mut err,
                )
            };
            if handle.is_null() {
                warn!(pa_err = err, "PulseAudio playback unavailable; scene sound disabled");
                return;
            }
            debug!("PulseAudio ambient scene sound playback started (48 kHz stereo f32)");
        }

        if let Ok(mut guard) = mixer.lock() {
            guard.mix_block(&mut mix_buf, MIX_FRAMES, master);
        } else {
            break;
        }

        let rc = unsafe {
            pa_write(
                handle,
                mix_buf.as_ptr() as *const c_void,
                mix_buf.len() * std::mem::size_of::<f32>(),
                &mut err,
            )
        };
        if rc < 0 {
            warn!(pa_err = err, "PulseAudio write failed; stopping scene sound");
            break;
        }
    }

    if handle.is_null() {
        return;
    }
    unsafe {
        pa_free(handle);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_sine_wav_bytes(sample_rate: u32, channels: u16, frames: u32) -> Vec<u8> {
        let block_align = channels * 2;
        let data_len = frames * u32::from(block_align);
        let riff_len = 36 + data_len;
        let mut out = Vec::with_capacity((44 + data_len) as usize);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&riff_len.to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes()); // PCM
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&sample_rate.to_le_bytes());
        out.extend_from_slice(&(sample_rate * u32::from(block_align)).to_le_bytes());
        out.extend_from_slice(&block_align.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_len.to_le_bytes());

        for i in 0..frames {
            let s = ((i as f32 * 440.0 * std::f32::consts::TAU / sample_rate as f32).sin() * 16000.0)
                as i16;
            for _ in 0..channels {
                out.extend_from_slice(&s.to_le_bytes());
            }
        }
        out
    }

    #[test]
    fn decodes_and_resamples_mono_wav_to_48k_stereo() {
        let wav = build_sine_wav_bytes(44_100, 1, 4410); // 100 ms
        let pcm = decode_audio_to_stereo_f32(&wav).expect("mono 44.1k WAV should decode");
        let frames = pcm.len() / 2;
        assert!(
            (frames as i32 - 4800).abs() <= 4,
            "expected ~4800 frames at 48 kHz, got {frames}"
        );
        // Mono should duplicate evenly across L/R.
        assert!((pcm[100] - pcm[101]).abs() < 1e-6);
        // Signal should have non-zero amplitude.
        assert!(pcm.iter().any(|&v| v.abs() > 0.1));
    }

    #[test]
    fn mixer_handles_loop_single_trigger_and_volume() {
        let mut wav = build_sine_wav_bytes(48_000, 2, 4);
        for sample in wav[44..].chunks_exact_mut(2) {
            sample.copy_from_slice(&16_384i16.to_le_bytes()); // 0.5
        }
        let track = EncodedTrack::from(wav);
        let mut state = MixerState {
            layers: vec![
                SoundLayer {
                    layer: 0,
                    name: "bed".into(),
                    tracks: vec![Arc::clone(&track)],
                    volume: 0.5,
                    mode: SoundPlaybackMode::Loop,
                    start_silent: false,
                    active: true,
                    current_track: 0,
                    stream: None,
                },
                SoundLayer {
                    layer: 1,
                    name: "once".into(),
                    tracks: vec![Arc::clone(&track)],
                    volume: 0.25,
                    mode: SoundPlaybackMode::Single,
                    start_silent: false,
                    active: true,
                    current_track: 0,
                    stream: None,
                },
            ],
            layer_lookup: HashMap::new(),
            next_trigger: HashMap::new(),
            one_shots: vec![OneShot {
                stream: TrackStream::open(&track).unwrap(),
                volume: 0.25,
            }],
            rng: 42,
        };

        let mut out = [0.0f32; 16]; // 8 stereo frames
        state.mix_block(&mut out, 8, 1.0);
        // First 4 frames: 0.5*0.5 + 0.5*0.25 + 0.5*0.25 = 0.5
        assert!((out[0] - 0.5).abs() < 1e-6);
        // Last 4 frames: only looping bed remains = 0.25
        assert!((out[8] - 0.25).abs() < 1e-6);
        assert!(!state.layers[1].active);
        assert!(state.one_shots.is_empty());
    }

    #[test]
    fn sound_playback_mode_parses_we_strings() {
        assert_eq!(SoundPlaybackMode::parse_str(None), SoundPlaybackMode::Loop);
        assert_eq!(
            SoundPlaybackMode::parse_str(Some("random")),
            SoundPlaybackMode::Random
        );
        assert_eq!(
            SoundPlaybackMode::parse_str(Some("SINGLE")),
            SoundPlaybackMode::Single
        );
    }

    #[test]
    fn empty_player_is_inert_and_handles_controls() {
        let mut player = SceneSoundPlayer::start(Vec::new(), 0.5, false);
        assert_eq!(player.active_layer_count(), 0);
        assert!(!player.is_output_active());
        player.set_master_volume(0.8);
        assert!((player.master_volume() - 0.8).abs() < 1e-6);
        player.set_muted(true);
        assert!(player.is_muted());
        player.set_paused(true);
        assert!(player.is_paused());
        player.trigger_layer("missing");
        player.stop();
    }
}
