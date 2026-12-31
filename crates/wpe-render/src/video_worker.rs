use std::ffi::OsString;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::thread::JoinHandle;

use anyhow::{Context, Result, anyhow};
use wpe_video::{DecodedFrame, HwBackend, VideoDecoder, VideoInfo};

const NO_SEEK: u64 = u64::MAX;

/// Where the container bytes of a video texture live.
#[derive(Clone)]
pub enum VideoSource {
    Memory(Arc<Vec<u8>>),
    File(PathBuf),
    /// A video stored uncompressed inside a bigger file (`.tex` in a `.pkg`), read from disk on demand.
    FileRange { path: PathBuf, start: u64, end: u64 },
}

impl VideoSource {
    /// Length of the video from its container.
    pub fn duration_sec(&self) -> Option<f64> {
        self.url()
            .and_then(|url| VideoDecoder::header_duration(url.as_ref()))
            .or_else(|| Some(self.open(false).ok()?.info().duration_sec).filter(|&d| d > 0.0))
    }

    fn url(&self) -> Option<OsString> {
        match self {
            Self::Memory(_) => None,
            Self::File(path) => Some(path.into()),
            Self::FileRange { path, start, end } => {
                // ffmpeg's subfile protocol
                let mut url = OsString::from(format!("subfile,,start,{start},end,{end},,:"));
                url.push(path);
                Some(url)
            }
        }
    }

    fn open(&self, prefer_vaapi: bool) -> Result<VideoDecoder> {
        // AVFoundation cannot open a part of a file
        #[cfg(target_os = "macos")]
        if let Self::FileRange { path, start, end } = self {
            use std::os::unix::fs::FileExt;
            let mut bytes = vec![0; (end - start) as usize];
            std::fs::File::open(path)?.read_exact_at(&mut bytes, *start)?;
            return VideoDecoder::open_memory(bytes, prefer_vaapi);
        }
        match (self, self.url()) {
            (Self::Memory(bytes), _) => VideoDecoder::open_memory(bytes.to_vec(), prefer_vaapi),
            (_, url) => VideoDecoder::open_file(url.unwrap_or_default().as_ref(), prefer_vaapi),
        }
    }
}

/// Decodes a video texture on its own thread, always one frame ahead of the render thread.
pub struct VideoWorker {
    opened: Option<Receiver<Result<VideoInfo>>>,
    frames: Option<Receiver<Result<DecodedFrame>>>,
    rgba_only: Arc<AtomicBool>,
    /// Position to jump to before the next frame, as `f64` bits. `NO_SEEK` when there is none.
    seek_to: Arc<AtomicU64>,
    thread: Option<JoinHandle<()>>,
}

impl VideoWorker {
    /// Starts opening the video, [`Self::wait_opened`] returns the outcome.
    pub fn start(
        source: VideoSource,
        prefer_vaapi: bool,
        max_size: Option<(u32, u32)>,
        want_dmabuf: bool,
    ) -> Result<Self> {
        let (open_tx, open_rx) = sync_channel(1);
        // capacity 0: the worker holds one finished frame until it is taken, so together with the
        // frame on screen it never needs more than the 3 surfaces of the VPP ring
        let (frame_tx, frame_rx) = sync_channel(0);
        let rgba_only = Arc::new(AtomicBool::new(!want_dmabuf));
        let rgba_flag = Arc::clone(&rgba_only);
        let seek_to = Arc::new(AtomicU64::new(NO_SEEK));
        let seek_flag = Arc::clone(&seek_to);
        let thread = std::thread::Builder::new()
            .name("wpe-video-tex".into())
            .spawn(move || {
                let mut decoder = match source.open(prefer_vaapi) {
                    Ok(d) => d,
                    Err(e) => {
                        let _ = open_tx.send(Err(e));
                        return;
                    }
                };
                drop(source);
                if let Some((w, h)) = max_size
                    && w > 0
                    && h > 0
                {
                    decoder.set_max_output_size(w, h);
                }
                if open_tx.send(Ok(decoder.info())).is_ok() {
                    decode_loop(&mut decoder, &frame_tx, &rgba_flag, &seek_flag);
                }
            })
            .context("failed to spawn video texture thread")?;
        Ok(Self {
            opened: Some(open_rx),
            frames: Some(frame_rx),
            rgba_only,
            seek_to,
            thread: Some(thread),
        })
    }

    pub fn wait_opened(&mut self) -> Result<VideoInfo> {
        self.opened
            .take()
            .and_then(|rx| rx.recv().ok())
            .unwrap_or_else(|| Err(anyhow!("video texture thread stopped")))
    }

    /// Next frame in stream order. Only blocks when the decoder is slower than playback.
    pub fn next_frame(&mut self) -> Result<DecodedFrame> {
        self.frames
            .as_ref()
            .and_then(|rx| rx.recv().ok())
            .unwrap_or_else(|| Err(anyhow!("video texture thread stopped")))
    }

    /// Jump to `seconds`, the next frame is the one there.
    pub fn seek(&mut self, seconds: f64) {
        self.seek_to.store(seconds.to_bits(), Ordering::Relaxed);
        // the thread already waits with the frame that would have come next
        let _ = self.next_frame();
    }

    /// Switches to CPU frames for good. A DMABUF frame that was already prepared may still arrive.
    pub fn disable_dmabuf(&self) {
        self.rgba_only.store(true, Ordering::Relaxed);
    }

    /// Lets the thread close its decoder on its own time.
    pub fn detach(mut self) {
        self.thread = None;
    }
}

impl Drop for VideoWorker {
    fn drop(&mut self) {
        self.opened = None;
        self.frames = None;
        // joined so no driver code runs while the process exits
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn decode_loop(
    decoder: &mut VideoDecoder,
    frames: &SyncSender<Result<DecodedFrame>>,
    rgba_only: &AtomicBool,
    seek_to: &AtomicU64,
) {
    loop {
        let seek = seek_to.swap(NO_SEEK, Ordering::Relaxed);
        if seek != NO_SEEK {
            decoder.seek(f64::from_bits(seek));
        }
        let vaapi = decoder.info().hw_backend == HwBackend::Vaapi;
        let frame = if vaapi && !rgba_only.load(Ordering::Relaxed) {
            decoder.next_frame_dmabuf()
        } else {
            decoder
                .next_frame_rgba()
                .map(|(width, height, data, pts_sec)| DecodedFrame::Rgba {
                    width,
                    height,
                    data,
                    pts_sec,
                    duration_sec: 0.0,
                })
        };
        if frames.send(frame).is_err() {
            return;
        }
    }
}
