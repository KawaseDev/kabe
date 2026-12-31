use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::mpsc::{Receiver, Sender, SyncSender, channel, sync_channel};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use anyhow::{Context, Result, anyhow};
use wpe_core::AssetBytes;
use wpe_formats::{TexFile, TexLayout};

const MAX_THREADS: usize = 8;
/// Decoded textures that may wait for their upload, keeps the peak memory of a big scene down.
const MAX_WAITING: usize = 4;

type Job = (usize, TexLayout, AssetBytes);
type Decoded = (usize, Result<TexFile>);

/// Decodes `.tex` pixels on background threads while the scene keeps loading.
pub struct TexLoader {
    jobs: Option<Sender<Job>>,
    decoded: Receiver<Decoded>,
    threads: Vec<JoinHandle<()>>,
    pending: usize,
}

impl TexLoader {
    pub fn start() -> Result<Self> {
        let (job_tx, job_rx) = channel::<Job>();
        let (done_tx, done_rx) = sync_channel(MAX_WAITING);
        let job_rx = Arc::new(Mutex::new(job_rx));
        let count = std::thread::available_parallelism().map_or(2, |n| n.get()).min(MAX_THREADS);
        let mut threads = Vec::with_capacity(count);
        for _ in 0..count {
            let jobs = Arc::clone(&job_rx);
            let done = done_tx.clone();
            let thread = std::thread::Builder::new()
                .name("wpe-tex-decode".into())
                .spawn(move || decode_jobs(&jobs, &done))
                .context("failed to spawn texture decode thread")?;
            threads.push(thread);
        }
        Ok(Self {
            jobs: Some(job_tx),
            decoded: done_rx,
            threads,
            pending: 0,
        })
    }

    pub fn submit(&mut self, idx: usize, layout: TexLayout, bytes: AssetBytes) {
        if let Some(jobs) = &self.jobs
            && jobs.send((idx, layout, bytes)).is_ok()
        {
            self.pending += 1;
        }
    }

    /// A texture that finished decoding. `wait` blocks for the next one, `None` means nothing is left.
    pub fn next_decoded(&mut self, wait: bool) -> Option<Decoded> {
        if self.pending == 0 {
            return None;
        }
        let decoded = if wait {
            self.decoded.recv().ok()
        } else {
            self.decoded.try_recv().ok()
        }?;
        self.pending -= 1;
        Some(decoded)
    }
}

impl Drop for TexLoader {
    fn drop(&mut self) {
        self.jobs = None;
        while self.next_decoded(true).is_some() {}
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
    }
}

fn decode_jobs(jobs: &Mutex<Receiver<Job>>, done: &SyncSender<Decoded>) {
    loop {
        let job = match jobs.lock() {
            Ok(rx) => rx.recv(),
            Err(_) => return,
        };
        let Ok((idx, layout, bytes)) = job else {
            return;
        };
        // a decoder panic must not leave the scene waiting for this texture
        let decoded = catch_unwind(AssertUnwindSafe(|| layout.decode(&bytes)))
            .unwrap_or_else(|_| Err(anyhow!("TEX decoder panicked")));
        if done.send((idx, decoded)).is_err() {
            return;
        }
    }
}
