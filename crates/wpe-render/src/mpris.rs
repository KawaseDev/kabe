//! Linux MPRIS media session monitor (the media integration of Wallpaper Engine).
//!
//! One long-lived `playerctl --follow` child reports every change, a reader thread turns the lines
//! into a [`MprisSnapshot`] and bumps an atomic revision, so the renderer only does work when
//! something changed. Covers load on their own short-lived thread.
//!
//! Without `playerctl` the monitor is inactive and wallpapers see media integration as disabled.
//!
//! `WPE_FAKE_MEDIA` replaces the real player for tests: `none`, `nocover`, `cover`, `switch` (a second
//! cover after 60 frames), or an art url.

use std::cell::Cell;
use std::io::{BufRead, BufReader};
#[cfg(target_os = "linux")]
use std::os::unix::process::CommandExt;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread;
use std::time::Duration;

use tracing::debug;

use crate::media_art::MediaCover;

const FIELD_SEP: char = '\x1f';
const PLAYERCTL_FORMAT: &str = "{{status}}\x1f{{title}}\x1f{{artist}}\x1f{{album}}\x1f{{position}}\x1f{{mpris:length}}\x1f{{mpris:artUrl}}\x1f{{xesam:albumArtist}}\x1f{{xesam:genre}}";

/// Same values as SceneScript's `MediaPlaybackEvent.PLAYBACK_*`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Playback {
    #[default]
    Stopped = 0,
    Playing = 1,
    Paused = 2,
}

/// Snapshot of the currently active media session, everything empty when there is none.
#[derive(Clone, Default)]
pub struct MprisSnapshot {
    pub playback: Playback,
    pub title: String,
    pub artist: String,
    pub album: String,
    pub album_artist: String,
    pub genres: String,
    /// Whole seconds, like `MediaTimelineEvent`.
    pub position_sec: u64,
    pub duration_sec: u64,
    pub art_url: String,
    /// Follows `art_url` once the new cover is loaded, the old one stays until then.
    pub cover: Option<Arc<MediaCover>>,
}

impl MprisSnapshot {
    #[must_use]
    pub fn same_properties(&self, other: &Self) -> bool {
        self.title == other.title
            && self.artist == other.artist
            && self.album == other.album
            && self.album_artist == other.album_artist
            && self.genres == other.genres
    }

    #[must_use]
    pub fn same_timeline(&self, other: &Self) -> bool {
        self.position_sec == other.position_sec && self.duration_sec == other.duration_sec
    }

    #[must_use]
    pub fn same_cover(&self, other: &Self) -> bool {
        match (&self.cover, &other.cover) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        }
    }
}

#[derive(Default)]
struct Inner {
    snapshot: MprisSnapshot,
    child: Option<Child>,
    stopped: bool,
}

#[derive(Default)]
struct Shared {
    inner: Mutex<Inner>,
    revision: AtomicU64,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn publish(self: &Arc<Self>, mut next: MprisSnapshot) {
        let mut inner = self.lock();
        let art_changed = next.art_url != inner.snapshot.art_url;
        next.cover = if next.art_url.is_empty() {
            None
        } else {
            inner.snapshot.cover.take()
        };
        let load_url = (art_changed && !next.art_url.is_empty()).then(|| next.art_url.clone());
        inner.snapshot = next;
        drop(inner);
        self.revision.fetch_add(1, Ordering::Release);

        if let Some(url) = load_url {
            let shared = Arc::clone(self);
            let _ = thread::Builder::new()
                .name("wpe-cover".into())
                .spawn(move || shared.load_cover(&url));
        }
    }

    fn load_cover(&self, url: &str) {
        let cover = match MediaCover::load(url) {
            Ok(c) => Some(Arc::new(c)),
            Err(e) => {
                debug!(error = %e, "album cover not loaded");
                None
            }
        };
        let mut inner = self.lock();
        // the track may have changed while we were loading
        if inner.snapshot.art_url != url {
            return;
        }
        inner.snapshot.cover = cover;
        drop(inner);
        self.revision.fetch_add(1, Ordering::Release);
    }
}

/// Background media session monitor with lock-free change detection.
pub struct MprisMonitor {
    shared: Arc<Shared>,
    active: bool,
    fake_switch_in: Cell<u32>,
}

impl MprisMonitor {
    #[must_use]
    pub fn start() -> Self {
        let shared = Arc::new(Shared::default());
        if let Ok(fake) = std::env::var("WPE_FAKE_MEDIA") {
            let fake = fake.trim();
            publish_fake(&shared, fake);
            let frames = if fake == "switch" { 60 } else { 0 };
            return Self { shared, active: true, fake_switch_in: Cell::new(frames) };
        }

        let has_playerctl = Command::new("playerctl")
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success());
        if !has_playerctl {
            debug!("playerctl unavailable; media integration disabled");
            return Self { shared, active: false, fake_switch_in: Cell::new(0) };
        }

        let shared_bg = Arc::clone(&shared);
        let active = thread::Builder::new()
            .name("wpe-mpris".into())
            .spawn(move || follow_players(&shared_bg))
            .is_ok();
        Self { shared, active, fake_switch_in: Cell::new(0) }
    }

    #[must_use]
    pub fn is_active(&self) -> bool {
        self.active
    }

    /// Returns the current state ONLY if something changed since `last_rev`.
    #[must_use]
    pub fn snapshot_if_changed(&self, last_rev: &mut u64) -> Option<MprisSnapshot> {
        if self.fake_switch_in.get() > 0 {
            self.fake_switch_in.set(self.fake_switch_in.get() - 1);
            if self.fake_switch_in.get() == 0 {
                self.shared.lock().snapshot.cover = Some(Arc::new(MediaCover::test_pattern(true)));
                self.shared.revision.fetch_add(1, Ordering::Release);
            }
        }
        let cur = self.shared.revision.load(Ordering::Acquire);
        if cur == *last_rev {
            return None;
        }
        *last_rev = cur;
        Some(self.shared.lock().snapshot.clone())
    }
}

impl Drop for MprisMonitor {
    fn drop(&mut self) {
        // killing the child ends the reader thread, nothing to wait for
        let mut inner = self.shared.lock();
        inner.stopped = true;
        if let Some(child) = inner.child.as_mut() {
            let _ = child.kill();
        }
    }
}

fn follow_players(shared: &Arc<Shared>) {
    loop {
        let mut cmd = Command::new("playerctl");
        cmd.args(["--follow", "metadata", "--format", PLAYERCTL_FORMAT])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        // dont leave playerctl behind when we get killed
        #[cfg(target_os = "linux")]
        unsafe {
            cmd.pre_exec(|| {
                libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM);
                Ok(())
            });
        }

        let stdout = {
            let mut inner = shared.lock();
            if inner.stopped {
                return;
            }
            inner.child = cmd.spawn().ok();
            inner.child.as_mut().and_then(|c| c.stdout.take())
        };
        if let Some(out) = stdout {
            for line in BufReader::new(out).split(b'\n') {
                let Ok(line) = line else { break };
                // an empty line means the last player went away
                let line = String::from_utf8_lossy(&line);
                shared.publish(parse_playerctl_output(&line).unwrap_or_default());
            }
        }

        let mut inner = shared.lock();
        if let Some(mut child) = inner.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        if inner.stopped {
            return;
        }
        drop(inner);
        shared.publish(MprisSnapshot::default());
        thread::sleep(Duration::from_secs(5));
    }
}

fn publish_fake(shared: &Arc<Shared>, mode: &str) {
    if mode == "none" {
        return;
    }
    shared.publish(MprisSnapshot {
        playback: Playback::Playing,
        title: "Fake Song".into(),
        artist: "Fake Artist".into(),
        album: "Fake Album".into(),
        album_artist: "Fake Artist".into(),
        position_sec: 60,
        duration_sec: 180,
        art_url: if mode.contains("://") { mode.into() } else { String::new() },
        ..Default::default()
    });
    if mode == "cover" || mode == "switch" {
        shared.lock().snapshot.cover = Some(Arc::new(MediaCover::test_pattern(false)));
    }
}

fn parse_playerctl_output(raw: &str) -> Option<MprisSnapshot> {
    let line = raw.trim_end_matches(['\r', '\n']);
    if line.is_empty() {
        return None;
    }
    let mut parts = line.split(FIELD_SEP).map(str::trim);
    let playback = match parts.next()?.to_ascii_lowercase().as_str() {
        "playing" => Playback::Playing,
        "paused" => Playback::Paused,
        _ => Playback::Stopped,
    };
    let mut text = || parts.next().unwrap_or("").to_string();
    let (title, artist, album) = (text(), text(), text());
    let micros = |s: String| (s.parse::<f64>().unwrap_or(0.0).max(0.0) / 1_000_000.0) as u64;
    let (position_sec, duration_sec) = (micros(text()), micros(text()));
    let (art_url, album_artist, genres) = (text(), text(), text());

    Some(MprisSnapshot {
        playback,
        title,
        artist,
        album,
        album_artist,
        genres,
        position_sec: if duration_sec > 0 { position_sec.min(duration_sec) } else { position_sec },
        duration_sec,
        art_url,
        cover: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_playerctl_metadata_line() {
        let raw = "Playing\x1fBlue Bird\x1fIkimonogakari\x1fMy Song\x1f45500000\x1f215000000\x1ffile:///tmp/cover.jpg\x1fVarious\x1fJ-Pop\n";
        let snap = parse_playerctl_output(raw).expect("valid playerctl line");
        assert_eq!(snap.playback, Playback::Playing);
        assert_eq!(snap.title, "Blue Bird");
        assert_eq!(snap.artist, "Ikimonogakari");
        assert_eq!(snap.album, "My Song");
        assert_eq!((snap.position_sec, snap.duration_sec), (45, 215));
        assert_eq!(snap.art_url, "file:///tmp/cover.jpg");
        assert_eq!(snap.album_artist, "Various");
        assert_eq!(snap.genres, "J-Pop");
    }

    #[test]
    fn paused_is_not_stopped() {
        let snap = parse_playerctl_output("Paused\x1fSong").unwrap();
        assert_eq!(snap.playback, Playback::Paused);
        assert_eq!(snap.duration_sec, 0);
    }

    #[test]
    fn empty_playerctl_output_returns_none() {
        assert!(parse_playerctl_output("").is_none());
        assert!(parse_playerctl_output("\n").is_none());
    }

    #[test]
    fn cover_is_dropped_with_its_url_and_kept_between_ticks() {
        let shared = Arc::new(Shared::default());
        publish_fake(&shared, "cover");
        shared.lock().snapshot.art_url = "x://a".into();
        let tick = MprisSnapshot { art_url: "x://a".into(), position_sec: 61, ..Default::default() };
        shared.publish(tick);
        assert!(shared.lock().snapshot.cover.is_some());
        shared.publish(MprisSnapshot::default());
        assert!(shared.lock().snapshot.cover.is_none());
    }
}
