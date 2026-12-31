//! When the next frame of a wallpaper is due.

use std::time::{Duration, Instant};

/// Keeps a steady rate without drifting, and starts over instead of catching up after a stall.
pub struct FrameClock {
    pub next: Instant,
}

impl FrameClock {
    pub fn new(now: Instant) -> Self {
        Self { next: now }
    }

    pub fn due(&self, now: Instant) -> bool {
        now >= self.next
    }

    pub fn advance(&mut self, now: Instant, period: Duration) {
        self.next += period;
        if self.next <= now {
            self.next = now + period;
        }
    }
}

/// Maps the frames of a video onto a capped output rate at the right playback speed.
pub struct VideoClock {
    min_period: f64,
    speed: f64,
    /// How far the wall clock ran ahead of the decoded frames, in seconds.
    behind: f64,
}

impl VideoClock {
    pub fn new(max_fps: u32, speed: f32) -> Self {
        Self {
            min_period: 1.0 / f64::from(max_fps.max(1)),
            speed: f64::from(speed),
            behind: 0.0,
        }
    }

    /// Call with the duration of every decoded frame. `None` when the frame is already over and
    /// the next one has to be decoded, else how long to show it.
    pub fn show(&mut self, duration_sec: f64) -> Option<Duration> {
        let duration = duration_sec / self.speed;
        if self.behind >= duration * 0.5 {
            self.behind -= duration;
            return None;
        }
        // a 60.05 fps video on a 60 fps cap must not drop a frame every few seconds
        let period = if duration >= self.min_period * 0.98 { duration } else { self.min_period };
        self.behind += period - duration;
        Some(Duration::from_secs_f64(period))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn play(video_fps: f64, cap: u32, speed: f32) -> (f64, f64) {
        let mut clock = VideoClock::new(cap, speed);
        let (mut wall, mut video, mut shown) = (0.0, 0.0, 0u32);
        while wall < 100.0 {
            video += 1.0 / video_fps;
            if let Some(period) = clock.show(1.0 / video_fps) {
                wall += period.as_secs_f64();
                shown += 1;
            }
        }
        (f64::from(shown) / wall, video / wall)
    }

    #[test]
    fn video_keeps_its_speed_at_any_cap() {
        for (fps, cap, speed, shown) in [
            (24.0, 60, 1.0, 24.0),
            (60.0, 60, 1.0, 60.0),
            (60.05, 60, 1.0, 60.05),
            (60.0, 30, 1.0, 30.0),
            (120.0, 60, 1.0, 60.0),
            (60.0, 24, 1.0, 24.0),
            (60.0, 60, 2.0, 60.0),
            (30.0, 60, 0.5, 15.0),
        ] {
            let (rate, played) = play(fps, cap, speed);
            assert!((rate - shown).abs() < 0.1, "{fps} fps at cap {cap}: {rate}");
            assert!((played - f64::from(speed)).abs() < 0.01, "{fps} fps at cap {cap} speed {speed}: {played}");
        }
    }

    #[test]
    fn frame_clock_does_not_drift_and_never_bursts() {
        let start = Instant::now();
        let period = Duration::from_millis(10);
        let mut clock = FrameClock::new(start);
        for i in 0..100u32 {
            // every wakeup is a little late
            clock.advance(start + period * i + Duration::from_millis(1), period);
        }
        assert_eq!(clock.next, start + period * 100);

        let late = start + Duration::from_secs(5);
        clock.advance(late, period);
        assert_eq!(clock.next, late + period);
    }
}
