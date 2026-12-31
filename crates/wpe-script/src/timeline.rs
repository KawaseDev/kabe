//! Playback state of property timelines (`"animation"` blocks in scene.json).
//!
//! The renderer owns the keyframes and samples them at [`ScriptTimeline::frame`]. The clock lives here so
//! `thisObject.getAnimation()` can start, stop and scrub it.

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TimelineMode {
    #[default]
    Loop,
    Mirror,
    Single,
}

impl TimelineMode {
    pub fn parse(mode: &str) -> Self {
        match mode.trim().to_ascii_lowercase().as_str() {
            "single" => Self::Single,
            "mirror" => Self::Mirror,
            _ => Self::Loop,
        }
    }
}

/// Property a timeline is attached to, as scripts and animation groups name it.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct TimelineKey {
    /// Effect index for shader constants, `None` for properties of the layer itself.
    pub effect: Option<usize>,
    pub pass: usize,
    pub property: String,
}

#[derive(Debug, Clone, Default)]
pub struct ScriptTimeline {
    pub key: TimelineKey,
    pub name: String,
    /// Timeline that drives the clock of this one. Its own index when it is not a child of a group.
    pub owner: usize,
    pub fps: f32,
    pub frame_count: f32,
    pub mode: TimelineMode,
    pub rate: f32,
    pub frame: f32,
    pub playing: bool,
    /// The frame moved since the renderer last sampled it.
    pub moved: bool,
    backwards: bool,
}

impl ScriptTimeline {
    pub fn new(key: TimelineKey, name: String, fps: f32, frame_count: f32, mode: TimelineMode, start_paused: bool) -> Self {
        Self {
            key,
            name,
            fps,
            frame_count,
            mode,
            rate: 1.0,
            playing: !start_paused,
            moved: true,
            ..Default::default()
        }
    }

    pub fn advance(&mut self, dt: f32) {
        if !self.playing || self.frame_count <= 0.0 {
            return;
        }
        let direction = if self.backwards { -1.0 } else { 1.0 };
        let next = self.frame + dt * self.fps * self.rate * direction;
        if next == self.frame {
            return;
        }
        self.moved = true;
        self.frame = match self.mode {
            TimelineMode::Loop => next.rem_euclid(self.frame_count),
            TimelineMode::Mirror if next > self.frame_count => {
                self.backwards = !self.backwards;
                (2.0 * self.frame_count - next).max(0.0)
            }
            TimelineMode::Mirror if next < 0.0 => {
                self.backwards = !self.backwards;
                (-next).min(self.frame_count)
            }
            TimelineMode::Mirror => next,
            TimelineMode::Single => {
                if next >= self.frame_count || next <= 0.0 {
                    self.playing = false;
                }
                next.clamp(0.0, self.frame_count)
            }
        };
    }

    /// Resume, or start over when a single shot animation already ran to its end.
    pub fn play(&mut self) {
        if self.mode == TimelineMode::Single && !self.playing {
            if self.rate >= 0.0 && self.frame >= self.frame_count {
                self.set_frame(0.0);
            } else if self.rate < 0.0 && self.frame <= 0.0 {
                self.set_frame(self.frame_count);
            }
        }
        self.playing = true;
    }

    pub fn stop(&mut self) {
        self.playing = false;
        self.backwards = false;
        self.set_frame(0.0);
    }

    pub fn set_frame(&mut self, frame: f32) {
        self.frame = frame.clamp(0.0, self.frame_count.max(0.0));
        self.moved = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn timeline(mode: TimelineMode, paused: bool) -> ScriptTimeline {
        ScriptTimeline::new(TimelineKey::default(), String::new(), 10.0, 20.0, mode, paused)
    }

    #[test]
    fn single_stops_at_the_end_and_play_restarts_it() {
        let mut t = timeline(TimelineMode::Single, true);
        t.advance(1.0);
        assert_eq!(t.frame, 0.0);
        t.play();
        t.advance(1.0);
        assert_eq!((t.frame, t.playing), (10.0, true));
        t.advance(5.0);
        assert_eq!((t.frame, t.playing), (20.0, false));
        t.play();
        assert_eq!((t.frame, t.playing), (0.0, true));
    }

    #[test]
    fn mirror_turns_around_and_loop_wraps() {
        let mut m = timeline(TimelineMode::Mirror, false);
        m.advance(2.5);
        assert_eq!(m.frame, 15.0);
        m.advance(1.0);
        assert_eq!(m.frame, 5.0);
        let mut l = timeline(TimelineMode::Loop, false);
        l.advance(2.5);
        assert_eq!(l.frame, 5.0);
    }
}
