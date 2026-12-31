use glam::Vec3;

use crate::system::Particle;

/// Position history of every particle of a `ropetrail` system, sampled on one shared clock.
#[derive(Debug)]
pub(crate) struct Trails {
    segments: usize,
    interval: f32,
    /// Seconds since the last sample.
    clock: f32,
    points: Vec<Vec3>,
    /// Newest sample and number of samples per trail.
    state: Vec<(u16, u16)>,
    free: Vec<u32>,
}

impl Trails {
    pub fn new(length: f32, segments: usize) -> Self {
        let segments = segments.clamp(2, 64);
        Self {
            segments,
            interval: (length / segments as f32).max(1.0 / 240.0),
            clock: 0.0,
            points: Vec::new(),
            state: Vec::new(),
            free: Vec::new(),
        }
    }

    pub fn clear(&mut self) {
        self.points.clear();
        self.state.clear();
        self.free.clear();
    }

    pub fn alloc(&mut self, pos: Vec3) -> u32 {
        let slot = self.free.pop().unwrap_or_else(|| {
            self.points.resize(self.points.len() + self.segments, Vec3::ZERO);
            self.state.push((0, 0));
            self.state.len() as u32 - 1
        });
        self.points[slot as usize * self.segments] = pos;
        self.state[slot as usize] = (0, 1);
        slot
    }

    pub fn release(&mut self, slot: u32) {
        self.free.push(slot);
    }

    pub fn update(&mut self, particles: &[Particle], dt: f32) {
        self.clock += dt;
        if self.clock < self.interval {
            return;
        }
        self.clock %= self.interval;
        for p in particles {
            let (head, len) = &mut self.state[p.trail as usize];
            *head = (*head + 1) % self.segments as u16;
            *len = (*len + 1).min(self.segments as u16);
            self.points[p.trail as usize * self.segments + *head as usize] = p.pos;
        }
    }

    /// Writes the trail from the particle to the oldest point. The tail slides between samples so
    /// it does not jump.
    pub fn collect(&self, p: &Particle, out: &mut Vec<Vec3>) {
        out.clear();
        out.push(p.pos);
        let (head, len) = self.state[p.trail as usize];
        let base = p.trail as usize * self.segments;
        let at = |k: usize| {
            self.points[base + (head as usize + self.segments - k) % self.segments]
        };
        let len = len as usize;
        out.extend((0..len).map(at));
        if len == self.segments {
            let t = self.clock / self.interval;
            out[len] = at(len - 1).lerp(at(len - 2), t);
        }
    }
}
