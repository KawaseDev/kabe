//! Lowers the resolution of the effect buffers only while the GPU really cannot keep up.

const LEVELS: [f32; 4] = [1.0, 0.85, 0.7, 0.5];
const DROP_AFTER_SEC: f32 = 2.0;
const RAISE_AFTER_SEC: f32 = 5.0;
const MAX_RAISE_AFTER_SEC: f32 = 1800.0;

pub(super) struct EffectBudget {
    limit_ms: f32,
    fps: f32,
    level: usize,
    avg_ms: f32,
    over: f32,
    under: f32,
    since_raise: f32,
    raise_after: f32,
}

impl EffectBudget {
    pub(super) fn new(budget_ms: f32, fps: u32) -> Self {
        let fps = fps.max(1) as f32;
        Self {
            // a mostly idle GPU sits at low clocks where cheap frames measure slow, it only
            // clocks up once a frame fills most of its interval. Below that nothing is wrong
            limit_ms: budget_ms.max(700.0 / fps),
            fps,
            level: 0,
            avg_ms: 0.0,
            over: 0.0,
            under: 0.0,
            since_raise: f32::INFINITY,
            raise_after: RAISE_AFTER_SEC,
        }
    }

    /// Feed the GPU time of one drawn frame, returns the effect scale to use from now on.
    pub(super) fn sample(&mut self, gpu_ms: f32) -> f32 {
        let step = 1.0 / self.fps;
        self.avg_ms = if self.avg_ms <= 0.0 { gpu_ms } else { self.avg_ms * 0.9 + gpu_ms * 0.1 };
        self.since_raise += step;

        self.over = if self.avg_ms > self.limit_ms { self.over + step } else { 0.0 };
        let after_raise = match self.level {
            0 => f32::INFINITY,
            l => self.avg_ms * (LEVELS[l - 1] / LEVELS[l]).powi(2),
        };
        self.under = if after_raise < self.limit_ms * 0.6 { self.under + step } else { 0.0 };

        if self.over >= DROP_AFTER_SEC && self.level + 1 < LEVELS.len() {
            if self.since_raise < 4.0 * RAISE_AFTER_SEC {
                self.raise_after = (self.raise_after * 2.0).min(MAX_RAISE_AFTER_SEC);
            }
            self.switch_to(self.level + 1);
        } else if self.under >= self.raise_after {
            self.since_raise = 0.0;
            self.switch_to(self.level - 1);
        }
        LEVELS[self.level]
    }

    fn switch_to(&mut self, level: usize) {
        self.level = level;
        self.avg_ms = 0.0;
        self.over = 0.0;
        self.under = 0.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(budget: &mut EffectBudget, seconds: f32, cost: impl Fn(f32) -> f32) -> (f32, u32) {
        let (mut scale, mut switches) = (LEVELS[budget.level], 0);
        for _ in 0..(seconds * 60.0) as u32 {
            let next = budget.sample(cost(scale));
            switches += u32::from(next != scale);
            scale = next;
        }
        (scale, switches)
    }

    #[test]
    fn idle_clocks_and_short_spikes_keep_full_quality() {
        let mut b = EffectBudget::new(6.0, 60);
        assert_eq!(run(&mut b, 60.0, |_| 9.0), (1.0, 0));
        assert_eq!(run(&mut b, 1.0, |_| 40.0), (1.0, 0));
        assert_eq!(run(&mut b, 60.0, |_| 9.0), (1.0, 0));
    }

    #[test]
    fn overload_settles_without_oscillating_and_recovers() {
        let mut b = EffectBudget::new(6.0, 60);
        let (scale, switches) = run(&mut b, 600.0, |s| 20.0 * s * s);
        assert!(scale < 1.0 && switches <= 3, "scale {scale} switches {switches}");
        assert_eq!(run(&mut b, 600.0, |s| 20.0 * s * s).1, 0);
        assert_eq!(run(&mut b, 60.0, |s| 3.0 * s * s).0, 1.0);
    }

    #[test]
    fn cost_that_ignores_the_scale_backs_off() {
        // a load that only appears at full scale would flip forever without the growing wait
        let mut b = EffectBudget::new(6.0, 60);
        let (_, switches) = run(&mut b, 3600.0, |s| if s > 0.9 { 14.0 } else { 2.0 });
        assert!(switches < 30, "switches {switches}");
    }
}
