//! Playback of video textures that scripts control through `getVideoTexture()`.

use wpe_script::{LayerDirtyFlags, ScriptVideoState};

use super::*;
use crate::gpu_tex::AnimatedTexSource;

#[derive(Default)]
pub(super) struct VideoControl {
    layer: usize,
    playing: bool,
    rate: f32,
    looped: bool,
    /// Position in the video, in seconds.
    time: f32,
    duration: f32,
    seek: Option<f32>,
    ended: bool,
}

impl VideoControl {
    /// Update the texture by `dt` of scene time, returns whether it shows a new frame.
    pub fn update(&mut self, tex: &mut GpuTexture, gl: &glow::Context, dt: f32) -> bool {
        // a decoder that was released while the layer was hidden opens at the start again
        if self.time > 0.0 && matches!(tex.animated, AnimatedTexSource::LazyVideo { .. }) {
            self.seek.get_or_insert(self.time);
        }
        let mut step = 0.0;
        if self.playing {
            step = dt * self.rate;
            self.time += step;
            if self.duration > 0.0 && self.time >= self.duration {
                self.ended = true;
                self.time = if self.looped { self.time % self.duration } else { self.duration };
                self.playing = self.looped;
            }
        }
        // opens a hidden decoder and shows its first frame even while paused
        let shown = tex.update(gl, step);
        match self.seek.take() {
            Some(t) => tex.seek_video(gl, t) || shown,
            None => shown,
        }
    }
}

impl SceneRenderer {
    /// Give the layers whose texture is a video their `IVideoTexture`. Opens every video once for its length, so
    /// this only runs for scenes with scripts that ask for it.
    pub(super) fn init_video_states(
        layers: &[RuntimeLayer],
        script_layers: &mut [ScriptLayerState],
        tex_store: &mut TexStore,
    ) {
        for (idx, (layer, sl)) in layers.iter().zip(script_layers).enumerate() {
            let LayerPayload::Image(img) = &layer.payload else {
                continue;
            };
            let TexBinding::Asset(tex) = img.textures[0] else {
                continue;
            };
            let AnimatedTexSource::LazyVideo { source, .. } = &tex_store.get(tex).animated else {
                continue;
            };
            let duration = source.duration_sec().unwrap_or(0.0) as f32;
            sl.video = Some(ScriptVideoState { duration, ..Default::default() });
            let control = VideoControl { layer: idx, playing: true, rate: 1.0, looped: true, duration, ..Default::default() };
            tex_store.video_controls.insert(tex, control);
        }
    }

    /// Exchange playback state between scripts and video textures.
    pub(super) fn sync_video_controls(&mut self) {
        if self.tex_store.video_controls.is_empty() {
            return;
        }
        let mut st = self.script_engine.state_mut();
        let mut ended = Vec::new();
        for c in self.tex_store.video_controls.values_mut() {
            let sl = &mut st.layers[c.layer];
            let Some(v) = &mut sl.video else {
                continue;
            };
            if sl.dirty.contains(LayerDirtyFlags::VIDEO) {
                c.playing = v.playing;
                c.rate = v.rate.max(0.0);
                c.looped = v.loop_video;
                // jumping back to the start right where the loop does it anyway needs no seek
                let at_end = v.current_time <= 0.0 && c.playing && c.looped && c.duration - c.time < 0.1;
                if std::mem::take(&mut v.seek) && !at_end {
                    c.time = v.current_time.clamp(0.0, c.duration.max(0.0));
                    c.seek = Some(c.time);
                }
            }
            v.playing = c.playing;
            v.current_time = c.time;
            if std::mem::take(&mut c.ended) {
                ended.push(c.layer);
            }
        }
        drop(st);
        for layer in ended {
            self.script_engine.fire_video_ended(layer);
        }
    }
}
