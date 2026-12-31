use glam::Vec2;
use glow::HasContext;

use super::{AudioSpectrum, LayerPayload, Mat4, RuntimeLayer, SceneRenderer};

/// Nearest composition layer above each layer. Those children are drawn into the composition
/// layer's own texture, so its size clips them and its effects apply to them only.
pub(super) fn compose_groups(layers: &[RuntimeLayer], groups: &mut Vec<Option<usize>>) {
    let is_group = |i: usize| {
        matches!(&layers[i].payload, LayerPayload::Image(img) if img.passthrough && !img.fullscreen)
    };
    groups.clear();
    groups.extend(layers.iter().enumerate().map(|(i, layer)| {
        let parents = std::iter::successors(layer.parent_idx, |&p| layers[p].parent_idx);
        parents.take(layers.len()).find(|&p| p != i && is_group(p))
    }));
}

impl SceneRenderer {
    /// Draws a layer, and for a composition layer first everything attached to it.
    pub(super) fn draw_layer_tree(
        &mut self,
        layer_idx: usize,
        base_vp: Mat4,
        camera_center: Vec2,
        audio: &AudioSpectrum,
    ) {
        // other layers can read the output of a hidden one
        let visible = self.layers[layer_idx].effective_visible;
        if !visible && !self.composite_capture_targets.contains_key(&layer_idx) {
            return;
        }
        self.stats.visible_layers += visible as usize;

        let fullscreen = matches!(
            &self.layers[layer_idx].payload,
            LayerPayload::Image(i) if i.fullscreen
        );
        let layer_vp = if fullscreen {
            Mat4::orthographic_rh_gl(0.0, self.ortho_w, 0.0, self.ortho_h, -1.0, 1.0)
        } else {
            base_vp * Mat4::from_translation(self.parallax_shift(layer_idx, camera_center))
        };

        let is_group = visible && self.compose_group.contains(&Some(layer_idx));
        let outer_source = self.compose_source.take();
        if is_group {
            self.draw_compose_children(layer_idx, base_vp, camera_center, audio);
        }
        self.render_single_layer(layer_idx, layer_vp, audio, !visible);
        if let Some(group) = std::mem::replace(&mut self.compose_source, outer_source) {
            self.fbo_pool.release(group);
        }
    }

    /// Leaves the children of a composition layer in `compose_source`, in screen space.
    fn draw_compose_children(
        &mut self,
        group_idx: usize,
        base_vp: Mat4,
        camera_center: Vec2,
        audio: &AudioSpectrum,
    ) {
        let (w, h) = (self.render_w, self.render_h);
        let Ok(target) = self.fbo_pool.acquire(&self.gl, w, h, self.master_fbo.is_float) else {
            return;
        };
        let copy_background = matches!(
            &self.layers[group_idx].payload,
            LayerPayload::Image(i) if i.copy_background
        );
        unsafe {
            self.gl.bind_framebuffer(glow::FRAMEBUFFER, Some(target.fbo));
            self.gl.clear_color(0.0, 0.0, 0.0, 0.0);
            self.gl.clear(glow::COLOR_BUFFER_BIT);
            if copy_background {
                let (w, h) = (w as i32, h as i32);
                self.gl.bind_framebuffer(glow::READ_FRAMEBUFFER, Some(self.master_fbo.fbo));
                self.gl.blit_framebuffer(0, 0, w, h, 0, 0, w, h, glow::COLOR_BUFFER_BIT, glow::NEAREST);
                self.gl.bind_framebuffer(glow::FRAMEBUFFER, Some(target.fbo));
            }
            self.gl.viewport(0, 0, w as i32, h as i32);
        }

        // every draw path ends on the master fbo, so the children only need another one
        let master = std::mem::replace(&mut self.master_fbo, target);
        for di in 0..self.draw_order_scratch.len() {
            let child = self.draw_order_scratch[di];
            if self.compose_group[child] == Some(group_idx) {
                self.draw_layer_tree(child, base_vp, camera_center, audio);
            }
        }
        self.compose_source = Some(std::mem::replace(&mut self.master_fbo, master));

        unsafe {
            self.gl.bind_framebuffer(glow::FRAMEBUFFER, Some(self.master_fbo.fbo));
            self.gl.viewport(0, 0, w as i32, h as i32);
        }
    }
}
