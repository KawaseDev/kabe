use glam::{Vec2, Vec3};

use super::SceneRenderer;

impl SceneRenderer {
    /// Scene point shown in the middle of the screen and the view zoom (2D scenes).
    pub(super) fn camera_view(&self) -> (Vec2, f32) {
        let canvas_center = Vec2::new(self.ortho_w, self.ortho_h) * 0.5;
        let camera = self.scene.objects.iter().enumerate().find_map(|(i, o)| {
            let zoom = o.camera_zoom.as_ref()?;
            self.layers[i].effective_visible.then_some((i, zoom))
        });
        let (center, zoom) = match camera {
            Some((i, zoom)) => {
                // a camera that was never moved is stored at 0 0
                let origin = self.layers[i].world_mat.w_axis.truncate().truncate();
                (if origin == Vec2::ZERO { canvas_center } else { origin }, zoom)
            }
            None => (canvas_center, &self.scene.general.zoom),
        };
        let zoom = zoom.resolve_at(&self.user_props, self.runtime_sec);
        (center, if zoom > 0.01 { zoom } else { 1.0 })
    }

    /// Camera parallax offset of a layer. The whole tree moves by the root's distance from the
    /// camera, so off center layers are shifted even while the pointer rests.
    pub(super) fn parallax_shift(&self, layer_idx: usize, camera_center: Vec2) -> Vec3 {
        if !self.parallax_enabled {
            return Vec3::ZERO;
        }
        let mut root = layer_idx;
        while let Some(p) = self.layers[root].parent_idx {
            root = p;
        }
        let depth = self.script_engine.state().layers[root].parallax_depth;
        let root_pos = self.layers[root].world_mat.w_axis.truncate().truncate();
        let pointer = self.parallax_pos - 0.5;
        let pointer = Vec2::new(-pointer.x * self.ortho_w, pointer.y * self.ortho_h);
        ((root_pos - camera_center + pointer) * depth * self.parallax_amount).extend(0.0)
    }
}
