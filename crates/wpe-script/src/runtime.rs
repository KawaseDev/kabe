//! Error-isolated Wallpaper Engine SceneScript runtime built on `rquickjs`.

use std::cell::{Ref, RefCell, RefMut};
use std::path::Path;
use std::rc::Rc;

use ahash::AHashSet;
use anyhow::Result;
use glam::Vec2;
use rquickjs::{Array, Context, Ctx, Function, Object, Runtime, Value as JsValue};
use serde_json::Value as JsonValue;

use crate::scene_bridge::{
    ScriptSceneState, ScriptTarget, ScriptValue, install_environment, js_to_script_value,
    script_value_to_js,
};
use crate::transform::transform_script;

/// Metadata for one registered SceneScript instance.
struct RegisteredScript {
    id: usize,
    target: ScriptTarget,
    initial_value: ScriptValue,
    has_init: bool,
    has_update: bool,
    has_apply_user_props: bool,
    initialized: bool,
    compile_failed: bool,
    init_error_logged: bool,
    update_error_logged: bool,
    apply_props_error_logged: bool,
}

/// Summary statistics from the script runtime (useful for diagnostics and tests).
#[derive(Debug, Clone, Default)]
pub struct ScriptRuntimeStats {
    pub total_registered: usize,
    pub compiled_ok: usize,
    pub compile_errors: usize,
    pub eval_errors: usize,
    pub init_errors: usize,
    pub update_errors: usize,
    pub apply_props_errors: usize,
    pub error_messages: Vec<String>,
}

/// Single-threaded QuickJS SceneScript engine for one Wallpaper Engine scene.
pub struct ScriptEngine {
    _runtime: Runtime,
    context: Context,
    state: Rc<RefCell<ScriptSceneState>>,
    scripts: Vec<RegisteredScript>,
    scripted_layers: AHashSet<usize>,
    stats: ScriptRuntimeStats,
    user_props_dirty: bool,
}

impl ScriptEngine {
    /// Create a new SceneScript engine, loading WE's `baseclasses.js` and `jsmodules/*`
    /// from `assets_dir` (with built-in fallbacks if not found on disk).
    pub fn new(assets_dir: &Path, state: ScriptSceneState) -> Result<Self> {
        let runtime = Runtime::new()?;
        runtime.set_memory_limit(128 * 1024 * 1024);
        runtime.set_max_stack_size(2 * 1024 * 1024);

        let context = Context::full(&runtime)?;
        let state_rc = Rc::new(RefCell::new(state));

        context.with(|ctx| -> Result<()> {
            install_environment(&ctx, assets_dir, state_rc.clone())?;
            ctx.eval::<(), _>("globalThis.__wpe_scripts = [];")
                .map_err(|e| anyhow::anyhow!("init __wpe_scripts failed: {}", format_js_error(&ctx, e)))?;
            sync_frame_to_js(&ctx, &state_rc.borrow())?;
            sync_user_props_to_js(&ctx, &state_rc.borrow())?;
            Ok(())
        })?;

        Ok(Self {
            _runtime: runtime,
            context,
            state: state_rc,
            scripts: Vec::new(),
            scripted_layers: AHashSet::new(),
            stats: ScriptRuntimeStats::default(),
            user_props_dirty: false,
        })
    }

    /// Borrow the live Rust scene state.
    pub fn state(&self) -> Ref<'_, ScriptSceneState> {
        self.state.borrow()
    }

    /// Mutably borrow the live Rust scene state (e.g. to update `bone_world_matrices` or `user_properties`).
    pub fn state_mut(&self) -> RefMut<'_, ScriptSceneState> {
        self.state.borrow_mut()
    }

    /// Mark user properties as changed so the next `apply_all_user_properties()` re-syncs them to JS.
    pub fn mark_user_properties_dirty(&mut self) {
        self.user_props_dirty = true;
    }

    /// Register and evaluate a SceneScript bound to `target`.
    ///
    /// Top-level statements (such as library exports on `shared.*` and `scriptProperties` builders)
    /// execute immediately, and `script_props` overrides are applied onto `scriptProperties`.
    /// `init(initial_value)` runs when [`Self::init_all`] (or the first [`Self::apply_all_user_properties`] /
    /// [`Self::update_frame`]) is called so cross-script `shared.*` definitions are always populated first.
    pub fn register_script(
        &mut self,
        target: ScriptTarget,
        source: &str,
        script_props: &serde_json::Map<String, JsonValue>,
        initial_value: ScriptValue,
    ) -> usize {
        let id = self.scripts.len();
        self.stats.total_registered += 1;
        if let Some(layer_idx) = target.layer_idx() {
            self.scripted_layers.insert(layer_idx);
        }

        let transformed = transform_script(source);
        let layer_idx_i32 = target.layer_idx().map(|i| i as i32).unwrap_or(-1);
        let anim_idx_i32 = target
            .anim_layer_target()
            .map(|(_, a)| a as i32)
            .unwrap_or(-1);

        let mut entry = RegisteredScript {
            id,
            target,
            initial_value,
            has_init: false,
            has_update: false,
            has_apply_user_props: false,
            initialized: false,
            compile_failed: false,
            init_error_logged: false,
            update_error_logged: false,
            apply_props_error_logged: false,
        };

        let state_ref = self.state.clone();
        self.context.with(|ctx| {
            // 1. Evaluate factory function expression.
            let factory: Function = match ctx.eval(transformed.factory_source.as_str()) {
                Ok(f) => f,
                Err(err) => {
                    let msg = format_js_error(&ctx, err);
                    tracing::warn!(
                        target: "wpe_script",
                        script_id = id,
                        target = ?entry.target,
                        "script compile error: {msg}"
                    );
                    entry.compile_failed = true;
                    entry.initialized = true;
                    self.stats.compile_errors += 1;
                    self.stats
                        .error_messages
                        .push(format!("[script {id} {:?}] compile: {msg}", entry.target));
                    return;
                }
            };

            // 2. Build (thisScene, thisLayer, thisObject, shared, engine, input, localStorage).
            let globals = ctx.globals();
            let this_scene: JsValue = match globals.get("thisScene") {
                Ok(v) => v,
                Err(_) => JsValue::new_null(ctx.clone()),
            };
            let this_layer: JsValue = if layer_idx_i32 >= 0 {
                globals
                    .get::<_, Function>("__wpe_getLayer")
                    .and_then(|f| f.call((layer_idx_i32,)))
                    .unwrap_or_else(|_| JsValue::new_null(ctx.clone()))
            } else {
                JsValue::new_null(ctx.clone())
            };
            let this_object: JsValue = globals
                .get::<_, Function>("__wpe_makePropObject")
                .and_then(|f| f.call((layer_idx_i32, anim_idx_i32)))
                .unwrap_or_else(|_| this_layer.clone());
            let shared: JsValue = globals
                .get("shared")
                .unwrap_or_else(|_| JsValue::new_null(ctx.clone()));
            let engine: JsValue = globals
                .get("engine")
                .unwrap_or_else(|_| JsValue::new_null(ctx.clone()));
            let input: JsValue = globals
                .get("input")
                .unwrap_or_else(|_| JsValue::new_null(ctx.clone()));
            let local_storage: JsValue = globals
                .get("localStorage")
                .unwrap_or_else(|_| JsValue::new_null(ctx.clone()));

            // 3. Execute top-level script body to obtain exports object.
            let exports: Object = match factory.call((
                this_scene,
                this_layer,
                this_object,
                shared,
                engine,
                input,
                local_storage,
            )) {
                Ok(obj) => obj,
                Err(err) => {
                    let msg = format_js_error(&ctx, err);
                    tracing::warn!(
                        target: "wpe_script",
                        script_id = id,
                        target = ?entry.target,
                        "script top-level eval error: {msg}"
                    );
                    entry.compile_failed = true;
                    entry.initialized = true;
                    self.stats.eval_errors += 1;
                    self.stats.error_messages.push(format!(
                        "[script {id} {:?}] top-level eval: {msg}",
                        entry.target
                    ));
                    return;
                }
            };

            // 4. Apply scriptProperties overrides (resolving {"user": k, "value": v} & Vec3 strings).
            if !script_props.is_empty() {
                if let Ok(Some(sp_obj)) = exports.get::<_, Option<Object>>("scriptProperties") {
                    let st = state_ref.borrow();
                    apply_script_properties(&ctx, &sp_obj, script_props, &st);
                }
            }

            // 5. Inspect exported hooks and store handle in `globalThis.__wpe_scripts[id]`.
            entry.has_init = matches!(exports.get::<_, JsValue>("init"), Ok(v) if v.is_function());
            entry.has_update =
                matches!(exports.get::<_, JsValue>("update"), Ok(v) if v.is_function());
            entry.has_apply_user_props = matches!(
                exports.get::<_, JsValue>("applyUserProperties"),
                Ok(v) if v.is_function()
            );

            if let Ok(arr) = globals.get::<_, Array>("__wpe_scripts") {
                let _ = arr.set(id, exports);
            }
            self.stats.compiled_ok += 1;
        });

        self.scripts.push(entry);
        id
    }

    /// Run `init(initial_value)` on all registered scripts that have not yet been initialized.
    pub fn init_all(&mut self) {
        for idx in 0..self.scripts.len() {
            if !self.scripts[idx].initialized {
                self.init_script(idx);
            }
        }
    }

    /// Run `init(initial_value)` on one registered script (no-op if already initialized or failed).
    pub fn init_script(&mut self, script_id: usize) {
        let Some(entry) = self.scripts.get_mut(script_id) else {
            return;
        };
        if entry.initialized || entry.compile_failed {
            return;
        }
        entry.initialized = true;
        if !entry.has_init {
            return;
        }

        let target = entry.target.clone();
        let initial = entry.initial_value.clone();
        let state_ref = self.state.clone();
        let mut init_err: Option<String> = None;

        self.context.with(|ctx| {
            let Some(exports) = get_script_exports(&ctx, script_id) else {
                return;
            };
            let Ok(init_fn) = exports.get::<_, Function>("init") else {
                return;
            };
            let js_arg = script_value_to_js(&ctx, &initial)
                .unwrap_or_else(|_| JsValue::new_undefined(ctx.clone()));

            match init_fn.call::<_, JsValue>((js_arg,)) {
                Ok(ret) => {
                    let sv = js_to_script_value(&ret);
                    if !matches!(sv, ScriptValue::Null) {
                        state_ref.borrow_mut().write_target(&target, sv);
                    }
                }
                Err(err) => {
                    init_err = Some(format_js_error(&ctx, err));
                }
            }
        });

        if let Some(msg) = init_err {
            if !entry.init_error_logged {
                entry.init_error_logged = true;
                self.stats.init_errors += 1;
                self.stats.error_messages.push(format!(
                    "[script {script_id} {:?}] init: {msg}",
                    entry.target
                ));
                tracing::warn!(
                    target: "wpe_script",
                    script_id,
                    target = ?entry.target,
                    "script init() error: {msg}"
                );
            }
        }
    }

    /// Synchronize `state.user_properties` to `engine.userProperties` and invoke
    /// `applyUserProperties(engine.userProperties)` on every script that exports it.
    pub fn apply_all_user_properties(&mut self) {
        self.init_all();

        let state_ref = self.state.clone();
        self.context.with(|ctx| {
            let _ = sync_user_props_to_js(&ctx, &state_ref.borrow());
            let Ok(engine_obj) = ctx.globals().get::<_, Object>("engine") else {
                return;
            };
            let Ok(user_props_js) = engine_obj.get::<_, JsValue>("userProperties") else {
                return;
            };

            for entry in &mut self.scripts {
                if entry.compile_failed || !entry.has_apply_user_props {
                    continue;
                }
                let Some(exports) = get_script_exports(&ctx, entry.id) else {
                    continue;
                };
                let Ok(func) = exports.get::<_, Function>("applyUserProperties") else {
                    continue;
                };
                if let Err(err) = func.call::<_, JsValue>((user_props_js.clone(),)) {
                    let msg = format_js_error(&ctx, err);
                    if !entry.apply_props_error_logged {
                        entry.apply_props_error_logged = true;
                        self.stats.apply_props_errors += 1;
                        self.stats.error_messages.push(format!(
                            "[script {} {:?}] applyUserProperties: {msg}",
                            entry.id, entry.target
                        ));
                        tracing::warn!(
                            target: "wpe_script",
                            script_id = entry.id,
                            target = ?entry.target,
                            "script applyUserProperties() error: {msg}"
                        );
                    }
                }
            }
        });
        self.user_props_dirty = false;
    }

    /// Advance one frame: update engine timing & audio buffers, advance animation layers,
    /// fire ended callbacks & timers, and run every active script's `update(current_value)`.
    pub fn update_frame(
        &mut self,
        dt: f32,
        runtime: f32,
        cursor_world: Vec2,
        audio_left: &[f32; 16],
        audio_right: &[f32; 16],
    ) {
        self.init_all();
        if self.user_props_dirty {
            self.apply_all_user_properties();
        }

        // Compute average 16-band audio and advance animation layers in Rust state.
        let mut avg = [0.0f32; 16];
        for i in 0..16 {
            avg[i] = 0.5 * (audio_left[i] + audio_right[i]);
        }

        let ended_anims = {
            let mut st = self.state.borrow_mut();
            st.frametime = dt;
            st.runtime = runtime;
            st.time_of_day = current_time_of_day();
            st.cursor_world = cursor_world;
            st.audio_16 = (*audio_left, *audio_right, avg);
            st.advance_animations(dt)
        };

        let state_ref = self.state.clone();
        self.context.with(|ctx| {
            // 1. Push frame timing & audio buffers into JS once per frame.
            {
                let st = state_ref.borrow();
                let _ = sync_frame_to_js(&ctx, &st);
                let _ = sync_audio_to_js(&ctx, &st.audio_16);
            }

            // 2. Fire animation ended callbacks for any animation layers that hit their end.
            if !ended_anims.is_empty() {
                if let Ok(fire_fn) = ctx.globals().get::<_, Function>("__wpe_fireAnimEnded") {
                    for (layer_idx, anim_idx) in ended_anims {
                        if let Err(err) =
                            fire_fn.call::<_, ()>((layer_idx as i32, anim_idx as i32))
                        {
                            let _ = format_js_error(&ctx, err);
                        }
                    }
                }
            }

            // 3. Tick `engine.setTimeout` / `setTimeout` timers.
            if let Ok(tick_fn) = ctx.globals().get::<_, Function>("__wpe_tickTimers") {
                if let Err(err) = tick_fn.call::<_, ()>(((dt * 1000.0) as f64,)) {
                    let _ = format_js_error(&ctx, err);
                }
            }

            // 4. Invoke each active script's `update(current_value)` and write back return value.
            for entry in &mut self.scripts {
                if entry.compile_failed || !entry.has_update {
                    continue;
                }
                let Some(exports) = get_script_exports(&ctx, entry.id) else {
                    continue;
                };
                let Ok(update_fn) = exports.get::<_, Function>("update") else {
                    continue;
                };

                let current_val = state_ref.borrow().read_target(&entry.target);
                let js_arg = script_value_to_js(&ctx, &current_val)
                    .unwrap_or_else(|_| JsValue::new_undefined(ctx.clone()));

                match update_fn.call::<_, JsValue>((js_arg,)) {
                    Ok(ret) => {
                        let sv = js_to_script_value(&ret);
                        if !matches!(sv, ScriptValue::Null) {
                            state_ref.borrow_mut().write_target(&entry.target, sv);
                        }
                    }
                    Err(err) => {
                        let msg = format_js_error(&ctx, err);
                        if !entry.update_error_logged {
                            entry.update_error_logged = true;
                            self.stats.update_errors += 1;
                            self.stats.error_messages.push(format!(
                                "[script {} {:?}] update: {msg}",
                                entry.id, entry.target
                            ));
                            tracing::warn!(
                                target: "wpe_script",
                                script_id = entry.id,
                                target = ?entry.target,
                                "script update() error (suppressing further repeats): {msg}"
                            );
                        }
                    }
                }
            }
        });
    }

    /// Dispatch a cursor event (`cursorDown`, `cursorUp`, `cursorMove`, `cursorEnter`, `cursorLeave`, `cursorClick`).
    pub fn dispatch_cursor_event(
        &mut self,
        hook_name: &str,
        layer_idx: Option<usize>,
        world_pos: Vec2,
    ) {
        self.init_all();
        self.context.with(|ctx| {
            let Ok(event) = Object::new(ctx.clone()) else {
                return;
            };
            if let Ok(v) = script_value_to_js(&ctx, &ScriptValue::Vec2(world_pos)) {
                let _ = event.set("worldPosition", v);
            }
            if let Ok(v) = script_value_to_js(&ctx, &ScriptValue::Vec2(world_pos)) {
                let _ = event.set("rawPosition", v);
            }

            for entry in &self.scripts {
                if entry.compile_failed {
                    continue;
                }
                if let Some(filter_layer) = layer_idx {
                    if entry.target.layer_idx() != Some(filter_layer) {
                        continue;
                    }
                }
                let Some(exports) = get_script_exports(&ctx, entry.id) else {
                    continue;
                };
                if let Ok(func) = exports.get::<_, Function>(hook_name) {
                    if let Err(err) = func.call::<_, JsValue>((event.clone(),)) {
                        let msg = format_js_error(&ctx, err);
                        tracing::debug!(
                            target: "wpe_script",
                            script_id = entry.id,
                            hook = hook_name,
                            "cursor event error: {msg}"
                        );
                    }
                }
            }
        });
    }

    /// Dispatch a `mediaPlaybackChanged` event (`0 = STOPPED`, `1 = PLAYING`, `2 = PAUSED`).
    pub fn dispatch_media_playback_changed(&mut self, playback_state: i32) {
        self.init_all();
        self.context.with(|ctx| {
            let Ok(event) = Object::new(ctx.clone()) else {
                return;
            };
            let _ = event.set("state", playback_state);
            for entry in &self.scripts {
                if entry.compile_failed {
                    continue;
                }
                let Some(exports) = get_script_exports(&ctx, entry.id) else {
                    continue;
                };
                if let Ok(func) = exports.get::<_, Function>("mediaPlaybackChanged") {
                    if let Err(err) = func.call::<_, JsValue>((event.clone(),)) {
                        let _ = format_js_error(&ctx, err);
                    }
                }
            }
        });
    }

    /// Returns `true` if any registered script exports an `update()` hook.
    pub fn has_dynamic_scripts(&self) -> bool {
        self.scripts.iter().any(|s| !s.compile_failed && s.has_update)
    }

    /// Returns `true` if `layer_idx` has any script attached to it or its effects/animations.
    pub fn is_layer_scripted(&self, layer_idx: usize) -> bool {
        self.scripted_layers.contains(&layer_idx)
    }

    /// Total number of registered scripts.
    pub fn script_count(&self) -> usize {
        self.scripts.len()
    }

    /// Runtime statistics (compile/init/update/applyUserProperties counts and error totals).
    pub fn stats(&self) -> &ScriptRuntimeStats {
        &self.stats
    }

    /// Evaluate an arbitrary JS expression and return its stringified result (useful for debugging/tests).
    pub fn eval_to_string(&self, expr: &str) -> Result<String> {
        self.context.with(|ctx| {
            let val: JsValue = ctx
                .eval(expr)
                .map_err(|e| anyhow::anyhow!("{}", format_js_error(&ctx, e)))?;
            if val.is_undefined() {
                return Ok("undefined".to_string());
            }
            if val.is_null() {
                return Ok("null".to_string());
            }
            if let Some(s) = val.as_string() {
                return Ok(s.to_string()?);
            }
            if let Some(b) = val.as_bool() {
                return Ok(b.to_string());
            }
            if let Some(i) = val.as_int() {
                return Ok(i.to_string());
            }
            if let Some(f) = val.as_float() {
                return Ok(f.to_string());
            }
            Ok(format!("{val:?}"))
        })
    }
}

fn get_script_exports<'js>(ctx: &Ctx<'js>, script_id: usize) -> Option<Object<'js>> {
    let arr: Array = ctx.globals().get("__wpe_scripts").ok()?;
    arr.get::<Option<Object>>(script_id).ok().flatten()
}

fn sync_frame_to_js<'js>(ctx: &Ctx<'js>, state: &ScriptSceneState) -> rquickjs::Result<()> {
    let frame: Object = ctx.globals().get("__wpe_frame")?;
    frame.set("frametime", state.frametime as f64)?;
    frame.set("runtime", state.runtime as f64)?;
    frame.set("timeOfDay", state.time_of_day as f64)?;
    frame.set("canvasW", state.canvas_size.x as f64)?;
    frame.set("canvasH", state.canvas_size.y as f64)?;
    frame.set("cursorX", state.cursor_world.x as f64)?;
    frame.set("cursorY", state.cursor_world.y as f64)?;
    frame.set("cursorDown", state.cursor_left_down)?;
    Ok(())
}

fn sync_audio_to_js<'js>(
    ctx: &Ctx<'js>,
    audio: &([f32; 16], [f32; 16], [f32; 16]),
) -> rquickjs::Result<()> {
    let update_fn: Function = ctx.globals().get("__wpe_updateAudio")?;
    let left = Array::new(ctx.clone())?;
    let right = Array::new(ctx.clone())?;
    let avg = Array::new(ctx.clone())?;
    for i in 0..16 {
        left.set(i, audio.0[i] as f64)?;
        right.set(i, audio.1[i] as f64)?;
        avg.set(i, audio.2[i] as f64)?;
    }
    update_fn.call::<_, ()>((left, right, avg))
}

fn sync_user_props_to_js<'js>(ctx: &Ctx<'js>, state: &ScriptSceneState) -> rquickjs::Result<()> {
    let engine_obj: Object = ctx.globals().get("engine")?;
    let props_obj = Object::new(ctx.clone())?;
    for (k, v) in &state.user_properties {
        if let Ok(js_val) = script_value_to_js(ctx, v) {
            let _ = props_obj.set(k.as_str(), js_val);
        }
    }
    engine_obj.set("userProperties", props_obj)?;
    Ok(())
}

/// Apply `scriptproperties` JSON overrides from `scene.json` onto a script's `scriptProperties` object.
///
/// Resolves user-bound overrides (`{"user": key, "value": fallback}`) against `state.user_properties`
/// and wraps space-separated vector/color strings into `Vec2`/`Vec3`/`Vec4` when the default property
/// is a vector instance.
fn apply_script_properties<'js>(
    ctx: &Ctx<'js>,
    sp_obj: &Object<'js>,
    overrides: &serde_json::Map<String, JsonValue>,
    state: &ScriptSceneState,
) {
    let vec3_ctor: Option<Function> = ctx.globals().get("Vec3").ok();
    let vec2_ctor: Option<Function> = ctx.globals().get("Vec2").ok();
    let vec4_ctor: Option<Function> = ctx.globals().get("Vec4").ok();
    let is_vec_fn: Option<Function> = ctx
        .eval("(function(v){ if (v instanceof Vec4) return 4; if (v instanceof Vec3) return 3; if (v instanceof Vec2) return 2; return 0; })")
        .ok();

    for (key, raw_val) in overrides {
        // Determine target default type on scriptProperties.
        let existing: Option<JsValue> = sp_obj.get(key.as_str()).ok();
        let existing_vec_dim: i32 = match (&is_vec_fn, &existing) {
            (Some(f), Some(v)) if !v.is_undefined() && !v.is_null() => {
                f.call((v.clone(),)).unwrap_or(0)
            }
            _ => 0,
        };

        // Resolve `{"user": "prop_key", "value": default_val}` bindings.
        let resolved: ScriptValue = if let Some(obj) = raw_val.as_object() {
            if let Some(user_key) = obj.get("user").and_then(|u| u.as_str()) {
                if let Some(user_val) = state.user_properties.get(user_key) {
                    user_val.clone()
                } else if let Some(fallback) = obj.get("value") {
                    ScriptValue::from_json(fallback)
                } else {
                    continue;
                }
            } else if let Some(val) = obj.get("value") {
                ScriptValue::from_json(val)
            } else {
                ScriptValue::from_json(raw_val)
            }
        } else {
            ScriptValue::from_json(raw_val)
        };

        let js_val = match (&resolved, existing_vec_dim) {
            (ScriptValue::String(s), 3) => {
                let v = wpe_core::parse_vec3(s, glam::Vec3::ZERO);
                script_value_to_js(ctx, &ScriptValue::Vec3(v)).ok()
            }
            (ScriptValue::String(s), 2) => {
                let v = wpe_core::parse_vec2(s, glam::Vec2::ZERO);
                script_value_to_js(ctx, &ScriptValue::Vec2(v)).ok()
            }
            (ScriptValue::String(s), 4) => {
                let v = wpe_core::parse_vec4(s, glam::Vec4::ZERO);
                script_value_to_js(ctx, &ScriptValue::Vec4(v)).ok()
            }
            _ => script_value_to_js(ctx, &resolved).ok(),
        };

        let _ = (&vec2_ctor, &vec3_ctor, &vec4_ctor);
        if let Some(v) = js_val {
            let _ = sp_obj.set(key.as_str(), v);
        }
    }
}

/// Extract a readable message from a QuickJS error and clear any pending JS exception on `ctx`.
fn format_js_error(ctx: &Ctx<'_>, err: rquickjs::Error) -> String {
    if matches!(err, rquickjs::Error::Exception) {
        let exc = ctx.catch();
        if let Some(obj) = exc.as_object() {
            let name: String = obj.get("name").unwrap_or_else(|_| "Error".to_string());
            let message: String = obj.get("message").unwrap_or_default();
            let stack: String = obj.get("stack").unwrap_or_default();
            let first_frame = stack
                .lines()
                .next()
                .map(|l| format!(" ({})", l.trim()))
                .unwrap_or_default();
            if !message.is_empty() {
                return format!("{name}: {message}{first_frame}");
            }
        }
        if let Some(s) = exc.as_string() {
            if let Ok(rs) = s.to_string() {
                return rs;
            }
        }
        return format!("{exc:?}");
    }
    err.to_string()
}

/// Current local time-of-day as a normalized float in `[0.0, 1.0)`.
fn current_time_of_day() -> f32 {
    use std::time::{SystemTime, UNIX_EPOCH};
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() % 86_400)
        .unwrap_or(43_200);
    (secs as f32) / 86_400.0
}
