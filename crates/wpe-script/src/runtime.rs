//! Error-isolated Wallpaper Engine SceneScript runtime built on `rquickjs`.

use std::cell::{Ref, RefCell, RefMut};
use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use ahash::AHashSet;
use anyhow::Result;
use glam::{Vec2, Vec3};
use rquickjs::{Array, Context, Ctx, Function, Object, Persistent, Runtime, TypedArray, Value as JsValue};
use serde_json::Value as JsonValue;

use crate::scene_bridge::{
    ScriptSceneState, ScriptTarget, ScriptValue, install_environment, js_to_script_value, js_to_text,
    script_value_to_js,
};
use crate::transform::transform_script;

const CURSOR_HOOKS: [&str; 6] =
    ["cursorDown", "cursorUp", "cursorMove", "cursorEnter", "cursorLeave", "cursorClick"];

/// Maximum wall-clock execution time for any single script call (`init`/`update`/event).
const SCRIPT_CALL_TIMEOUT_MS: u64 = 50;

/// Metadata dispatched to SceneScript `mediaPropertiesChanged` listeners.
#[derive(Debug, Clone, Default)]
pub struct MediaInfo {
    pub title: String,
    pub artist: String,
    pub album_title: String,
    pub album_artist: String,
    pub genres: String,
}

/// Cover state dispatched to `mediaThumbnailChanged`, all colours black without a cover.
#[derive(Debug, Clone, Copy, Default)]
pub struct MediaThumbnail {
    pub has_thumbnail: bool,
    pub primary: [f32; 3],
    pub secondary: [f32; 3],
    pub tertiary: [f32; 3],
    pub text: [f32; 3],
    pub high_contrast: [f32; 3],
}

/// RAII guard ensuring the per-call QuickJS interrupt deadline is always cleared on exit.
struct DeadlineGuard<'a>(&'a AtomicU64);

impl Drop for DeadlineGuard<'_> {
    fn drop(&mut self) {
        self.0.store(0, Ordering::Relaxed);
    }
}

/// Audio spectrum for one resolution, both slices have 16, 32 or 64 bands.
pub type AudioBands<'a> = (&'a [f32], &'a [f32]);

/// Metadata for one registered SceneScript instance.
struct RegisteredScript {
    id: usize,
    target: ScriptTarget,
    /// Kept here because it is called every frame.
    update: Option<Persistent<Function<'static>>>,
    initial_value: ScriptValue,
    has_init: bool,
    has_update: bool,
    has_apply_user_props: bool,
    initialized: bool,
    compile_failed: bool,
    faulted: bool,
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
    pub faulted_scripts: usize,
    pub error_messages: Vec<String>,
}

/// Single-threaded QuickJS SceneScript engine for one Wallpaper Engine scene.
pub struct ScriptEngine {
    // dropped first, it holds JS functions of the runtime below
    scripts: Vec<RegisteredScript>,
    _runtime: Runtime,
    context: Context,
    epoch: Instant,
    deadline_ns: Arc<AtomicU64>,
    state: Rc<RefCell<ScriptSceneState>>,
    scripted_layers: AHashSet<usize>,
    stats: ScriptRuntimeStats,
    user_props_dirty: bool,
    ended_anims: Vec<(usize, usize)>,
    /// Layers with a script that listens to the cursor.
    cursor_layers: Vec<usize>,
}

impl ScriptEngine {
    /// Create a new SceneScript engine, loading WE's `baseclasses.js` and `jsmodules/*`
    /// from `assets_dir` (with built-in fallbacks if not found on disk).
    pub fn new(assets_dir: &Path, state: ScriptSceneState) -> Result<Self> {
        let runtime = Runtime::new()?;
        runtime.set_memory_limit(128 * 1024 * 1024);
        runtime.set_max_stack_size(2 * 1024 * 1024);

        let epoch = Instant::now();
        let deadline_ns = Arc::new(AtomicU64::new(0));
        let deadline_cb = Arc::clone(&deadline_ns);
        runtime.set_interrupt_handler(Some(Box::new(move || {
            let limit = deadline_cb.load(Ordering::Relaxed);
            if limit == 0 {
                return false;
            }
            (epoch.elapsed().as_nanos() as u64) >= limit
        })));

        let context = Context::full(&runtime)?;
        let state_rc = Rc::new(RefCell::new(state));

        // Static preamble and WE modules run with deadline_ns == 0 (never interrupted).
        context.with(|ctx| -> Result<()> {
            install_environment(&ctx, assets_dir, state_rc.clone())?;
            ctx.eval::<(), _>("globalThis.__wpe_scripts = [];")
                .map_err(|e| anyhow::anyhow!("init __wpe_scripts failed: {}", format_js_error(&ctx, e)))?;
            state_rc.borrow_mut().time_of_day = current_time_of_day();
            sync_frame_to_js(&ctx, &state_rc.borrow())?;
            sync_user_props_to_js(&ctx, &state_rc.borrow())?;
            if std::env::var_os("WPE_FAKE_CLOCK").is_some() {
                ctx.eval::<(), _>(TEST_CLOCK_JS)?;
            }
            Ok(())
        })?;

        Ok(Self {
            _runtime: runtime,
            context,
            epoch,
            deadline_ns,
            state: state_rc,
            scripts: Vec::new(),
            scripted_layers: AHashSet::new(),
            stats: ScriptRuntimeStats::default(),
            user_props_dirty: false,
            ended_anims: Vec::new(),
            cursor_layers: Vec::new(),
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
        // `update` reads the value from the scene state, which does not know about scripted constants yet
        {
            let mut st = self.state.borrow_mut();
            match &target {
                ScriptTarget::ShaderUniform { layer_idx, effect_idx, uniform, .. } => {
                    if let Some(e) = st.layers.get_mut(*layer_idx).and_then(|l| l.effects.get_mut(*effect_idx)) {
                        e.uniforms.entry(uniform.clone()).or_insert_with(|| initial_value.clone());
                    }
                }
                ScriptTarget::ParticleOverride { layer_idx, property } => {
                    if let Some(l) = st.layers.get_mut(*layer_idx) {
                        l.particle_overrides.entry(property.clone()).or_insert_with(|| initial_value.clone());
                    }
                }
                ScriptTarget::LayerProp { layer_idx, property } => {
                    if let Some(l) = st.layers.get_mut(*layer_idx) {
                        l.props.entry(property.clone()).or_insert_with(|| initial_value.clone());
                    }
                }
                ScriptTarget::SceneProp(property) => {
                    st.scene_props.entry(property.clone()).or_insert_with(|| initial_value.clone());
                }
                _ => {}
            }
        }

        let transformed = transform_script(source);
        let layer_idx_i32 = target.layer_idx().map(|i| i as i32).unwrap_or(-1);

        let mut entry = RegisteredScript {
            id,
            target,
            update: None,
            initial_value,
            has_init: false,
            has_update: false,
            has_apply_user_props: false,
            initialized: false,
            compile_failed: false,
            faulted: false,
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

            // 2. Make `thisLayer` / `thisObject` point at what the script is bound to.
            let globals = ctx.globals();
            let (kind, index, sub_index, property) = entry.target.bound_object();
            let context: JsValue = globals
                .get::<_, Function>("__wpe_context")
                .and_then(|f| f.call((layer_idx_i32, kind, index, sub_index, property, workshop_id(source))))
                .unwrap_or_else(|_| JsValue::new_null(ctx.clone()));
            let global = |name: &str| -> JsValue {
                globals.get(name).unwrap_or_else(|_| JsValue::new_null(ctx.clone()))
            };

            // 3. Execute top-level script body to obtain exports object under per-call deadline.
            let _guard = arm_deadline_ref(&self.deadline_ns, self.epoch);
            let exports: Object = match factory.call((
                global("thisScene"),
                global("shared"),
                global("engine"),
                global("input"),
                global("localStorage"),
            )) {
                Ok(obj) => obj,
                Err(err) => {
                    let msg = format_js_error(&ctx, err);
                    let interrupted = is_interrupted_message(&msg);
                    tracing::warn!(
                        target: "wpe_script",
                        script_id = id,
                        target = ?entry.target,
                        "script top-level eval error: {msg}"
                    );
                    entry.compile_failed = true;
                    entry.initialized = true;
                    if interrupted {
                        entry.faulted = true;
                        self.stats.faulted_scripts += 1;
                    }
                    self.stats.eval_errors += 1;
                    self.stats.error_messages.push(format!(
                        "[script {id} {:?}] top-level eval: {msg}",
                        entry.target
                    ));
                    return;
                }
            };
            drop(_guard);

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

            if let Some(layer) = entry.target.layer_idx()
                && !self.cursor_layers.contains(&layer)
                && CURSOR_HOOKS.iter().any(|h| matches!(exports.get::<_, JsValue>(*h), Ok(v) if v.is_function()))
            {
                self.cursor_layers.push(layer);
            }
            if let Ok(bind) = globals.get::<_, Function>("__wpe_bind") {
                let _ = bind.call::<_, ()>((exports.clone(), context));
            }
            entry.update = exports
                .get::<_, Option<Function>>("update")
                .ok()
                .flatten()
                .map(|f| Persistent::save(&ctx, f));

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
        if entry.initialized || entry.compile_failed || entry.faulted {
            return;
        }
        entry.initialized = true;
        if !entry.has_init {
            return;
        }

        let target = entry.target.clone();
        let initial = entry.initial_value.clone();
        let state_ref = self.state.clone();
        let deadline_ns = &self.deadline_ns;
        let epoch = self.epoch;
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

            let _guard = arm_deadline_ref(deadline_ns, epoch);
            match init_fn.call::<_, JsValue>((js_arg,)) {
                Ok(ret) => {
                    let sv = returned_value(&target, &ret);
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
            if is_interrupted_message(&msg) && !entry.faulted {
                entry.faulted = true;
                self.stats.faulted_scripts += 1;
            }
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
                    faulted = entry.faulted,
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
                if entry.compile_failed || entry.faulted || !entry.has_apply_user_props {
                    continue;
                }
                let Some(exports) = get_script_exports(&ctx, entry.id) else {
                    continue;
                };
                let Ok(func) = exports.get::<_, Function>("applyUserProperties") else {
                    continue;
                };
                let _guard = arm_deadline_ref(&self.deadline_ns, self.epoch);
                if let Err(err) = func.call::<_, JsValue>((user_props_js.clone(),)) {
                    let msg = format_js_error(&ctx, err);
                    if is_interrupted_message(&msg) && !entry.faulted {
                        entry.faulted = true;
                        self.stats.faulted_scripts += 1;
                    }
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
                            faulted = entry.faulted,
                            "script applyUserProperties() error: {msg}"
                        );
                    }
                }
            }
        });
        self.user_props_dirty = false;
    }

    /// Advance the clocks: engine time, animation layers and property timelines. The renderer samples the
    /// timelines between this and [`Self::run_scripts`].
    pub fn begin_frame(&mut self, dt: f32, runtime: f32, cursor_world: Vec2) {
        self.init_all();
        if self.user_props_dirty {
            self.apply_all_user_properties();
        }

        self.ended_anims = {
            let mut st = self.state.borrow_mut();
            st.frametime = dt;
            st.runtime = runtime;
            st.time_of_day = current_time_of_day();
            st.cursor_world = cursor_world;
            st.advance_animations(dt)
        };
    }

    /// Fill audio buffers, fire ended callbacks and timers, and run every `update(current_value)`.
    pub fn run_scripts(&mut self, audio: [AudioBands<'_>; 3]) {
        if self.scripts.is_empty() {
            return;
        }
        let ended_anims = std::mem::take(&mut self.ended_anims);
        let dt = self.state.borrow().frametime;

        let state_ref = self.state.clone();
        self.context.with(|ctx| {
            // 1. Push frame timing & audio buffers into JS once per frame.
            {
                let st = state_ref.borrow();
                let _ = sync_frame_to_js(&ctx, &st);
                if st.audio_resolutions != 0 {
                    let _ = sync_audio_to_js(&ctx, &audio);
                }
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
                if entry.compile_failed || entry.faulted || !entry.has_update {
                    continue;
                }
                let Some(update_fn) = entry.update.clone().and_then(|f| f.restore(&ctx).ok()) else {
                    continue;
                };

                let current_val = state_ref.borrow().read_target(&entry.target);
                let js_arg = script_value_to_js(&ctx, &current_val)
                    .unwrap_or_else(|_| JsValue::new_undefined(ctx.clone()));

                let _guard = arm_deadline_ref(&self.deadline_ns, self.epoch);
                match update_fn.call::<_, JsValue>((js_arg,)) {
                    Ok(ret) => {
                        let sv = returned_value(&entry.target, &ret);
                        if !matches!(sv, ScriptValue::Null) {
                            state_ref.borrow_mut().write_target(&entry.target, sv);
                        }
                    }
                    Err(err) => {
                        let msg = format_js_error(&ctx, err);
                        let interrupted = is_interrupted_message(&msg);
                        if interrupted && !entry.faulted {
                            entry.faulted = true;
                            self.stats.faulted_scripts += 1;
                        }
                        if !entry.update_error_logged || interrupted {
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
                                faulted = entry.faulted,
                                "script update() error (disabling/suppressing repeats): {msg}"
                            );
                        }
                    }
                }
            }
        });
    }

    /// Update `input.cursorScreenPosition` directly from normalized `(0..1, 0..1)` coordinates.
    pub fn set_cursor_screen_position(&mut self, norm_xy: Vec2) {
        if !norm_xy.is_finite() {
            return;
        }
        self.context.with(|ctx| {
            if let Ok(frame) = ctx.globals().get::<_, Object>("__wpe_frame") {
                let _ = frame.set("cursorScreenX", norm_xy.x.clamp(0.0, 1.0) as f64);
                let _ = frame.set("cursorScreenY", norm_xy.y.clamp(0.0, 1.0) as f64);
            }
        });
    }

    /// Dispatch a cursor event (`cursorDown`, `cursorUp`, `cursorMove`, `cursorEnter`, `cursorLeave`, `cursorClick`).
    pub fn dispatch_cursor_event(
        &mut self,
        hook_name: &str,
        layer_idx: Option<usize>,
        world_pos: Vec2,
        local_pos: Vec3,
    ) {
        self.init_all();
        self.context.with(|ctx| {
            let Ok(event) = Object::new(ctx.clone()) else {
                return;
            };
            if let Ok(v) = script_value_to_js(&ctx, &ScriptValue::Vec3(world_pos.extend(0.0))) {
                let _ = event.set("worldPosition", v);
            }
            if let Ok(v) = script_value_to_js(&ctx, &ScriptValue::Vec3(local_pos)) {
                let _ = event.set("localPosition", v);
            }

            for entry in &mut self.scripts {
                if entry.compile_failed || entry.faulted {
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
                    let _guard = arm_deadline_ref(&self.deadline_ns, self.epoch);
                    if let Err(err) = func.call::<_, JsValue>((event.clone(),)) {
                        let msg = format_js_error(&ctx, err);
                        if is_interrupted_message(&msg) && !entry.faulted {
                            entry.faulted = true;
                            self.stats.faulted_scripts += 1;
                            tracing::warn!(
                                target: "wpe_script",
                                script_id = entry.id,
                                hook = hook_name,
                                "disabling timed-out cursor event script: {msg}"
                            );
                        } else {
                            tracing::debug!(
                                target: "wpe_script",
                                script_id = entry.id,
                                hook = hook_name,
                                "cursor event error: {msg}"
                            );
                        }
                    }
                }
            }
        });
    }

    /// Calls `hook` on every script exporting it. Each script gets its own event object:
    /// workshop scripts do write to it (`if (event.state = ...)`), others must not see that.
    fn dispatch_media_event(
        &mut self,
        hook: &str,
        fill: impl for<'js> Fn(&Ctx<'js>, &Object<'js>) -> rquickjs::Result<()>,
    ) {
        self.init_all();
        self.context.with(|ctx| {
            for entry in &mut self.scripts {
                if entry.compile_failed || entry.faulted {
                    continue;
                }
                let Some(exports) = get_script_exports(&ctx, entry.id) else {
                    continue;
                };
                let Ok(func) = exports.get::<_, Function>(hook) else {
                    continue;
                };
                let Ok(event) = Object::new(ctx.clone()) else {
                    return;
                };
                if fill(&ctx, &event).is_err() {
                    return;
                }
                let _guard = arm_deadline_ref(&self.deadline_ns, self.epoch);
                if let Err(err) = func.call::<_, JsValue>((event,)) {
                    let msg = format_js_error(&ctx, err);
                    if is_interrupted_message(&msg) {
                        entry.faulted = true;
                        self.stats.faulted_scripts += 1;
                        tracing::warn!(
                            target: "wpe_script",
                            script_id = entry.id,
                            hook,
                            "disabling timed-out media event script: {msg}"
                        );
                    } else {
                        tracing::debug!(
                            target: "wpe_script",
                            script_id = entry.id,
                            hook,
                            "media event error: {msg}"
                        );
                    }
                }
            }
        });
    }

    /// `applyGeneralSettings` with the app language in WE's spelling, `en-us`.
    pub fn apply_general_settings(&mut self) {
        let locale = std::env::var("LANG").unwrap_or_default();
        let language = locale.split('.').next().unwrap_or_default().replace('_', "-").to_ascii_lowercase();
        let language = if language.contains('-') { language } else { "en-us".into() };
        self.dispatch_media_event("applyGeneralSettings", |_, e| e.set("language", language.as_str()));
    }

    /// `mediaStatusChanged`: whether media integration is available at all.
    pub fn dispatch_media_status(&mut self, enabled: bool) {
        self.dispatch_media_event("mediaStatusChanged", |_, e| e.set("enabled", enabled));
    }

    /// `mediaPlaybackChanged` (`0 = STOPPED`, `1 = PLAYING`, `2 = PAUSED`).
    pub fn dispatch_media_playback(&mut self, state: i32) {
        self.dispatch_media_event("mediaPlaybackChanged", |_, e| e.set("state", state));
    }

    /// `mediaPropertiesChanged`, fields the player does not report are empty strings.
    pub fn dispatch_media_properties(&mut self, info: &MediaInfo) {
        self.dispatch_media_event("mediaPropertiesChanged", |_, e| {
            e.set("title", info.title.as_str())?;
            e.set("artist", info.artist.as_str())?;
            e.set("subTitle", "")?;
            e.set("albumTitle", info.album_title.as_str())?;
            e.set("albumArtist", info.album_artist.as_str())?;
            e.set("genres", info.genres.as_str())?;
            e.set("contentType", "")
        });
    }

    /// `mediaThumbnailChanged`.
    pub fn dispatch_media_thumbnail(&mut self, thumb: &MediaThumbnail) {
        self.dispatch_media_event("mediaThumbnailChanged", |ctx, e| {
            e.set("hasThumbnail", thumb.has_thumbnail)?;
            for (name, color) in [
                ("primaryColor", thumb.primary),
                ("secondaryColor", thumb.secondary),
                ("tertiaryColor", thumb.tertiary),
                ("textColor", thumb.text),
                ("highContrastColor", thumb.high_contrast),
            ] {
                e.set(name, script_value_to_js(ctx, &ScriptValue::Vec3(color.into()))?)?;
            }
            Ok(())
        });
    }

    /// `mediaTimelineChanged`, whole seconds.
    pub fn dispatch_media_timeline(&mut self, position: u64, duration: u64) {
        self.dispatch_media_event("mediaTimelineChanged", |_, e| {
            e.set("position", position as f64)?;
            e.set("duration", duration as f64)
        });
    }

    /// Returns `true` if any registered script exports an `update()` hook and is not faulted.
    pub fn has_dynamic_scripts(&self) -> bool {
        self.scripts
            .iter()
            .any(|s| !s.compile_failed && !s.faulted && s.has_update)
    }

    /// Returns `true` if `layer_idx` has any script attached to it or its effects/animations.
    pub fn is_layer_scripted(&self, layer_idx: usize) -> bool {
        self.scripted_layers.contains(&layer_idx)
    }

    /// Run the callbacks scripts added with `IVideoTexture.addEndedCallback`.
    pub fn fire_video_ended(&mut self, layer_idx: usize) {
        self.context.with(|ctx| {
            if let Ok(fire) = ctx.globals().get::<_, Function>("__wpe_fireVideoEnded") {
                let _guard = arm_deadline_ref(&self.deadline_ns, self.epoch);
                if let Err(err) = fire.call::<_, ()>((layer_idx as i32,)) {
                    let _ = format_js_error(&ctx, err);
                }
            }
        });
    }

    pub fn cursor_layers(&self) -> Vec<usize> {
        self.cursor_layers.clone()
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

/// `export let __workshopId = '123';`, the editor adds it to scripts copied from another workshop item.
fn workshop_id(source: &str) -> &str {
    source
        .split_once("__workshopId")
        .and_then(|(_, rest)| rest.split(['\'', '"']).nth(1))
        .filter(|id| id.bytes().all(|b| b.is_ascii_digit()))
        .unwrap_or_default()
}

fn get_script_exports<'js>(ctx: &Ctx<'js>, script_id: usize) -> Option<Object<'js>> {
    let arr: Array = ctx.globals().get("__wpe_scripts").ok()?;
    arr.get::<Option<Object>>(script_id).ok().flatten()
}

#[inline]
fn arm_deadline_ref(deadline_ns: &AtomicU64, epoch: Instant) -> DeadlineGuard<'_> {
    let now_ns = epoch.elapsed().as_nanos() as u64;
    let limit =
        now_ns.saturating_add(Duration::from_millis(SCRIPT_CALL_TIMEOUT_MS).as_nanos() as u64);
    deadline_ns.store(limit, Ordering::Relaxed);
    DeadlineGuard(deadline_ns)
}

#[inline]
fn is_interrupted_message(msg: &str) -> bool {
    msg.to_ascii_lowercase().contains("interrupted")
}

fn sync_frame_to_js<'js>(ctx: &Ctx<'js>, state: &ScriptSceneState) -> rquickjs::Result<()> {
    let frame: Object = ctx.globals().get("__wpe_frame")?;
    frame.set("frametime", state.frametime as f64)?;
    frame.set("runtime", state.runtime as f64)?;
    frame.set("timeOfDay", state.time_of_day as f64)?;
    frame.set("canvasW", state.canvas_size.x as f64)?;
    frame.set("canvasH", state.canvas_size.y as f64)?;
    frame.set("screenW", state.screen_size.x as f64)?;
    frame.set("screenH", state.screen_size.y as f64)?;
    frame.set("cursorX", state.cursor_world.x as f64)?;
    frame.set("cursorY", state.cursor_world.y as f64)?;
    let screen_x = if state.canvas_size.x > 0.0 {
        (state.cursor_world.x / state.canvas_size.x).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let screen_y = if state.canvas_size.y > 0.0 {
        (1.0 - state.cursor_world.y / state.canvas_size.y).clamp(0.0, 1.0)
    } else {
        0.0
    };
    frame.set("cursorScreenX", screen_x as f64)?;
    frame.set("cursorScreenY", screen_y as f64)?;
    frame.set("cursorDown", state.cursor_left_down)?;
    Ok(())
}

/// Write the spectrum into the Float32Arrays the scripts hold.
fn sync_audio_to_js<'js>(ctx: &Ctx<'js>, audio: &[AudioBands<'_>; 3]) -> rquickjs::Result<()> {
    let buffers: Object = ctx.globals().get("__wpe_audioBuffers")?;
    for (left, right) in audio {
        let Some(buffer) = buffers.get::<_, Option<Object>>(left.len() as u32)? else {
            continue;
        };
        let write = |name: &str, value: &dyn Fn(usize) -> f32| -> rquickjs::Result<()> {
            let array: TypedArray<f32> = buffer.get(name)?;
            if let Some(raw) = array.as_raw() {
                let data = raw.ptr.as_ptr().cast::<f32>();
                for i in 0..array.len().min(left.len()) {
                    // SAFETY: `i` is inside the array and nothing else touches the JS heap during this call.
                    unsafe { data.add(i).write_unaligned(value(i)) };
                }
            }
            Ok(())
        };
        write("left", &|i| left[i])?;
        write("right", &|i| right[i])?;
        write("average", &|i| 0.5 * (left[i] + right[i]))?;
    }
    Ok(())
}

/// Convert what a hook returned to a value of the property it is bound to.
fn returned_value<'js>(target: &ScriptTarget, ret: &JsValue<'js>) -> ScriptValue {
    match target {
        ScriptTarget::LayerText(_) => js_to_text(ret),
        _ => js_to_script_value(ret),
    }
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

/// Apply the `scriptproperties` stored in scene.json onto a script's `scriptProperties` object.
///
/// Same rules as `_Internal.updateScriptProperties` in WE's baseclasses.js: only keys the script declares are
/// set, colours become a `Vec3` when the declared default is one, everything else stays as stored.
fn apply_script_properties<'js>(
    ctx: &Ctx<'js>,
    sp_obj: &Object<'js>,
    overrides: &serde_json::Map<String, JsonValue>,
    state: &ScriptSceneState,
) {
    let is_vec3: Option<Function> = ctx.eval("(v => v instanceof Vec3)").ok();
    for (key, raw) in overrides {
        let Ok(existing) = sp_obj.get::<_, JsValue>(key.as_str()) else {
            continue;
        };
        if existing.is_undefined() {
            continue;
        }
        let Some(resolved) = resolve_script_property(raw, state) else {
            continue;
        };
        let wants_vec3 = is_vec3.as_ref().is_some_and(|f| f.call((existing,)).unwrap_or(false));
        let value = match resolved {
            ScriptValue::String(s) if wants_vec3 => ScriptValue::Vec3(wpe_core::parse_vec3(&s, glam::Vec3::ZERO)),
            v @ ScriptValue::Vec3(_) if !wants_vec3 => ScriptValue::String(v.as_string()),
            v => v,
        };
        if let Ok(v) = script_value_to_js(ctx, &value) {
            let _ = sp_obj.set(key.as_str(), v);
        }
    }
}

/// `{"user": "name", "value": fallback}`, where the fallback can be bound to another property again.
fn resolve_script_property(raw: &JsonValue, state: &ScriptSceneState) -> Option<ScriptValue> {
    let Some(obj) = raw.as_object() else {
        return Some(ScriptValue::from_json(raw));
    };
    let user = obj.get("user").and_then(|u| u.as_str().or_else(|| u.get("name")?.as_str()));
    match user.and_then(|name| state.user_properties.get(name)) {
        Some(v) => Some(v.clone()),
        None => resolve_script_property(obj.get("value")?, state),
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

/// Fixed start time for repeatable renders: `WPE_FAKE_CLOCK=2026-06-01T12:00`. `Date` then follows the scene
/// time, so scripts that wait for real seconds also run at headless speed.
const TEST_CLOCK_JS: &str = r#"
(function() {
  const RealDate = Date;
  const start = new RealDate(__wpe.testClock()).getTime();
  const now = () => start + __wpe_frame.runtime * 1000;
  globalThis.Date = class Date extends RealDate {
    constructor(...args) { if (args.length === 0) super(now()); else super(...args); }
    static now() { return now(); }
  };
  Object.defineProperty(__wpe_frame, 'timeOfDay', {
    get() { const d = new Date(); return (d.getHours() * 3600 + d.getMinutes() * 60 + d.getSeconds()) / 86400; },
    set() {}
  });
})();
"#;

/// Current local time-of-day as a normalized float in `[0.0, 1.0)`.
fn current_time_of_day() -> f32 {
    let mut now: libc::timeval = unsafe { std::mem::zeroed() };
    let mut local: libc::tm = unsafe { std::mem::zeroed() };
    // SAFETY: both structs are plain data owned by this function.
    unsafe {
        libc::gettimeofday(&mut now, std::ptr::null_mut());
        libc::localtime_r(&now.tv_sec, &mut local);
    }
    let secs = (local.tm_hour * 3600 + local.tm_min * 60 + local.tm_sec) as f64 + now.tv_usec as f64 * 1e-6;
    (secs / 86_400.0) as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene_bridge::{ScriptEffectState, ScriptLayerKind, ScriptLayerState};
    use crate::timeline::{ScriptTimeline, TimelineKey, TimelineMode};

    fn frame(engine: &mut ScriptEngine, dt: f32, runtime: f32, cursor: Vec2) {
        engine.begin_frame(dt, runtime, cursor);
        engine.run_scripts([(&[0.0; 16], &[0.0; 16]), (&[0.0; 32], &[0.0; 32]), (&[0.0; 64], &[0.0; 64])]);
    }

    fn layer(name: &str, kind: ScriptLayerKind) -> ScriptLayerState {
        ScriptLayerState { name: name.into(), kind, ..Default::default() }
    }

    fn engine_with(layers: Vec<ScriptLayerState>) -> ScriptEngine {
        let layers = layers
            .into_iter()
            .enumerate()
            .map(|(i, l)| ScriptLayerState { id: 100 + i as i64, sort_order: i as i32, ..l })
            .collect();
        let state = ScriptSceneState { layers, ..Default::default() };
        ScriptEngine::new(Path::new("/nonexistent/assets"), state).unwrap()
    }

    fn add(engine: &mut ScriptEngine, target: ScriptTarget, source: &str, value: ScriptValue) {
        engine.register_script(target, source, &serde_json::Map::new(), value);
    }

    #[test]
    fn this_layer_follows_the_calling_script() {
        let mut e = engine_with(vec![layer("lib", ScriptLayerKind::Image), layer("user", ScriptLayerKind::Image)]);
        let lib = "class C { constructor() { this.name = thisLayer.name; } } shared.C = C;
                   shared.later = fn => engine.setTimeout(fn, 5);";
        add(&mut e, ScriptTarget::LayerVisible(0), lib, ScriptValue::Bool(true));
        let user = "export function init(v) {
                        shared.made = new shared.C().name;
                        shared.later(() => { shared.timer = thisLayer.name; });
                    }";
        add(&mut e, ScriptTarget::LayerVisible(1), user, ScriptValue::Bool(true));
        add(&mut e, ScriptTarget::LayerAlpha(0), "export function update(v) { return v; }", ScriptValue::Float(1.0));
        frame(&mut e, 0.01, 0.01, Vec2::ZERO);
        assert_eq!(e.eval_to_string("shared.made").unwrap(), "user");
        assert_eq!(e.eval_to_string("shared.timer").unwrap(), "user");
        assert!(e.stats().error_messages.is_empty(), "{:?}", e.stats().error_messages);
    }

    #[test]
    fn scripts_play_the_timeline_of_their_property() {
        let mut l = layer("cover", ScriptLayerKind::Image);
        let key = TimelineKey { effect: None, pass: 0, property: "alpha".into() };
        l.timelines.push(ScriptTimeline::new(key, "fade".into(), 10.0, 20.0, TimelineMode::Single, true));
        let mut e = engine_with(vec![l]);
        let source = "export function init(v) {
                          shared.none = thisLayer.getAnimation('nope');
                          shared.same = thisLayer.getAnimation('fade') === thisObject.getAnimation();
                          thisObject.getAnimation().play();
                      }";
        add(&mut e, ScriptTarget::LayerAlpha(0), source, ScriptValue::Float(1.0));
        frame(&mut e, 0.5, 0.5, Vec2::ZERO);
        assert_eq!(e.state().layers[0].timelines[0].frame, 5.0);
        assert_eq!(e.eval_to_string("shared.none").unwrap(), "null");
        assert_eq!(e.eval_to_string("shared.same").unwrap(), "true");
    }

    #[test]
    fn created_layers_are_sorted_and_found() {
        let mut e = engine_with(vec![layer("a", ScriptLayerKind::Image), layer("b", ScriptLayerKind::Text)]);
        let source = "export let __workshopId = '77';
                      export function init(v) {
                          const bar = thisScene.createLayer('models/bar.json');
                          bar.alignment = 'bottom';
                          thisScene.sortLayer(bar, thisScene.getLayerIndex(thisLayer));
                          thisScene.createLayer({ text: 'hi', name: 'label', origin: thisLayer.origin }, 'after');
                          thisScene.destroyLayer('a');
                          shared.order = thisScene.enumerateLayers().map(l => l.name).join();
                          shared.gone = thisScene.getLayer('a');
                          shared.asset = 'getEffect' in bar && !('instance' in bar);
                      }";
        add(&mut e, ScriptTarget::LayerVisible(1), source, ScriptValue::Bool(true));
        e.init_all();
        assert!(e.stats().error_messages.is_empty(), "{:?}", e.stats().error_messages);
        assert_eq!(e.eval_to_string("shared.order").unwrap(), ",b,label");
        assert_eq!(e.eval_to_string("shared.gone").unwrap(), "null");
        assert_eq!(e.eval_to_string("shared.asset").unwrap(), "true");
        let st = e.state();
        assert_eq!(st.layers[2].workshop_id, "77");
        assert_eq!(st.layers[2].props["alignment"], ScriptValue::String("bottom".into()));
        assert_eq!(st.layers[3].text, "hi");
    }

    #[test]
    fn values_keep_the_type_of_their_property() {
        let mut l = layer("t", ScriptLayerKind::Text);
        l.effects.push(ScriptEffectState { pass_count: 1, ..Default::default() });
        let mut e = engine_with(vec![l]);
        e.state_mut().user_properties.insert("mode".into(), ScriptValue::String("1".into()));
        add(&mut e, ScriptTarget::LayerText(0), "export function update(v) { return 0.1 + 0.2; }", ScriptValue::Null);
        let uniform = ScriptTarget::ShaderUniform { layer_idx: 0, effect_idx: 0, pass_idx: 0, uniform: "speed".into() };
        let source = "export function update(v) { shared.speed = v; thisObject.other = 3; return v + 1; }";
        add(&mut e, uniform, source, ScriptValue::Float(2.0));
        let source = "export var scriptProperties = createScriptProperties()
                          .addText({ name: 'mode', value: '' }).addColor({ name: 'tint', value: new Vec3(1, 1, 1) }).finish();
                      export function init(v) {
                          shared.mode = scriptProperties.mode === '1' && scriptProperties.unknown === undefined;
                          shared.tint = scriptProperties.tint.y;
                      }";
        let overrides = serde_json::json!({
            "mode": { "user": "gone", "value": { "user": "mode", "value": "0" } }, "tint": "0 0.5 1", "unknown": 1
        });
        e.register_script(ScriptTarget::LayerVisible(0), source, overrides.as_object().unwrap(), ScriptValue::Bool(true));
        frame(&mut e, 0.01, 0.01, Vec2::ZERO);
        assert_eq!(e.state().layers[0].text, "0.30000000000000004");
        assert_eq!(e.eval_to_string("shared.speed").unwrap(), "2");
        assert_eq!(e.state().layers[0].effects[0].uniforms["speed"], ScriptValue::Float(3.0));
        assert_eq!(e.state().layers[0].effects[0].uniforms["other"], ScriptValue::Float(3.0));
        assert_eq!(e.eval_to_string("shared.mode").unwrap(), "true");
        assert_eq!(e.eval_to_string("shared.tint").unwrap(), "0.5");
    }

    #[test]
    fn intervals_and_engine_animate() {
        let mut e = engine_with(vec![layer("a", ScriptLayerKind::Image)]);
        let source = "shared.ticks = 0;
                      export function init(v) {
                          const stop = engine.setInterval(() => { if (++shared.ticks === 3) stop(); }, 10);
                          engine.animate(thisLayer, 'alpha', 1, 0, { seconds: 0.1 }).then(() => { shared.done = true; });
                      }";
        add(&mut e, ScriptTarget::LayerVisible(0), source, ScriptValue::Bool(true));
        for i in 0..6 {
            frame(&mut e, 0.01, i as f32 * 0.01, Vec2::ZERO);
        }
        assert_eq!(e.eval_to_string("shared.ticks").unwrap(), "3");
        assert!((e.state().layers[0].alpha - 0.5).abs() < 0.01, "{}", e.state().layers[0].alpha);
        for i in 0..6 {
            frame(&mut e, 0.01, i as f32 * 0.01, Vec2::ZERO);
        }
        assert_eq!(e.state().layers[0].alpha, 0.0);
        assert_eq!(e.eval_to_string("shared.done").unwrap(), "true");
    }

    #[test]
    fn timeout_disables_runaway_script_without_blocking_siblings() {
        let state = ScriptSceneState::default();
        let mut engine = ScriptEngine::new(Path::new("/nonexistent/assets"), state).unwrap();

        let bad_id = engine.register_script(
            ScriptTarget::Custom { layer_idx: None, key: "bad".into() },
            "export function update(v) { while (true) {} return 1; }",
            &serde_json::Map::new(),
            ScriptValue::Float(0.0),
        );
        let good_id = engine.register_script(
            ScriptTarget::Custom { layer_idx: None, key: "good".into() },
            "export function update(v) { return (v || 0) + 1; }",
            &serde_json::Map::new(),
            ScriptValue::Float(0.0),
        );
        assert_ne!(bad_id, good_id);

        let start = Instant::now();
        frame(&mut engine, 1.0 / 60.0, 0.0, Vec2::ZERO);
        let first_elapsed = start.elapsed();
        assert!(first_elapsed < Duration::from_millis(500), "first frame took {first_elapsed:?}");
        assert_eq!(engine.stats().faulted_scripts, 1);

        // Second frame skips the faulted script instantly and still ticks the healthy sibling.
        let start2 = Instant::now();
        frame(&mut engine, 1.0 / 60.0, 0.02, Vec2::ZERO);
        assert!(start2.elapsed() < Duration::from_millis(25));
        let good_val = engine.state().read_target(&ScriptTarget::Custom {
            layer_idx: None,
            key: "good".into(),
        });
        assert_eq!(good_val, ScriptValue::Float(2.0));
    }

    #[test]
    fn globals_extensions_and_media_dispatch() {
        let state = ScriptSceneState::default();
        let mut engine = ScriptEngine::new(Path::new("/nonexistent/assets"), state).unwrap();

        // Check engine flags & vram.
        assert_eq!(engine.eval_to_string("engine.isDesktopDevice()").unwrap(), "true");
        assert_eq!(engine.eval_to_string("engine.isMobileDevice()").unwrap(), "false");
        assert_eq!(engine.eval_to_string("engine.isWallpaper()").unwrap(), "true");
        assert_eq!(engine.eval_to_string("engine.isScreensaver()").unwrap(), "false");
        assert_eq!(engine.eval_to_string("engine.isRunningInEditor()").unwrap(), "false");
        assert_eq!(engine.eval_to_string("engine.isLandscape()").unwrap(), "true");
        assert_eq!(engine.eval_to_string("engine.isPortrait()").unwrap(), "false");

        // Check WEMath, WEVector, MediaPlaybackEvent.
        assert_eq!(engine.eval_to_string("WEMath.fract(2.25)").unwrap(), "0.25");
        assert_eq!(engine.eval_to_string("WEMath.mod(-1, 3)").unwrap(), "2");
        assert_eq!(engine.eval_to_string("WEMath.step(0.5, 0.4)").unwrap(), "0");
        assert_eq!(engine.eval_to_string("WEMath.step(0.5, 0.5)").unwrap(), "1");
        assert_eq!(
            engine.eval_to_string("WEVector.angleVector3(new Vec3(0, 0, 0)).toString()").unwrap(),
            "1 0 0"
        );
        assert_eq!(
            engine.eval_to_string("WEVector.vectorAngle3(new Vec3(1, 0, 0)).toString()").unwrap(),
            "0 0 0"
        );
        assert_eq!(engine.eval_to_string("MediaPlaybackEvent.PLAYBACK_STOPPED").unwrap(), "0");
        assert_eq!(engine.eval_to_string("MediaPlaybackEvent.PLAYBACK_PLAYING").unwrap(), "1");
        assert_eq!(engine.eval_to_string("MediaPlaybackEvent.PLAYBACK_PAUSED").unwrap(), "2");

        // Media events dispatch.
        engine.register_script(
            ScriptTarget::Custom { layer_idx: None, key: "media".into() },
            r#"
            export function mediaPropertiesChanged(ev) {
                shared.mediaTitle = ev.title;
                shared.mediaArtist = ev.artist;
            }
            export function mediaThumbnailChanged(ev) {
                shared.mediaThumb = ev.hasThumbnail + ' ' + ev.primaryColor.add(ev.textColor).toString();
            }
            export function mediaStatusChanged(ev) {
                shared.mediaEnabled = ev.enabled;
            }
            export function mediaPlaybackChanged(ev) {
                shared.mediaState = ev.state;
                ev.state = 7;
            }
            export function mediaTimelineChanged(ev) {
                shared.mediaPos = ev.position;
                shared.mediaDur = ev.duration;
            }
            "#,
            &serde_json::Map::new(),
            ScriptValue::Null,
        );
        engine.register_script(
            ScriptTarget::Custom { layer_idx: None, key: "media2".into() },
            "export function mediaPlaybackChanged(ev) { shared.mediaState2 = ev.state; }",
            &serde_json::Map::new(),
            ScriptValue::Null,
        );
        engine.dispatch_media_status(true);
        engine.dispatch_media_properties(&MediaInfo {
            title: "Track".into(),
            artist: "Artist".into(),
            ..Default::default()
        });
        engine.dispatch_media_thumbnail(&MediaThumbnail {
            has_thumbnail: true,
            primary: [1.0, 0.0, 0.5],
            text: [0.0, 1.0, 0.0],
            ..Default::default()
        });
        engine.dispatch_media_playback(1);
        engine.dispatch_media_timeline(42, 180);

        assert_eq!(engine.eval_to_string("shared.mediaTitle").unwrap(), "Track");
        assert_eq!(engine.eval_to_string("shared.mediaArtist").unwrap(), "Artist");
        assert_eq!(engine.eval_to_string("shared.mediaThumb").unwrap(), "true 1 1 0.5");
        assert_eq!(engine.eval_to_string("shared.mediaEnabled").unwrap(), "true");
        assert_eq!(engine.eval_to_string("shared.mediaState").unwrap(), "1");
        // one script writing to its event must not leak into the next one
        assert_eq!(engine.eval_to_string("shared.mediaState2").unwrap(), "1");
        assert_eq!(engine.eval_to_string("shared.mediaPos").unwrap(), "42");
        assert_eq!(engine.eval_to_string("shared.mediaDur").unwrap(), "180");

        engine.dispatch_media_playback(0);
        assert_eq!(engine.eval_to_string("shared.mediaState").unwrap(), "0");

        // Cursor position in pixels from the top left.
        frame(&mut engine, 1.0 / 60.0, 0.0, Vec2::new(960.0, 270.0));
        assert_eq!(engine.eval_to_string("input.cursorScreenPosition.toString()").unwrap(), "960 810");
    }
}
