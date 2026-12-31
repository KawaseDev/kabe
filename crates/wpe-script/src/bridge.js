// SceneScript host objects, see lib.sceneScript.d.ts in the Wallpaper Engine install for the reference.
// `__wpe` holds the Rust callbacks from scene_bridge.rs.
(function() {
  const __wpe = globalThis.__wpe;

  globalThis.__wpe_mkVec2 = (x, y) => new Vec2(x, y);
  globalThis.__wpe_mkVec3 = (x, y, z) => new Vec3(x, y, z);
  globalThis.__wpe_mkVec4 = (x, y, z, w) => new Vec4(x, y, z, w);

  // Pushed from Rust once per frame, so reading them costs no call into Rust.
  const frame = globalThis.__wpe_frame = {
    frametime: 1 / 60,
    runtime: 0,
    timeOfDay: 0.5,
    canvasW: 1920,
    canvasH: 1080,
    screenW: 1920,
    screenH: 1080,
    cursorX: 0,
    cursorY: 0,
    cursorScreenX: 0,
    cursorScreenY: 0,
    cursorDown: false
  };

  // --- Script context ---
  // thisLayer and thisObject are globals that follow the script being called: a class one script puts on
  // `shared` has to see the layer of whoever calls it.
  let cur = null;
  function enter(rec) {
    cur = rec;
    globalThis.thisLayer = rec.layer;
    globalThis.thisObject = rec.object;
  }
  globalThis.__wpe_context = function(layerIdx, kind, a, b, property, workshopId) {
    const layer = layerIdx >= 0 ? getLayerWrapper(layerIdx) : null;
    let object = layer;
    if (kind === 'effect') object = getEffectWrapper(layerIdx, a);
    else if (kind === 'material') object = getMaterialWrapper(layerIdx, a, b);
    else if (kind === 'animation') object = getAnimLayerWrapper(layerIdx, a);
    else if (kind === 'particle') object = layer.instance;
    else if (kind === 'scene') object = thisScene;
    const rec = { layer, object, layerIdx, effect: kind === 'effect' || kind === 'material' ? a : -1, property, workshopId };
    enter(rec);
    return rec;
  };
  // Wrap every exported hook so callers do not have to know about the context.
  globalThis.__wpe_bind = function(exports, rec) {
    for (const name in exports) {
      const fn = exports[name];
      if (typeof fn !== 'function') continue;
      exports[name] = function(a, b) {
        cur = rec;
        globalThis.thisLayer = rec.layer;
        globalThis.thisObject = rec.object;
        return fn(a, b);
      };
    }
  };

  function report(what, e) {
    __wpe.log(2, what + ' error: ' + (e && e.message ? e.message : String(e)));
  }
  // Run a callback a script registered earlier in the context it was registered from.
  function callIn(rec, what, fn, arg) {
    const prev = cur;
    if (rec) enter(rec);
    try { fn(arg); } catch (e) { report(what, e); }
    if (prev) enter(prev);
  }

  // --- Audio buffers, one per resolution shared by all scripts and filled by Rust every frame ---
  const audioBuffers = globalThis.__wpe_audioBuffers = {};
  function registerAudioBuffers(res) {
    const len = (res === 32 || res === 64) ? res : 16;
    if (!audioBuffers[len]) {
      audioBuffers[len] = {
        left: new Float32Array(len),
        right: new Float32Array(len),
        average: new Float32Array(len)
      };
      __wpe.audioRegistered(len);
    }
    return audioBuffers[len];
  }

  // --- Timers ---
  let nextTimerId = 1;
  let timers = [];
  function addTimer(fn, delay, interval) {
    if (typeof fn !== 'function') return null;
    const entry = { id: nextTimerId++, fn, remaining: delay, interval, canceled: false, rec: cur };
    timers.push(entry);
    const cancel = function() { entry.canceled = true; };
    cancel._timerId = entry.id;
    return cancel;
  }
  function setTimeoutImpl(fn, delay) {
    return addTimer(fn, Math.max(0, Number(delay) || 0), 0);
  }
  function setIntervalImpl(fn, delay) {
    const ms = Number(delay);
    return ms > 0 ? addTimer(fn, ms, ms) : null;
  }
  function clearTimer(handle) {
    if (typeof handle === 'function') { handle(); return; }
    for (const t of timers) if (t.id === handle) t.canceled = true;
  }
  globalThis.__wpe_tickTimers = function(dtMs) {
    if (animations.length > 0) tickAnimations(dtMs);
    if (timers.length === 0) return;
    const due = [];
    for (const t of timers) {
      if (t.canceled) continue;
      t.remaining -= dtMs;
      if (t.remaining <= 0) due.push(t);
    }
    if (due.length === 0) return;
    for (const t of due) {
      if (t.canceled) continue;
      if (t.interval > 0) t.remaining = Math.max(t.remaining + t.interval, 0);
      else t.canceled = true;
      callIn(t.rec, 'timer', t.fn);
    }
    timers = timers.filter(t => !t.canceled);
  };

  // --- engine.animate ---
  const easings = {
    linear: t => t,
    easeIn: t => t * t,
    easeOut: t => t * (2 - t),
    easeInOut: t => t < 0.5 ? 2 * t * t : 1 - 2 * (1 - t) * (1 - t)
  };
  const animations = [];
  const copyValue = v => typeof v === 'number' ? v : v.copy();
  function firstMs(ms, seconds, plain) {
    if (ms !== undefined) return ms;
    if (seconds !== undefined) return seconds * 1000;
    return plain;
  }
  function animate(target, key, ...rest) {
    const options = rest.pop();
    const to = copyValue(rest.pop());
    const from = rest.length > 0 ? copyValue(rest.pop()) : undefined;
    const isGetter = typeof target === 'function';
    const duration = firstMs(options.milliseconds, options.seconds, options.duration);
    const delay = firstMs(options.delaymilliseconds, options.delayseconds, options.delay) || 0;
    if (!(duration >= 0 && duration < Infinity) || !(delay >= 0 && delay < Infinity)) {
      throw new RangeError('engine.animate needs a finite, nonnegative duration and delay');
    }
    for (const a of animations) if (a.target === target && a.key === key) finish(a, false);
    const anim = {
      target, key, to, from, duration, delay, elapsed: 0, state: 'active', rec: cur, then: [],
      onComplete: options.onComplete, onCancelled: options.onCancelled,
      ease: easings[options.easing] || easings.linear,
      get: isGetter ? target : () => target[key],
      set: isGetter ? key : v => { target[key] = v; }
    };
    if (from !== undefined && delay === 0) {
      anim.start = from;
      anim.set(copyValue(from));
      anim.hold = true;
    }
    animations.push(anim);
    const handle = function() { return finish(anim, false); };
    handle.then = function(callback) {
      if (anim.state === 'active') anim.then.push(callback);
      else if (anim.state === 'completed') callback();
      return handle;
    };
    return handle;
  }
  function finish(anim, completed) {
    if (anim.state !== 'active') return false;
    anim.state = completed ? 'completed' : 'cancelled';
    const first = completed ? anim.onComplete : anim.onCancelled;
    if (typeof first === 'function') callIn(anim.rec, 'animate callback', first);
    if (completed) for (const fn of anim.then) callIn(anim.rec, 'animate callback', fn);
    return true;
  }
  function stepAnimation(anim, dtMs) {
    let dt = dtMs;
    if (anim.delay > 0) {
      anim.delay -= dt;
      if (anim.delay > 0) return;
      dt = -anim.delay;
      anim.delay = 0;
      if (anim.from !== undefined) {
        anim.start = anim.from;
        anim.set(copyValue(anim.from));
        return;
      }
    }
    if (anim.hold) { anim.hold = false; return; }
    if (anim.start === undefined) anim.start = copyValue(anim.get());
    anim.elapsed += dt;
    const t = anim.duration > 0 ? Math.min(1, anim.elapsed / anim.duration) : 1;
    if (t >= 1) {
      anim.set(copyValue(anim.to));
      finish(anim, true);
      return;
    }
    const k = anim.ease(t);
    anim.set(typeof anim.to === 'number' ? anim.start + (anim.to - anim.start) * k : anim.start.mix(anim.to, k));
  }
  function tickAnimations(dtMs) {
    for (const anim of animations.slice()) {
      if (anim.state !== 'active') continue;
      callIn(anim.rec, 'animate', () => stepAnimation(anim, dtMs));
    }
    for (let i = animations.length - 1; i >= 0; i--) if (animations[i].state !== 'active') animations.splice(i, 1);
  }

  // --- Property timelines ---
  const timelineCache = new Map();
  class IAnimation {
    constructor(layerIdx, idx) { this._layerIdx = layerIdx; this._timeline = idx; }
    get name() { return __wpe.getTimelineProp(this._layerIdx, this._timeline, 'name'); }
    get fps() { return __wpe.getTimelineProp(this._layerIdx, this._timeline, 'fps'); }
    get frameCount() { return __wpe.getTimelineProp(this._layerIdx, this._timeline, 'frameCount'); }
    get duration() { return this.frameCount / this.fps; }
    get rate() { return __wpe.getTimelineProp(this._layerIdx, this._timeline, 'rate'); }
    set rate(v) { __wpe.timelineControl(this._layerIdx, this._timeline, 'rate', Number(v)); }
    play() { __wpe.timelineControl(this._layerIdx, this._timeline, 'play', 0); }
    pause() { __wpe.timelineControl(this._layerIdx, this._timeline, 'pause', 0); }
    stop() { __wpe.timelineControl(this._layerIdx, this._timeline, 'stop', 0); }
    isPlaying() { return __wpe.getTimelineProp(this._layerIdx, this._timeline, 'playing'); }
    getFrame() { return __wpe.getTimelineProp(this._layerIdx, this._timeline, 'frame'); }
    setFrame(f) { __wpe.timelineControl(this._layerIdx, this._timeline, 'frame', Number(f)); }
  }
  function getTimelineWrapper(layerIdx, idx) {
    if (idx < 0) return null;
    const key = layerIdx * 4096 + idx;
    let w = timelineCache.get(key);
    if (!w) timelineCache.set(key, w = new IAnimation(layerIdx, idx));
    return w;
  }
  // effect is -1 for the layer itself. Without a name this is the timeline of the property the script is bound to.
  function findAnimation(layerIdx, effect, name) {
    if (name === undefined) {
      if (!cur) return null;
      return getTimelineWrapper(cur.layerIdx, __wpe.findTimeline(cur.layerIdx, cur.effect, cur.property));
    }
    return getTimelineWrapper(layerIdx, __wpe.findTimeline(layerIdx, effect, String(name)));
  }

  // --- Animation layers ---
  const animEndedCallbacks = new Map();
  globalThis.__wpe_fireAnimEnded = function(layerIdx, animIdx) {
    const cbs = animEndedCallbacks.get(layerIdx + ':' + animIdx);
    if (cbs) for (const c of cbs.slice()) callIn(c.rec, 'animation ended callback', c.fn);
  };
  const animLayerCache = new Map();
  class IAnimationLayer {
    constructor(layerIdx, animIdx) {
      this._layerIdx = layerIdx;
      this._animIdx = animIdx;
    }
    get id() { return __wpe.getAnimProp(this._layerIdx, this._animIdx, 'id'); }
    getFrame() { return __wpe.getAnimProp(this._layerIdx, this._animIdx, 'frame'); }
    setFrame(f) { __wpe.setAnimProp(this._layerIdx, this._animIdx, 'frame', Number(f)); }
    isPlaying() { return !!__wpe.getAnimProp(this._layerIdx, this._animIdx, 'playing'); }
    play() { __wpe.animControl(this._layerIdx, this._animIdx, 'play'); }
    pause() { __wpe.animControl(this._layerIdx, this._animIdx, 'pause'); }
    stop() { __wpe.animControl(this._layerIdx, this._animIdx, 'stop'); }
    addEndedCallback(fn) {
      if (typeof fn !== 'function') return;
      const key = this._layerIdx + ':' + this._animIdx;
      if (!animEndedCallbacks.has(key)) animEndedCallbacks.set(key, []);
      animEndedCallbacks.get(key).push({ fn, rec: cur });
    }
    getAnimation(name) { return findAnimation(this._layerIdx, -1, name); }
  }
  for (const name of ['name', 'visible', 'rate', 'blend', 'additive']) {
    Object.defineProperty(IAnimationLayer.prototype, name, {
      get() { return __wpe.getAnimProp(this._layerIdx, this._animIdx, name); },
      set(v) { __wpe.setAnimProp(this._layerIdx, this._animIdx, name, v); }
    });
  }
  for (const name of ['frameCount', 'fps', 'duration']) {
    Object.defineProperty(IAnimationLayer.prototype, name, {
      get() { return __wpe.getAnimProp(this._layerIdx, this._animIdx, name); }
    });
  }
  function getAnimLayerWrapper(layerIdx, animIdx) {
    const key = layerIdx * 4096 + animIdx;
    let w = animLayerCache.get(key);
    if (!w) animLayerCache.set(key, w = new IAnimationLayer(layerIdx, animIdx));
    return w;
  }

  class ITextureAnimation {
    constructor(layerIdx) { this._layerIdx = layerIdx; }
    get rate() { return __wpe.getTexAnimProp(this._layerIdx, 'rate'); }
    set rate(v) { __wpe.setTexAnimProp(this._layerIdx, 'rate', Number(v)); }
    get frameCount() { return __wpe.getTexAnimProp(this._layerIdx, 'frameCount'); }
    get duration() { return __wpe.getTexAnimProp(this._layerIdx, 'duration'); }
    getFrame() { return Math.floor(__wpe.getTexAnimProp(this._layerIdx, 'frame')); }
    setFrame(f) { __wpe.setTexAnimProp(this._layerIdx, 'frame', Math.floor(Number(f))); }
    isPlaying() { return !!__wpe.getTexAnimProp(this._layerIdx, 'playing'); }
    play() { __wpe.texAnimControl(this._layerIdx, 'play'); }
    pause() { __wpe.texAnimControl(this._layerIdx, 'pause'); }
    stop() { __wpe.texAnimControl(this._layerIdx, 'stop'); }
    join() { __wpe.texAnimControl(this._layerIdx, 'join'); }
  }

  const videoEndedCallbacks = new Map();
  globalThis.__wpe_fireVideoEnded = function(layerIdx) {
    const cbs = videoEndedCallbacks.get(layerIdx);
    if (cbs) for (const c of cbs.slice()) callIn(c.rec, 'video ended callback', c.fn);
  };
  class IVideoTexture {
    constructor(layerIdx) { this._layerIdx = layerIdx; }
    get rate() { return __wpe.getVideoProp(this._layerIdx, 'rate'); }
    set rate(v) { __wpe.setVideoProp(this._layerIdx, 'rate', Number(v)); }
    get duration() { return __wpe.getVideoProp(this._layerIdx, 'duration'); }
    get loop() { return !!__wpe.getVideoProp(this._layerIdx, 'loop'); }
    set loop(v) { __wpe.setVideoProp(this._layerIdx, 'loop', !!v); }
    isPlaying() { return !!__wpe.getVideoProp(this._layerIdx, 'playing'); }
    getCurrentTime() { return __wpe.getVideoProp(this._layerIdx, 'currentTime'); }
    setCurrentTime(t) { __wpe.setVideoProp(this._layerIdx, 'currentTime', Number(t)); }
    play() { __wpe.videoControl(this._layerIdx, 'play'); }
    pause() { __wpe.videoControl(this._layerIdx, 'pause'); }
    stop() { __wpe.videoControl(this._layerIdx, 'stop'); }
    addEndedCallback(fn) {
      if (typeof fn !== 'function') return;
      if (!videoEndedCallbacks.has(this._layerIdx)) videoEndedCallbacks.set(this._layerIdx, []);
      videoEndedCallbacks.get(this._layerIdx).push({ fn, rec: cur });
    }
  }

  // --- Effects and their materials ---
  const effectCache = new Map();
  class IEffect {
    constructor(layerIdx, idx) { this._layerIdx = layerIdx; this._effect = idx; }
    get name() { return __wpe.getEffectProp(this._layerIdx, this._effect, 'name'); }
    set name(v) { __wpe.setEffectProp(this._layerIdx, this._effect, 'name', String(v)); }
    get visible() { return !!__wpe.getEffectProp(this._layerIdx, this._effect, 'visible'); }
    set visible(v) { __wpe.setEffectProp(this._layerIdx, this._effect, 'visible', !!v); }
    getMaterialCount() { return __wpe.getEffectProp(this._layerIdx, this._effect, 'passCount') || 0; }
    getMaterial(index) {
      return index >= 0 && index < this.getMaterialCount() ? getMaterialWrapper(this._layerIdx, this._effect, index | 0) : null;
    }
    setMaterialProperty(name, value) { __wpe.setEffectProp(this._layerIdx, this._effect, String(name), value); }
    getAnimation(name) { return findAnimation(this._layerIdx, this._effect, name); }
  }
  function getEffectWrapper(layerIdx, idx) {
    const key = layerIdx * 4096 + idx;
    let w = effectCache.get(key);
    if (!w) effectCache.set(key, w = new IEffect(layerIdx, idx));
    return w;
  }
  const materialCache = new Map();
  function getMaterialWrapper(layerIdx, effect, pass) {
    const key = (layerIdx * 4096 + effect) * 64 + pass;
    let w = materialCache.get(key);
    if (!w) {
      const own = { getAnimation(name) { return findAnimation(layerIdx, effect, name); } };
      w = new Proxy(own, {
        get(t, prop) {
          if (prop in t || typeof prop === 'symbol') return t[prop];
          return __wpe.getEffectProp(layerIdx, effect, prop);
        },
        set(t, prop, value) {
          if (typeof prop === 'symbol') return false;
          __wpe.setEffectProp(layerIdx, effect, prop, value);
          return true;
        }
      });
      materialCache.set(key, w);
    }
    return w;
  }

  // --- Layers ---
  const readers = {
    vec2: v => v ? new Vec2(v[0], v[1]) : v,
    vec3: v => v ? new Vec3(v[0], v[1], v[2]) : v,
    value: v => v
  };
  function defineProps(cls, kind, names) {
    const read = readers[kind];
    for (const name of names) {
      Object.defineProperty(cls.prototype, name, {
        get() { return read(__wpe.getLayerProp(this._idx, name)); },
        set(v) { __wpe.setLayerProp(this._idx, name, v); },
        configurable: true
      });
    }
  }
  const boneIndex = (layer, bone) => typeof bone === 'number' ? bone | 0 : __wpe.getBoneIndex(layer._idx, String(bone));

  class ILayer {
    constructor(idx) { this._idx = idx; }
    get id() { return String(__wpe.getLayerProp(this._idx, 'id')); }
    getAnimation(name) { return findAnimation(this._idx, -1, name); }
    getParent() {
      const p = __wpe.getLayerProp(this._idx, 'parentIndex');
      return p >= 0 ? getLayerWrapper(p) : null;
    }
    getChildren() { return __wpe.getChildIndices(this._idx).map(getLayerWrapper); }
    setParent(parent, a, b) {
      const hasAttachment = typeof a === 'string' || typeof a === 'number';
      const idx = parent === undefined || parent === null ? -1 : resolveLayer(parent);
      const attachment = hasAttachment && idx >= 0 ? __wpe.getAttachmentIndex(idx, String(a)) : -1;
      __wpe.setParent(this._idx, idx, attachment, !!(hasAttachment ? b : a));
    }
    getTransformMatrix() { return new Mat4(__wpe.getLayerProp(this._idx, 'transformMatrix')); }
    getAttachmentIndex(name) { return __wpe.getAttachmentIndex(this._idx, String(name)); }
    getAttachmentMatrix(attachment) {
      return new Mat4(__wpe.getAttachmentMatrix(this._idx, __wpe.getAttachmentIndex(this._idx, String(attachment))));
    }
    getAttachmentOrigin(attachment) { return this.getAttachmentMatrix(attachment).translation(); }
    getAttachmentAngles(attachment) { return this.getAttachmentMatrix(attachment).extractEuler(); }
    rotateObjectSpace(angles) { __wpe.rotateObjectSpace(this._idx, angles.x, angles.y, angles.z); }
  }
  defineProps(ILayer, 'vec3', ['origin', 'scale', 'angles']);
  defineProps(ILayer, 'vec2', ['parallaxDepth']);
  Object.defineProperty(ILayer.prototype, 'name', {
    get() { return __wpe.getLayerProp(this._idx, 'name'); },
    set(v) { slotsByName.clear(); __wpe.setLayerProp(this._idx, 'name', String(v)); }
  });
  defineProps(ILayer, 'value', ['visible', 'solid', 'disablepropagation', 'sortorder']);

  class IEffectLayer extends ILayer {
    getEffectCount() { return __wpe.getLayerProp(this._idx, 'effectCount'); }
    getEffect(effect) {
      const idx = typeof effect === 'number' ? effect | 0 : __wpe.findEffect(this._idx, String(effect));
      return idx >= 0 && idx < this.getEffectCount() ? getEffectWrapper(this._idx, idx) : null;
    }
  }
  defineProps(IEffectLayer, 'vec3', ['color']);
  defineProps(IEffectLayer, 'vec2', ['size']);
  defineProps(IEffectLayer, 'value', ['alpha', 'brightness', 'perspective', 'copybackground']);

  class IImageLayer extends IEffectLayer {
    getTextureAnimation() {
      if (!__wpe.getLayerProp(this._idx, 'hasTextureAnimation')) return null;
      return this._texAnim || (this._texAnim = new ITextureAnimation(this._idx));
    }
    getVideoTexture() {
      if (!__wpe.getLayerProp(this._idx, 'hasVideo')) return null;
      return this._video || (this._video = new IVideoTexture(this._idx));
    }
    getAnimationLayerCount() { return __wpe.getLayerProp(this._idx, 'animLayerCount'); }
    getAnimationLayer(layer) {
      const idx = typeof layer === 'number' ? layer | 0 : __wpe.findAnimLayer(this._idx, String(layer));
      return idx >= 0 && idx < this.getAnimationLayerCount() ? getAnimLayerWrapper(this._idx, idx) : null;
    }
    createAnimationLayer(animation, config) { return addAnimationLayer(this, animation, config, false); }
    playSingleAnimation(animation, config) { return addAnimationLayer(this, animation, config, true); }
    destroyAnimationLayer(layer) {
      const target = layer instanceof IAnimationLayer ? layer : this.getAnimationLayer(layer);
      return !!target && __wpe.destroyAnimLayer(this._idx, target._animIdx);
    }
    getBoneCount() { return __wpe.getLayerProp(this._idx, 'boneCount'); }
    getBoneIndex(name) { return __wpe.getBoneIndex(this._idx, String(name)); }
    getBoneParentIndex(bone) { return __wpe.getBoneParentIndex(this._idx, boneIndex(this, bone)); }
    getBoneTransform(bone) { return new Mat4(__wpe.getBoneTransform(this._idx, boneIndex(this, bone))); }
    getLocalBoneTransform(bone) {
      const parent = this.getBoneParentIndex(bone);
      const world = this.getBoneTransform(bone);
      const base = parent >= 0 ? this.getBoneTransform(parent) : this.getTransformMatrix();
      return base.inverse().multiply(world);
    }
    getLocalBoneOrigin(bone) { return this.getLocalBoneTransform(bone).translation(); }
    getLocalBoneAngles(bone) { return this.getLocalBoneTransform(bone).extractEuler().multiply(Math.PI / 180); }
  }
  defineProps(IImageLayer, 'value', ['alignment']);
  function addAnimationLayer(layer, animation, config, once) {
    const options = Object.assign({}, typeof animation === 'object' ? animation : { animation }, config);
    const idx = __wpe.createAnimLayer(layer._idx, String(options.animation || options.name || ''), once);
    if (idx < 0) return null;
    const w = getAnimLayerWrapper(layer._idx, idx);
    for (const name of ['name', 'rate', 'blend', 'additive', 'visible']) if (options[name] !== undefined) w[name] = options[name];
    return w;
  }

  class ITextLayer extends IEffectLayer {}
  defineProps(ITextLayer, 'vec3', ['backgroundcolor']);
  defineProps(ITextLayer, 'vec2', ['padding', 'spacing']);
  defineProps(ITextLayer, 'value', [
    'text', 'font', 'pointsize', 'horizontalalign', 'verticalalign', 'anchor', 'limitrows', 'maxrows', 'limitwidth',
    'maxwidth', 'limituseellipsis', 'opaquebackground', 'backgroundbrightness', 'blockalign', 'depthtest'
  ]);

  class IParticleSystemInstance {
    constructor(idx) { this._idx = idx; }
    getAnimation(name) { return findAnimation(this._idx, -1, name); }
  }
  for (const name of ['alpha', 'size', 'count', 'speed', 'lifetime', 'rate', 'brightness', 'colorn']) {
    Object.defineProperty(IParticleSystemInstance.prototype, name, {
      get() { return __wpe.getParticleProp(this._idx, name); },
      set(v) { __wpe.setParticleProp(this._idx, name, v); }
    });
  }
  class IParticleSystem extends ILayer {
    constructor(idx) { super(idx); this.instance = new IParticleSystemInstance(idx); }
    play() { __wpe.setLayerProp(this._idx, 'playback', 'play'); }
    pause() { __wpe.setLayerProp(this._idx, 'playback', 'pause'); }
    stop() { __wpe.setLayerProp(this._idx, 'playback', 'stop'); }
    isPlaying() { return __wpe.getLayerProp(this._idx, 'playback') === 'play'; }
  }

  class ISoundLayer extends ILayer {
    play() { __wpe.setLayerProp(this._idx, 'playback', 'play'); }
    pause() { __wpe.setLayerProp(this._idx, 'playback', 'pause'); }
    stop() { __wpe.setLayerProp(this._idx, 'playback', 'stop'); }
    isPlaying() { return __wpe.getLayerProp(this._idx, 'playback') === 'play'; }
  }
  defineProps(ISoundLayer, 'value', ['volume', 'playbackmode', 'mintime', 'maxtime']);

  const layerClasses = { image: IImageLayer, text: ITextLayer, particle: IParticleSystem, sound: ISoundLayer };
  const layerCache = new Map();
  // scripts look layers up by name every frame, cleared whenever a name can resolve differently
  const slotsByName = new Map();
  function getLayerWrapper(idx) {
    let w = layerCache.get(idx);
    if (!w) {
      const kind = __wpe.getLayerProp(idx, 'kind');
      if (kind === undefined) return null;
      layerCache.set(idx, w = new (layerClasses[kind] || ILayer)(idx));
    }
    return w;
  }
  // Slot of a layer given as object, name, id string or scene index. -1 when nothing matches.
  function resolveLayer(layer) {
    if (layer instanceof ILayer) return layer._idx;
    if (typeof layer === 'number') {
      const slot = __wpe.layerAt(layer | 0);
      return slot >= 0 ? slot : __wpe.findLayerById(layer);
    }
    if (typeof layer !== 'string') return -1;
    let slot = slotsByName.get(layer);
    if (slot === undefined) {
      slot = __wpe.findLayer(layer);
      if (slot < 0) return __wpe.findLayerById(parseInt(layer));
      slotsByName.set(layer, slot);
    }
    return slot;
  }
  const layerOrNull = slot => slot >= 0 ? getLayerWrapper(slot) : null;

  // --- thisScene ---
  function plainConfig(value) {
    if (value instanceof ILayer) return plainConfig(thisScene.getInitialLayerConfig(value));
    if (value instanceof Vec2 || value instanceof Vec3 || value instanceof Vec4) return value.toString();
    if (Array.isArray(value)) return value.map(plainConfig);
    if (value === null || typeof value !== 'object') return value;
    const out = {};
    for (const k in value) if (typeof value[k] !== 'function') out[k] = plainConfig(value[k]);
    return out;
  }
  const thisScene = globalThis.thisScene = {
    getAnimation(name) {
      for (const slot of __wpe.layerOrder()) {
        const found = __wpe.findTimeline(slot, -2, String(name));
        if (found >= 0) return getTimelineWrapper(slot, found);
      }
      return null;
    },
    getLayer(layer) { return layerOrNull(resolveLayer(layer)); },
    getLayerByID(id) { return layerOrNull(__wpe.findLayerById(parseInt(id))); },
    getLayerCount() { return __wpe.layerOrder().length; },
    enumerateLayers() { return __wpe.layerOrder().map(getLayerWrapper); },
    getLayerIndex(layer) {
      const slot = resolveLayer(layer);
      return slot >= 0 ? __wpe.layerOrder().indexOf(slot) : -1;
    },
    sortLayer(layer, index) {
      const slot = resolveLayer(layer);
      return slot >= 0 && __wpe.sortLayer(slot, index | 0);
    },
    createLayer(configuration, index) {
      let config = plainConfig(configuration);
      if (config === undefined) config = { image: 'models/util/solidlayer.json' };
      if (typeof config === 'string') {
        const kind = /(^|\/)particles\//.test(config) ? 'particle' : /\.(mp3|ogg|wav|flac)$/i.test(config) ? 'sound' : 'image';
        config = { [kind]: config };
      }
      const slot = __wpe.createLayer(JSON.stringify(config), cur ? cur.workshopId : '');
      if (slot < 0) return null;
      if (index === 'before' || index === 'after') {
        if (!cur || !cur.layer) { this.destroyLayer(getLayerWrapper(slot)); return null; }
        index = this.getLayerIndex(cur.layer) + (index === 'after' ? 1 : 0);
      }
      if (index !== undefined) __wpe.sortLayer(slot, index | 0);
      return getLayerWrapper(slot);
    },
    destroyLayer(layer) {
      const slot = resolveLayer(layer);
      slotsByName.clear();
      return slot >= 0 && __wpe.destroyLayer(slot);
    },
    getInitialLayerConfig(layer) {
      const slot = resolveLayer(layer);
      return slot >= 0 ? JSON.parse(__wpe.getInitialConfig(slot)) : null;
    },
    getCameraTransforms() {
      const t = new CameraTransforms();
      t.eye = readers.vec3(__wpe.getSceneProp('eye'));
      t.center = readers.vec3(__wpe.getSceneProp('center'));
      t.up = readers.vec3(__wpe.getSceneProp('up'));
      t.zoom = __wpe.getSceneProp('zoom');
      return t;
    },
    setCameraTransforms(t) {
      for (const name of ['eye', 'center', 'up', 'zoom']) if (t[name] !== undefined) __wpe.setSceneProp(name, t[name]);
      return true;
    }
  };
  for (const name of [
    'bloom', 'bloomstrength', 'bloomthreshold', 'clearenabled', 'clearcolor', 'camerashake', 'camerashakespeed',
    'camerashakeamplitude', 'camerashakeroughness', 'cameraparallax', 'cameraparallaxamount', 'cameraparallaxdelay',
    'cameraparallaxmouseinfluence', 'bloomtint', 'fov', 'nearz', 'farz', 'ambientcolor', 'skylightcolor'
  ]) {
    Object.defineProperty(thisScene, name, {
      get() {
        const v = __wpe.getSceneProp(name);
        return Array.isArray(v) ? readers.vec3(v) : v;
      },
      set(v) { __wpe.setSceneProp(name, v); }
    });
  }
  class CameraTransforms {}
  globalThis.CameraTransforms = CameraTransforms;

  // --- MediaPlaybackEvent fallback ---
  if (typeof globalThis.MediaPlaybackEvent === 'undefined') {
    globalThis.MediaPlaybackEvent = {
      PLAYBACK_STOPPED: 0,
      PLAYBACK_PLAYING: 1,
      PLAYBACK_PAUSED: 2
    };
  }

  // --- engine ---
  globalThis.engine = {
    AUDIO_RESOLUTION_16: 16,
    AUDIO_RESOLUTION_32: 32,
    AUDIO_RESOLUTION_64: 64,
    userProperties: {},
    get frametime() { return frame.frametime; },
    get runtime() { return frame.runtime; },
    get timeOfDay() { return frame.timeOfDay; },
    get canvasSize() { return new Vec2(frame.canvasW, frame.canvasH); },
    get screenResolution() { return new Vec2(frame.screenW, frame.screenH); },
    isRunningInEditor() { return false; },
    isDesktopDevice() { return true; },
    isMobileDevice() { return false; },
    isWallpaper() { return true; },
    isScreensaver() { return false; },
    isPortrait() { return frame.screenH > frame.screenW; },
    isLandscape() { return frame.screenW >= frame.screenH; },
    registerAudioBuffers,
    registerAsset(file) { return typeof file === 'string' ? file : null; },
    setTimeout: setTimeoutImpl,
    setInterval: setIntervalImpl,
    animate,
    isObjectValid(object) { return object instanceof ILayer ? __wpe.layerOrder().includes(object._idx) : !!object; },
    // shortcuts are bound to Windows programs, there is nothing to open here
    openUserShortcut() { return false; }
  };
  globalThis.setTimeout = setTimeoutImpl;
  globalThis.setInterval = setIntervalImpl;
  globalThis.clearTimeout = clearTimer;
  globalThis.clearInterval = clearTimer;

  // --- input ---
  globalThis.input = {
    get cursorWorldPosition() { return new Vec3(frame.cursorX, frame.cursorY, 0); },
    get cursorScreenPosition() { return new Vec2(frame.cursorScreenX * frame.screenW, frame.cursorScreenY * frame.screenH); },
    get cursorLeftDown() { return frame.cursorDown; }
  };

  // --- localStorage ---
  function pack(v) {
    const kind = v instanceof Vec4 ? 'v4' : v instanceof Vec3 ? 'v3' : v instanceof Vec2 ? 'v2' : null;
    return JSON.stringify(kind ? { __wpe_t: kind, v: v.toString() } : v);
  }
  function unpack(raw) {
    if (raw === null || raw === undefined) return undefined;
    const v = JSON.parse(raw);
    if (!v || !v.__wpe_t) return v;
    return v.__wpe_t === 'v4' ? new Vec4(v.v) : v.__wpe_t === 'v3' ? new Vec3(v.v) : new Vec2(v.v);
  }
  const storageKey = (key, location) => (location === 'global' ? 'global:' : 'screen:') + key;
  globalThis.localStorage = {
    LOCATION_GLOBAL: 'global',
    LOCATION_SCREEN: 'screen',
    get(key, location) { return unpack(__wpe.storageGet(storageKey(key, location))); },
    set(key, value, location) {
      if (value === undefined) __wpe.storageRemove(storageKey(key, location));
      else __wpe.storageSet(storageKey(key, location), pack(value));
    },
    delete(key, location) { return __wpe.storageRemove(storageKey(key, location)); },
    remove(key, location) { return __wpe.storageRemove(storageKey(key, location)); },
    clear(location) { return __wpe.storageClear(storageKey('', location)); }
  };

  // --- console ---
  function format(args) {
    return args.map(a => {
      if (typeof a === 'string') return a;
      if (a === null || typeof a !== 'object' || a instanceof Error || a.toString !== Object.prototype.toString) return String(a);
      try { return JSON.stringify(a); } catch (_) { return String(a); }
    }).join(' ');
  }
  globalThis.console = {
    log(...args) { __wpe.log(0, format(args)); },
    debug(...args) { __wpe.log(0, format(args)); },
    info(...args) { __wpe.log(1, format(args)); },
    warn(...args) { __wpe.log(2, format(args)); },
    error(...args) { __wpe.log(3, format(args)); }
  };

  if (!globalThis.shared || typeof globalThis.shared !== 'object') globalThis.shared = {};
})();
