/**
 * Gapless Web Audio background music loop.
 * Uses periodic guard padding baked into audio/bgm.mp3 so looping over
 * [BGM_LOOP_PAD, BGM_LOOP_PAD + BGM_LOOP_DURATION] stays click-free across browsers.
 */
export const BGM_SRC = './audio/bgm.mp3';
export const BGM_LOOP_PAD = 0.25;
export const BGM_LOOP_DURATION = 19.8;

// Player level only; the loudness of bgm.mp3 itself is TARGET_RMS_DB in scripts/build_bgm.py.
const BASE_GAIN = 0.333;
const DUCK_GAIN = BASE_GAIN / 2; // while the subtitle line is spoken
const FADE_IN_S = 0.35;
const FADE_OUT_S = 0.15;
const DUCK_RAMP_S = 0.2;
const SUSPEND_DELAY_MS = 170;

export function computeLoopBounds(bufferDuration, loopDuration = BGM_LOOP_DURATION, pad = BGM_LOOP_PAD) {
  if (bufferDuration >= pad + loopDuration) {
    return { loopStart: pad, loopEnd: pad + loopDuration };
  }
  return { loopStart: 0, loopEnd: Math.max(0, bufferDuration) };
}

const doc = globalThis.document;
const AudioCtx = globalThis.AudioContext || globalThis.webkitAudioContext;

let enabled = false;
let ducked = false;
let ctx = null;
let gainNode = null;
let source = null;
let bufferPromise = null;
let starting = false;
let suspendTimer = null;
let unlockBound = false;
let visibilityBound = false;

function targetGain() {
  return ducked ? DUCK_GAIN : BASE_GAIN;
}

function clearSuspendTimer() {
  if (suspendTimer) {
    clearTimeout(suspendTimer);
    suspendTimer = null;
  }
}

function rampGain(value, seconds) {
  if (!ctx || !gainNode) return;
  const now = ctx.currentTime;
  gainNode.gain.cancelScheduledValues(now);
  gainNode.gain.setValueAtTime(gainNode.gain.value, now);
  gainNode.gain.linearRampToValueAtTime(value, now + seconds);
}

function ensureContext() {
  if (ctx || !AudioCtx) return ctx;
  ctx = new AudioCtx();
  gainNode = ctx.createGain();
  gainNode.gain.value = 0;
  gainNode.connect(ctx.destination);
  return ctx;
}

function loadBuffer() {
  if (!bufferPromise) {
    const activeCtx = ensureContext();
    if (!activeCtx || !globalThis.fetch) return Promise.resolve(null);
    bufferPromise = fetch(BGM_SRC)
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.arrayBuffer();
      })
      .then((data) => activeCtx.decodeAudioData(data))
      .catch((err) => {
        bufferPromise = null; // allow retry on next gesture/toggle
        throw err;
      });
  }
  return bufferPromise;
}

// Mouse and keys unlock audio on press; touch only counts once the finger lifts.
const UNLOCK_EVENTS = ['pointerdown', 'pointerup', 'touchend', 'keydown'];

function onUnlockGesture(event) {
  if (event.target?.closest?.('#sound')) return;
  bgm.unlock();
}

function detachUnlockListeners() {
  if (!doc || !unlockBound) return;
  for (const type of UNLOCK_EVENTS) doc.removeEventListener(type, onUnlockGesture, true);
  unlockBound = false;
}

function attachUnlockListeners() {
  if (!doc || unlockBound) return;
  for (const type of UNLOCK_EVENTS) doc.addEventListener(type, onUnlockGesture, { capture: true, passive: true });
  unlockBound = true;
}

function onVisibilityChange() {
  if (!doc || !ctx) return;
  if (doc.hidden) {
    scheduleSuspend();
  } else if (enabled) {
    clearSuspendTimer();
    ctx.resume().catch(() => {});
    ensurePlaying();
    rampGain(targetGain(), FADE_IN_S);
  }
}

function ensureVisibilityListener() {
  if (!doc || visibilityBound) return;
  doc.addEventListener('visibilitychange', onVisibilityChange);
  visibilityBound = true;
}

function scheduleSuspend() {
  clearSuspendTimer();
  if (!ctx) return;
  rampGain(0, FADE_OUT_S);
  suspendTimer = setTimeout(() => {
    suspendTimer = null;
    if (ctx && (!enabled || doc?.hidden) && ctx.state === 'running') {
      ctx.suspend().catch(() => {});
    }
  }, SUSPEND_DELAY_MS);
}

async function ensurePlaying() {
  if (!enabled || doc?.hidden || !AudioCtx) return;
  const activeCtx = ensureContext();
  if (!activeCtx) return;
  if (activeCtx.state === 'running') detachUnlockListeners();
  if (source) {
    rampGain(targetGain(), FADE_IN_S);
    return;
  }
  if (starting) return;
  starting = true;
  try {
    const buffer = await loadBuffer();
    if (!buffer || source || !enabled || doc?.hidden || activeCtx !== ctx) return;
    const { loopStart, loopEnd } = computeLoopBounds(buffer.duration);
    const node = activeCtx.createBufferSource();
    node.buffer = buffer;
    node.loop = true;
    node.loopStart = loopStart;
    node.loopEnd = loopEnd;
    node.connect(gainNode);
    node.start(0, loopStart);
    source = node;
    if (activeCtx.state === 'running') {
      detachUnlockListeners();
      rampGain(targetGain(), FADE_IN_S);
    } else {
      attachUnlockListeners();
    }
  } catch {
    // Audio unavailable or fetch failed; retry on next gesture or toggle.
  } finally {
    starting = false;
  }
}

export const bgm = {
  setEnabled(value) {
    enabled = Boolean(value);
    if (!AudioCtx) return;
    ensureVisibilityListener();
    if (!enabled) {
      detachUnlockListeners();
      scheduleSuspend();
      return;
    }
    clearSuspendTimer();
    const activeCtx = ensureContext();
    if (activeCtx.state === 'running') {
      detachUnlockListeners();
      ensurePlaying();
      rampGain(targetGain(), FADE_IN_S);
    } else {
      attachUnlockListeners();
      activeCtx.resume().then(() => {
        if (enabled && !doc?.hidden) {
          detachUnlockListeners();
          rampGain(targetGain(), FADE_IN_S);
        }
      }).catch(() => {});
      ensurePlaying();
    }
  },
  unlock() {
    if (!enabled || !AudioCtx) return;
    ensureVisibilityListener();
    clearSuspendTimer();
    const activeCtx = ensureContext();
    if (activeCtx.state !== 'running') {
      activeCtx.resume().then(() => {
        if (enabled && !doc?.hidden) {
          detachUnlockListeners();
          rampGain(targetGain(), FADE_IN_S);
        }
      }).catch(() => {});
    } else {
      detachUnlockListeners();
    }
    ensurePlaying();
  },
  setDucked(value) {
    ducked = Boolean(value);
    if (ctx && source && enabled && !doc?.hidden) {
      rampGain(targetGain(), DUCK_RAMP_S);
    }
  },
};
