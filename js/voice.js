/**
 * Plays the Cantonese card-reveal lines from the pre-generated audio sprite
 * (audio/voice-sprite.mp3 + audio/voice-sprite.json) via Web Audio API,
 * falling back to the device's speechSynthesis Hong Kong voice if unavailable.
 * Background music looping lives in bgm.js and shares the same sound toggle.
 */
import { bgm } from './bgm.js';

const MUTE_KEY = 'poker_muted';
const SPRITE_META_URL = './audio/voice-sprite.json';
const PHRASE_GAP_S = 0.015;
const ROW_GAP_S = 0.22;
const FADE_S = 0.008;

const synth = globalThis.speechSynthesis;
synth?.getVoices(); // starts loading the list, which is empty on first call

/**
 * Pure helper mapping top-3 detections to audio sprite clip phrases.
 * Example: [['p78', 'AS'], ['p20', '4S'], ['p5', '10S']] or [['none']].
 */
export function planVoiceClips(top3) {
  const shown = (top3 || []).slice(0, 3).filter((item) => item && Number(item.percent) > 0);
  if (shown.length === 0) return [['none']];
  return shown.map((item) => {
    const pct = Math.max(1, Math.min(100, Math.round(Number(item.percent))));
    return [`p${pct}`, `${item.rank}${item.suit}`];
  });
}

function cantoneseVoice() {
  const voices = (synth?.getVoices() || []).filter((v) => /^(zh[-_]HK|yue)/i.test(v.lang));
  // Prefer the male Hong Kong voices where the platform has one
  return voices.find((v) => /danny|wanlung|aasing/i.test(v.name)) || voices[0] || null;
}

let enabled = true;
try {
  enabled = localStorage.getItem(MUTE_KEY) === null;
} catch {
  // Storage unavailable: sound stays on
}

let audioCtx = null;
let spritePromise = null;
let spriteData = null; // { meta, buffer }
let activeSources = [];
let playId = 0;
let currentSynth = null; // the utterance being read; a stopped line is dropped, so it never counts as finished
let duckTimer = null;
let lastPlayback = null; // { top3, fallbackText } | { text }

/** Brings the music back to full level. */
function unduck() {
  clearTimeout(duckTimer);
  duckTimer = null;
  bgm.setDucked(false);
}

function ensureAudioContext() {
  if (audioCtx) return audioCtx;
  const Ctx = globalThis.AudioContext || globalThis.webkitAudioContext;
  if (!Ctx) return null;
  try {
    audioCtx = new Ctx();
  } catch {
    audioCtx = null;
  }
  return audioCtx;
}

function stopActiveNodes() {
  for (const src of activeSources) {
    try {
      src.onended = null;
      src.stop();
    } catch {
      // Already stopped or not started
    }
    try {
      src.disconnect();
    } catch {
      // Ignore disconnect errors
    }
  }
  activeSources = [];
}

function silence() {
  playId++;
  currentSynth = null;
  stopActiveNodes();
  synth?.cancel();
  unduck();
}

function loadSprite() {
  if (spriteData) return Promise.resolve(spriteData);
  if (spritePromise) return spritePromise;
  if (typeof globalThis.fetch !== 'function') return Promise.resolve(null);

  spritePromise = (async () => {
    try {
      const ctx = ensureAudioContext();
      if (!ctx) return null;
      const metaResp = await fetch(SPRITE_META_URL);
      if (!metaResp.ok) throw new Error(`sprite meta ${metaResp.status}`);
      const meta = await metaResp.json();
      const audioResp = await fetch(meta.src || './audio/voice-sprite.mp3');
      if (!audioResp.ok) throw new Error(`sprite audio ${audioResp.status}`);
      const arrayBuf = await audioResp.arrayBuffer();
      const buffer = await ctx.decodeAudioData(arrayBuf);
      spriteData = { meta, buffer };
      return spriteData;
    } catch {
      spritePromise = null; // allow retry on next attempt
      return null;
    }
  })();

  return spritePromise;
}

function speakWithSynth(text, myPlayId) {
  if (!synth || !text) return;
  const chosen = cantoneseVoice();
  if (!chosen) return; // never read Cantonese with a Mandarin or English voice
  const line = new SpeechSynthesisUtterance(text);
  line.voice = chosen;
  line.lang = chosen.lang;
  line.pitch = 0.8;
  line.rate = 0.95;
  line.onend = () => {
    if (currentSynth !== line || playId !== myPlayId) return;
    currentSynth = null;
    unduck();
    voice.onSpeaking?.(false);
  };
  line.onerror = () => {
    if (currentSynth !== line) return;
    currentSynth = null;
    unduck();
  };
  currentSynth = line;
  bgm.setDucked(true);
  // Phones sometimes never report the end of a line; bring the music back anyway.
  duckTimer = setTimeout(unduck, Math.max(4000, text.length * 350));
  voice.onSpeaking?.(true);
  synth.speak(line);
}

function schedulePhrases(ctx, data, phrases, myPlayId) {
  const { meta, buffer } = data;
  const clips = meta?.clips || {};
  const entries = [];

  for (let pi = 0; pi < phrases.length; pi++) {
    const phrase = phrases[pi];
    for (let ci = 0; ci < phrase.length; ci++) {
      const span = clips[phrase[ci]];
      if (!Array.isArray(span) || span.length < 2) return false;
      const [offset, duration] = span;
      if (!(duration > 0) || offset < 0 || offset + duration > buffer.duration + 0.05) return false;
      const safeDur = Math.min(duration, Math.max(0, buffer.duration - offset));
      if (safeDur <= 0.02) return false;
      const gapAfter = ci < phrase.length - 1 ? PHRASE_GAP_S : pi < phrases.length - 1 ? ROW_GAP_S : 0;
      entries.push({ offset, safeDur, gapAfter });
    }
  }

  if (entries.length === 0) return false;

  let t = ctx.currentTime + 0.03;
  const started = [];
  for (const { offset, safeDur, gapAfter } of entries) {
    const src = ctx.createBufferSource();
    src.buffer = buffer;

    const gain = ctx.createGain();
    const fade = Math.min(FADE_S, safeDur / 4);
    gain.gain.setValueAtTime(0, t);
    gain.gain.linearRampToValueAtTime(1, t + fade);
    gain.gain.setValueAtTime(1, Math.max(t + fade, t + safeDur - fade));
    gain.gain.linearRampToValueAtTime(0, t + safeDur);

    src.connect(gain);
    gain.connect(ctx.destination);
    src.start(t, offset, safeDur);
    started.push(src);

    t += safeDur + gapAfter;
  }

  activeSources = started;
  bgm.setDucked(true);
  // Phones sometimes never report the end of playback; bring the music back anyway.
  duckTimer = setTimeout(unduck, Math.max(4000, Math.ceil((t - ctx.currentTime) * 1000) + 1500));
  voice.onSpeaking?.(true);

  const last = started[started.length - 1];
  last.onended = () => {
    if (playId !== myPlayId) return;
    activeSources = [];
    unduck();
    voice.onSpeaking?.(false);
  };
  return true;
}

export const voice = {
  /** Called with true when a line starts, and false once it has been read to the end. */
  onSpeaking: null,
  get enabled() {
    return enabled;
  },
  /** Start fetching and decoding the audio sprite ahead of the first result. */
  preload() {
    loadSprite();
  },
  /** Turning sound on replays the result on screen, if there is one. */
  setEnabled(value) {
    enabled = value;
    try {
      if (enabled) localStorage.removeItem(MUTE_KEY);
      else localStorage.setItem(MUTE_KEY, '1');
    } catch {
      // Storage unavailable: the choice lasts until the page closes
    }
    bgm.setEnabled(enabled);
    if (!enabled) {
      silence();
    } else if (lastPlayback?.top3 !== undefined) {
      this.speakResult(lastPlayback.top3, lastPlayback.fallbackText);
    } else if (lastPlayback?.text) {
      this.speak(lastPlayback.text);
    } else {
      this.unlock();
    }
  },
  /** Call from a tap: iOS only allows later audio if unlocked inside a user gesture. */
  unlock() {
    bgm.unlock();
    const ctx = ensureAudioContext();
    if (ctx && ctx.state === 'suspended') {
      ctx.resume().catch(() => {});
    }
    this.preload();
    synth?.speak(new SpeechSynthesisUtterance(''));
  },
  /** Speak a card-reveal result via the custom audio sprite (fallback: speechSynthesis). */
  speakResult(top3, fallbackText = '') {
    lastPlayback = { top3, fallbackText };
    silence();
    if (!enabled) return;
    const myPlayId = playId;

    const phrases = planVoiceClips(top3);
    const ctx = ensureAudioContext();
    if (!ctx) {
      speakWithSynth(fallbackText, myPlayId);
      return;
    }
    if (ctx.state === 'suspended') {
      ctx.resume().catch(() => {});
    }

    loadSprite().then((data) => {
      if (myPlayId !== playId || !enabled) return;
      if (!data || !schedulePhrases(ctx, data, phrases, myPlayId)) {
        speakWithSynth(fallbackText, myPlayId);
      }
    });
  },
  /** Backward-compatible plain-text synthesis fallback. */
  speak(text) {
    lastPlayback = { text };
    silence();
    if (!enabled) return;
    speakWithSynth(text, playId);
  },
  stop() {
    lastPlayback = null;
    silence();
  },
};
