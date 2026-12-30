/**
 * Speaks the subtitle line in Cantonese with the device's own speech engine.
 * No audio files for speech: the line changes with every card, so it has to be generated.
 * Background music looping lives in bgm.js and shares the same sound toggle.
 */
import { bgm } from './bgm.js';

const MUTE_KEY = 'poker_muted';
const synth = globalThis.speechSynthesis;
synth?.getVoices(); // starts loading the list, which is empty on first call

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
let lastLine = '';
let current = null; // the line being read; a stopped line is dropped, so it never counts as finished
let duckTimer = null;

/** Brings the music back to full level. */
function unduck() {
  clearTimeout(duckTimer);
  bgm.setDucked(false);
}

function silence() {
  current = null;
  synth?.cancel();
  unduck();
}

export const voice = {
  /** Called with true when a line starts, and false once it has been read to the end. */
  onSpeaking: null,
  get enabled() {
    return enabled;
  },
  /** Turning sound on reads the result on screen, if there is one. */
  setEnabled(value) {
    enabled = value;
    try {
      if (enabled) localStorage.removeItem(MUTE_KEY);
      else localStorage.setItem(MUTE_KEY, '1');
    } catch {
      // Storage unavailable: the choice lasts until the page closes
    }
    bgm.setEnabled(enabled);
    if (!enabled) silence();
    else if (lastLine) this.speak(lastLine);
    else this.unlock();
  },
  /** Call from a tap: iOS only allows later speech if one utterance started in a gesture. */
  unlock() {
    bgm.unlock();
    synth?.speak(new SpeechSynthesisUtterance(''));
  },
  speak(text) {
    lastLine = text;
    if (!enabled) return;
    const chosen = cantoneseVoice();
    if (!chosen) return; // never read Cantonese with a Mandarin or English voice
    silence();
    const line = new SpeechSynthesisUtterance(text);
    line.voice = chosen;
    line.lang = chosen.lang;
    line.pitch = 0.8;
    line.rate = 0.95;
    line.onend = () => {
      if (current !== line) return;
      current = null;
      unduck();
      this.onSpeaking?.(false);
    };
    line.onerror = () => {
      if (current === line) unduck();
    };
    current = line;
    bgm.setDucked(true);
    // Phones sometimes never report the end of a line; bring the music back anyway.
    duckTimer = setTimeout(unduck, Math.max(4000, text.length * 350));
    this.onSpeaking?.(true);
    synth.speak(line);
  },
  stop() {
    lastLine = '';
    silence();
  },
};
