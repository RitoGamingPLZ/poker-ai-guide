/**
 * Subtle retro 1990s casino CRT sound effects via Web Audio API.
 * Strictly OFF by default until the user toggles SOUND ON.
 */

let audioCtx = null;

function ensureContext() {
  if (typeof window === 'undefined') return null;
  const Ctx = window.AudioContext || window.webkitAudioContext;
  if (!Ctx) return null;
  if (!audioCtx) audioCtx = new Ctx();
  if (audioCtx.state === 'suspended') audioCtx.resume().catch(() => {});
  return audioCtx;
}

export function playBeep(freq = 880, durationMs = 55, gainLevel = 0.04) {
  const ctx = ensureContext();
  if (!ctx) return;
  const osc = ctx.createOscillator();
  const gain = ctx.createGain();
  osc.type = 'square';
  osc.frequency.value = freq;
  gain.gain.setValueAtTime(gainLevel, ctx.currentTime);
  gain.gain.exponentialRampToValueAtTime(0.0001, ctx.currentTime + durationMs / 1000);
  osc.connect(gain);
  gain.connect(ctx.destination);
  osc.start();
  osc.stop(ctx.currentTime + durationMs / 1000);
}

export function playAnalyzeSequence() {
  const notes = [660, 784, 880, 1046];
  notes.forEach((f, idx) => {
    setTimeout(() => playBeep(f, 45, 0.03), idx * 75);
  });
}

export function playLockTone() {
  playBeep(1174, 85, 0.035);
}
