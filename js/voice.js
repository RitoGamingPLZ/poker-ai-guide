/**
 * Speaks the subtitle line in Cantonese with the device's own speech engine.
 * No audio files: the line changes with every card, so it has to be generated.
 */
const synth = globalThis.speechSynthesis;
synth?.getVoices(); // starts loading the list, which is empty on first call

function cantoneseVoice() {
  const voices = (synth?.getVoices() || []).filter((v) => /^(zh[-_]HK|yue)/i.test(v.lang));
  // Prefer the male Hong Kong voices where the platform has one
  return voices.find((v) => /danny|wanlung|aasing/i.test(v.name)) || voices[0] || null;
}

export const voice = {
  /** Call from a tap: iOS only allows later speech if one utterance started in a gesture. */
  unlock() {
    synth?.speak(new SpeechSynthesisUtterance(''));
  },
  speak(text) {
    const chosen = cantoneseVoice();
    if (!chosen) return; // never read Cantonese with a Mandarin or English voice
    synth.cancel();
    const line = new SpeechSynthesisUtterance(text);
    line.voice = chosen;
    line.lang = chosen.lang;
    line.pitch = 0.8;
    line.rate = 0.95;
    synth.speak(line);
  },
  stop() {
    synth?.cancel();
  },
};
