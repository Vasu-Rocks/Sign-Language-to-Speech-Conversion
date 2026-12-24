// Turns a stream of per-frame guesses into text. No DOM, so it can be unit tested.

export const HOLD_MS = 900;      // hold a sign this long to type it
export const DROPOUT_MS = 250;   // ignore tracking gaps shorter than this
export const SPACE_MS = 1500;    // hands away this long adds a space
export const MIN_CONFIDENCE = 0.6;

/** Reports a sign once it has been held steadily. */
export class HoldDetector {
  constructor() { this.reset(); }

  reset() {
    this.sign = null;
    this.since = 0;
    this.lastSeen = 0;
    this.fired = false;
  }

  /** guess: {sign, confidence} or null. Returns {sign, progress, typed}. */
  update(guess, now) {
    const sign = guess && guess.confidence >= MIN_CONFIDENCE ? guess.sign : null;
    if (sign !== this.sign) {
      // Keep the current sign through brief flickers.
      if (this.sign && now - this.lastSeen < DROPOUT_MS) {
        return { sign: this.sign, progress: this.progress(now), typed: null };
      }
      this.sign = sign;
      this.since = now;
      this.fired = false;
    }
    this.lastSeen = now;
    if (!sign) return { sign: null, progress: 0, typed: null };
    const progress = this.progress(now);
    const typed = progress >= 1 && !this.fired ? sign : null;
    if (typed) this.fired = true; // the same letter again needs a release first
    return { sign, progress, typed };
  }

  progress(now) {
    return this.fired ? 1 : Math.min(1, (now - this.since) / HOLD_MS);
  }
}

/** The text being written. */
export class Composer {
  constructor() {
    this.text = "";
    this.awaySince = null;
  }

  type(sign) { this.text += sign; }
  space() { if (this.text && !this.text.endsWith(" ")) this.text += " "; }
  backspace() { this.text = this.text.slice(0, -1); }
  clear() { this.text = ""; }
  lastWord() { return this.text.trim().split(/\s+/).pop() || ""; }

  /** Call every frame. Returns the finished word when a pause adds a space. */
  handsVisible(visible, now) {
    if (visible) { this.awaySince = null; return null; }
    this.awaySince ??= now;
    if (now - this.awaySince < SPACE_MS || !this.text || this.text.endsWith(" ")) return null;
    this.space();
    return this.lastWord();
  }
}

/** Speech engines may spell out capitals ("H-E-L-L-O"), so lower-case first. */
export const speakable = (text) => text.trim().toLowerCase();
