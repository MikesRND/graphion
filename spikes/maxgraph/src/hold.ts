// Autoscale that holds still.
//
// Fitting an axis to every frame makes it follow that frame's outermost noise
// sample, and the whole picture shakes at the update rate. A held range sits on
// round values, widens at once when the data passes it, and narrows only after
// the data has stayed clearly inside it for a whole window.

/** How long the data must stay smaller before the range narrows. A range narrows at most once per window. */
export const HOLD_MS = 2000;
// Room left around the data, as a fraction of its span. Narrowing asks for more
// room than fitting does, so a range that just narrowed is not widened again by
// the next ordinary frame.
const FIT_PAD = 0.04;
const NARROW_PAD = 0.12;

function niceStep(raw: number): number {
  const p = 10 ** Math.floor(Math.log10(raw));
  const m = raw / p;
  return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 5 ? 5 : 10) * p;
}

/** Round an extent outwards to a 1-2-5 grid of a twentieth to an eighth of its span. Symmetric input gives symmetric output. */
export function roundOut(lo: number, hi: number, pad = FIT_PAD): [number, number] {
  if (lo === hi) {
    const d = Math.abs(lo) * 0.1 || 1;
    return [lo - d, hi + d];
  }
  const span = hi - lo;
  const q = niceStep(span / 20);
  // -ceil(-x) rather than floor(x), so the two ends round by the same arithmetic.
  return [-Math.ceil((pad * span - lo) / q) * q, Math.ceil((hi + pad * span) / q) * q];
}

export interface Hold {
  /** Forget the held range: the next fit starts from that data alone. */
  reset(): void;
  /** The range to show for data spanning lo..hi, given what was shown before. */
  fit(lo: number, hi: number): [number, number];
}

export function makeHold(holdMs = HOLD_MS): Hold {
  let held: [number, number] | null = null; // the data extent the shown range covers
  let recent: [number, number] | null = null; // the data extent seen in the current window
  let windowEnd = 0;
  return {
    reset() {
      held = recent = null;
    },
    fit(lo, hi) {
      if (!Number.isFinite(lo) || !Number.isFinite(hi)) return held ? roundOut(held[0], held[1]) : [-1, 1];
      const now = performance.now();
      if (!held) {
        held = [lo, hi];
        recent = null;
        windowEnd = now + holdMs;
        return roundOut(lo, hi);
      }
      if (lo < held[0]) held[0] = lo;
      if (hi > held[1]) held[1] = hi;
      recent = recent ? [Math.min(recent[0], lo), Math.max(recent[1], hi)] : [lo, hi];
      if (now >= windowEnd) {
        const shown = roundOut(held[0], held[1]);
        const roomy = roundOut(recent[0], recent[1], NARROW_PAD);
        if (roomy[1] - roomy[0] < shown[1] - shown[0]) held = recent;
        recent = null;
        windowEnd = now + holdMs;
      }
      return roundOut(held[0], held[1]);
    },
  };
}
