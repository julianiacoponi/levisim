// The labs' frame rate: the frames the page draws in each second. The 3D view is drawn once per
// animation frame, so counting those frames counts its redraws, whichever lab it is.

/** Counts frames; tick(ms) returns the rate over the last `period` ms when one has passed, else null. */
export class FrameCounter {
  constructor(period = 1000) {
    this.period = period;
    this.start = null;
    this.last = null;
    this.frames = 0;
  }

  tick(ms) {
    // a long gap is a hidden tab or a sleeping computer, not a slow frame: start again
    if (this.last === null || ms - this.last > 5 * this.period || ms < this.last) {
      this.start = this.last = ms;
      this.frames = 0;
      return null;
    }
    this.last = ms;
    this.frames += 1;
    const elapsed = ms - this.start;
    if (elapsed < this.period) return null;
    const rate = Math.round((1000 * this.frames) / elapsed);
    this.start = ms;
    this.frames = 0;
    return rate;
  }
}

/** Calls `onRate(fps)` about once a second while the page is shown. */
export function startFpsMeter(onRate) {
  if (typeof window === 'undefined' || typeof window.requestAnimationFrame !== 'function') return;
  const counter = new FrameCounter();
  const frame = (ms) => {
    window.requestAnimationFrame(frame);
    const rate = counter.tick(ms);
    if (rate !== null) onRate(rate);
  };
  window.requestAnimationFrame(frame);
}
