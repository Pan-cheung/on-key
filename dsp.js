// Shared by the page and the worker: pitch detection and note judging.
const HOP = 0.02;            // seconds between pitch frames
const RIGHT = 0.5;           // semitones: closer than this is the right note
const ZERO = 1.5;            // semitones: this far off earns nothing

const hzToMidi = hz => 69 + 12 * Math.log2(hz / 440);
const fold = d => ((((d + 6) % 12) + 12) % 12) - 6;   // another octave is not an error
const median = a => { const s = Float64Array.from(a).sort(); return s.length ? s[s.length >> 1] : 0; };

// Low-pass and keep every third sample. 48 kHz becomes 16 kHz.
function decimate3(x) {
  const h = [-0.012, -0.02, 0, 0.069, 0.166, 0.247, 0.1, 0.247, 0.166, 0.069, 0, -0.02, -0.012];
  h[6] = 0.28; const sum = h.reduce((a, b) => a + b);
  const n = Math.floor(x.length / 3), y = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    let v = 0; const c = i * 3;
    for (let k = 0; k < 13; k++) v += h[k] * (x[c + k - 6] || 0);
    y[i] = v / sum;
  }
  return y;
}

// YIN. Returns up to `max` candidates as [midi, badness], best lag first.
const yinD = new Float32Array(400);
function yin(x, at, sr, max) {
  const W = Math.round(sr * 0.04), lo = Math.floor(sr / 1000), hi = Math.min(398, Math.ceil(sr / 72));
  if (at < 0 || at + W + hi + 1 >= x.length) return [];
  let run = 0; yinD[0] = 1;
  for (let L = 1; L <= hi + 1; L++) {
    let s = 0;
    for (let i = at, e = at + W; i < e; i++) { const d = x[i] - x[i + L]; s += d * d; }
    run += s; yinD[L] = run > 0 ? s * L / run : 1;
  }
  const out = [];
  for (let L = lo; L <= hi; L++) {
    const b = yinD[L]; if (b > 0.5 || b > yinD[L - 1] || b >= yinD[L + 1]) continue;
    const a = yinD[L - 1], c = yinD[L + 1], q = a - 2 * b + c;
    out.push([hzToMidi(sr / (L + (q ? 0.5 * (a - c) / q : 0))), b + L / hi * 0.04]);
  }
  return out.sort((p, q) => p[1] - q[1]).slice(0, max);
}
function rms(x, a, n) { let s = 0; for (let i = a; i < a + n; i++) s += (x[i] || 0) ** 2; return Math.sqrt(s / n); }

// What was sung on one note. `S` holds times and pitches; `lag` is how late the microphone hears it.
function judge(note, S, lag, key) {
  const a = note.s + lag, b = note.e + lag; let l = 0, h = S.t.length;
  while (l < h) { const m = (l + h) >> 1; S.t[m] < a ? l = m + 1 : h = m; }
  const d = []; let sung = 0;
  for (let i = l; i < S.t.length && S.t[i] < b; i++) if (S.m[i]) {
    d.push(fold(S.m[i] - note.m - key)); sung += Math.min(0.06, i ? S.t[i] - S.t[i - 1] : 0.02);
  }
  const cover = Math.min(1, sung / ((note.e - note.s) * 0.5));
  if (d.length < 3 || cover < 0.3) return { ok: false, dev: null, credit: 0 };
  const dev = median(d), off = Math.abs(dev);
  return { ok: off <= RIGHT, dev, credit: cover * Math.max(0, 1 - Math.max(0, off - RIGHT) / (ZERO - RIGHT)) };
}

// Finds the delay between speaker and microphone from the singing itself.
function findLag(notes, S, key, old) {
  const cost = lag => {
    let sum = 0, n = 0, k = 0;
    for (let i = 0; i < S.t.length; i++) {
      if (!S.m[i]) continue; const t = S.t[i] - lag;
      while (k < notes.length && notes[k].e <= t) k++;
      if (k < notes.length && notes[k].s <= t) { sum += Math.min(2, Math.abs(fold(S.m[i] - notes[k].m - key))); n++; }
    }
    return n > 60 ? sum / n : 9;
  };
  let best = old, c = cost(old) * 0.97 - 0.005;
  for (let lag = 0; lag <= 0.4; lag += 0.02) { const v = cost(lag); if (v < c) { c = v; best = lag; } }
  return best;
}
