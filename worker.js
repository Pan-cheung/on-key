// Everything slow: splitting the voice from the music, reading the melody, timing the lyrics, changing key.
importScripts('dsp.js');
const say = (p, text) => postMessage({ progress: p, text });

/* ---------- FFT, size 4096, in place ---------- */
const N = 4096, H = 1024, cosT = new Float32Array(N / 2), sinT = new Float32Array(N / 2), rev = new Uint16Array(N), win = new Float32Array(N);
for (let i = 0; i < N / 2; i++) { cosT[i] = Math.cos(2 * Math.PI * i / N); sinT[i] = Math.sin(2 * Math.PI * i / N); }
for (let i = 0; i < N; i++) { let r = 0; for (let b = 0; b < 12; b++) r |= ((i >> b) & 1) << (11 - b); rev[i] = r; win[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / N); }
function fft(re, im) {
  for (let i = 0; i < N; i++) { const j = rev[i]; if (j > i) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; } }
  for (let s = 2; s <= N; s <<= 1) {
    const h = s >> 1, st = N / s;
    for (let i = 0; i < N; i += s) for (let k = 0, w = 0; k < h; k++, w += st) {
      const a = i + k, b = a + h, c = cosT[w], d = sinT[w];
      const x = re[b] * c + im[b] * d, y = im[b] * c - re[b] * d;
      re[b] = re[a] - x; im[b] = im[a] - y; re[a] += x; im[a] += y;
    }
  }
}

/* ---------- voice and music ---------- */
let models, onnxCached = {};
const SAY = '下載緊分離人聲嘅工具（第一次要等，約 40MB，之後有快取）';
// Binary is a third smaller than the base64 text, so try it first and keep the text as a fallback.
async function grab(url, from, to) {
  const r = await fetch(url); if (!r.ok) throw new Error('model ' + r.status);
  const all = +r.headers.get('content-length') || 19681024, rd = r.body.getReader(), parts = []; let n = 0;
  for (;;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); n += value.length; say(from + (to - from) * Math.min(1, n / all), SAY); }
  if (parts.length === 1) return parts[0];
  const u = new Uint8Array(n); let p = 0; for (const c of parts) { u.set(c, p); p += c.length; } return u;
}
async function grab64(url, from, to) {
  const r = await fetch(url); if (!r.ok) throw new Error('model ' + r.status);
  const all = +r.headers.get('content-length') || 26241368, parts = []; let n = 0; const rd = r.body.getReader();
  for (;;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); n += value.length; say(from + (to - from) * Math.min(1, n / all), SAY); }
  // Older copies of this folder keep the model as base64 text.
  const A = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/', map = new Uint8Array(128); for (let i = 0; i < 64; i++) map[A.charCodeAt(i)] = i;
  const u = new Uint8Array(Math.ceil(n * 3 / 4)); let p = 0, acc = 0, bits = 0;
  for (let k = 0; k < parts.length; k++) { for (const c of parts[k]) { if (c === 61 || c < 43) continue; acc = (acc << 6 | map[c]) & 0xffffff; if ((bits += 6) >= 8) { bits -= 8; u[p++] = acc >> bits & 255; } } parts[k] = null; }
  return u.subarray(0, p);
}
// The model is ONNX protobuf: 08 07 12 07 "pytorch" ...
const onnx = b => b.length > 16 && b[0] === 8 && b[2] === 18;
async function load(name, from, to) {
  if (!onnxCached[name]) { let b = null;
    try { b = await grab(name + '.onnx', from, to); if (!onnx(b)) b = null; } catch (e) { say(from, '改用文字版模型'); }
    if (!b) b = await grab64(name + '.txt', from, to);
    if (!onnx(b)) throw new Error('bad model'); onnxCached[name] = b; }
  return onnxCached[name];
}
async function getModels() {
  if (models) return models;
  importScripts('ort.js');
  ort.env.wasm.numThreads = 1; ort.env.wasm.wasmPaths = new URL('.', self.location.href).href; ort.env.logLevel = 'error';
  const o = { executionProviders: ['wasm'], graphOptimizationLevel: 'all' };
  const v = await ort.InferenceSession.create(await load('vocals', 0, .08), o);
  say(.08, SAY);
  const m = await ort.InferenceSession.create(await load('music', .08, .16), o);
  return models = { v, m };
}
// Returns the voice in mono, and turns L and R into the music without it.
async function split(L, R) {
  const { v, m } = await getModels(), len = L.length, F = 512, B = 1024, pad = N - H;
  const frames = Math.ceil((len + pad) / H), chunks = Math.ceil(frames / F);
  const oL = new Float32Array(len), oR = new Float32Array(len), re = new Float32Array(N), im = new Float32Array(N);
  const X = new Float32Array(2 * F * B), specR = new Float32Array(F * N), specI = new Float32Array(F * N);
  for (let c = 0; c < chunks; c++) {
    say(.16 + .7 * c / chunks, '分開緊人聲同伴奏'); X.fill(0);
    const count = Math.min(F, frames - c * F);
    for (let f = 0; f < count; f++) {
      const at = (c * F + f) * H - pad;
      for (let i = 0; i < N; i++) { const p = at + i, w = win[i]; re[i] = (L[p] || 0) * w; im[i] = (R[p] || 0) * w; }
      fft(re, im); specR.set(re, f * N); specI.set(im, f * N);
      for (let k = 0; k < B; k++) {                       // left and right were packed as one complex signal
        const j = (N - k) % N, a = re[k], b = im[k], x = re[j], y = im[j];
        X[f * B + k] = Math.hypot(a + x, b - y) / 2; X[(F + f) * B + k] = Math.hypot(b + y, x - a) / 2;
      }
    }
    const t = () => ({ x: new ort.Tensor('float32', X, [2, 1, F, B]) });
    const V = (await v.run(t())).y.data, M = (await m.run(t())).y.data;
    for (let f = 0; f < count; f++) {
      re.set(specR.subarray(f * N, f * N + N)); im.set(specI.subarray(f * N, f * N + N));
      const mask = (ch, k) => { const q = (ch * F + f) * B + k, a = V[q] ** 2, b = M[q] ** 2; return (a + 5e-11) / (a + b + 1e-10); };
      let hl = 0, hr = 0; for (let k = 896; k < B; k++) { hl += mask(0, k); hr += mask(1, k); } hl /= 128; hr /= 128;
      for (let k = 0; k <= N / 2; k++) {
        const j = (N - k) % N, a = re[k], b = im[k], x = re[j], y = im[j], gl = k < B ? mask(0, k) : hl, gr = k < B ? mask(1, k) : hr;
        const lr = (a + x) / 2 * gl, li = (b - y) / 2 * gl, rr = (b + y) / 2 * gr, ri = (x - a) / 2 * gr;
        re[k] = lr - ri; im[k] = li + rr; re[j] = lr + ri; im[j] = rr - li;
      }
      for (let i = 0; i < N; i++) im[i] = -im[i];
      fft(re, im);
      const at = (c * F + f) * H - pad, g = 2 / 3 / N;
      for (let i = 0; i < N; i++) { const p = at + i; if (p >= 0 && p < len) { oL[p] += re[i] * win[i] * g; oR[p] -= im[i] * win[i] * g; } }
    }
  }
  for (let i = 0; i < len; i++) { L[i] -= oL[i]; R[i] -= oR[i]; oL[i] = (oL[i] + oR[i]) / 2; }
  return oL;
}

/* ---------- melody ---------- */
function melody(voice, rate) {
  const x = decimate3(voice), sr = rate / 3, step = sr * HOP, T = Math.floor(x.length / step), W = Math.round(sr * .04);
  const en = new Float32Array(T), hue = new Float32Array(T), dx = new Float32Array(x.length); for (let i = 1; i < x.length; i++) dx[i] = x[i] - x[i - 1];
  for (let t = 0; t < T; t++) { const a = Math.round(t * step); en[t] = rms(x, a, W); hue[t] = Math.log((rms(dx, a, W) + 1e-5) / (en[t] + 1e-5)); }   // hue is brightness: it moves when the vowel does
  const loud = Float32Array.from(en).sort()[Math.floor(T * .95)] || 1, gate = Math.max(.003, loud * .07);
  const K = 4, cand = [], back = new Int8Array(T * (K + 1)); let cost = [0], was = [];
  for (let t = 0; t < T; t++) {                          // best path through the candidates; index 0 is silence
    if (t % 500 === 0) say(.86 + .08 * t / T, '讀緊首歌嘅音階');
    const c = en[t] > gate ? yin(x, Math.round(t * step), sr, K) : [], next = [];
    for (let j = 0; j <= c.length; j++) {
      let b = 1e9, bi = 0;
      for (let i = 0; i < cost.length; i++) {
        const jump = i && j ? Math.min(.8, Math.abs(c[j - 1][0] - was[i - 1][0]) * .07) : i || j ? .15 : 0;
        if (cost[i] + jump < b) { b = cost[i] + jump; bi = i; }
      }
      next[j] = b + (j ? c[j - 1][1] : c.length ? .32 : .02); back[t * (K + 1) + j] = bi;
    }
    cand.push(c); cost = next; was = c;
  }
  const raw = new Float32Array(T); let j = cost.indexOf(Math.min(...cost));
  for (let t = T - 1; t >= 0; t--) { raw[t] = j ? cand[t][j - 1][0] : 0; j = back[t * (K + 1) + j]; }
  const midi = new Float32Array(T);
  for (let t = 0; t < T; t++) { if (!raw[t]) continue; const w = []; for (let k = -2; k <= 2; k++) if (raw[t + k]) w.push(raw[t + k]); midi[t] = median(w); }
  // Drop blips too short to be sung.
  for (let t = 0; t < T;) { if (!midi[t]) { t++; continue; } let e = t; while (e < T && midi[e]) e++; if (e - t < 4) midi.fill(0, t, e); t = e; }
  return { midi, en, hue };
}

/* ---------- lyrics ---------- */
const GAIN = 1.5, SPREAD = .3, PITCH = .3, DIP = 4, HUE = .5;
const HAN = /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}]/u;
const CREDIT = /^\s*(作?[詞词曲]|編曲|编曲|監製|监制|製作|制作|主唱|演唱|歌手|專輯|专辑|lyrics?|music|composed|written|produced|arranged)[^:：]{0,12}[:：]/i;
const syl = w => Math.max(1, (w.toLowerCase().replace(/e\b/, '').match(/[aeiouy]+/g) || []).length);
function parse(text) {
  const lines = [], off = /\[offset:\s*([-+]?\d+)\]/i.exec(text); const shift = off ? -off[1] / 1000 : 0;
  const sec = (m, s) => +m * 60 + +s.replace(':', '.');
  for (let row of text.split(/\r?\n/)) {
    const stamps = [...row.matchAll(/\[(\d+):(\d+(?:[.:]\d+)?)\]/g)].map(m => sec(m[1], m[2]) + shift);
    row = row.replace(/\[[^\]]*\]/g, '').replace(/<\d+:[\d.:]+>/g, '').trim();
    if (CREDIT.test(row) || (!row && !stamps.length)) continue;
    if (!stamps.length) lines.push({ text: row, at: null }); else for (const at of stamps) lines.push({ text: row, at });
  }
  const timed = lines.filter(l => l.at !== null).length > lines.length / 2;
  const use = timed ? lines.filter(l => l.at !== null).sort((a, b) => a.at - b.at) : lines;
  use.forEach((l, i) => { l.end = timed ? (use[i + 1] ? use[i + 1].at : 1e9) : null; });
  const out = use.filter(l => /[\p{L}\p{N}]/u.test(l.text));
  for (const l of out) {
    l.units = [];
    for (const m of l.text.matchAll(/[\p{L}\p{N}'’]+/gu)) {
      let w = ''; const flush = () => { if (w) l.units.push({ w, n: syl(w) }); w = ''; };
      for (const ch of m[0]) HAN.test(ch) ? (flush(), l.units.push({ w: ch, n: 1 })) : w += ch;
      flush();
    }
  }
  return { lines: out.filter(l => l.units.length), timed };
}
// Places every syllable on the melody at once, by dynamic programming over 20 ms frames.
function align(text, midi, en, hue) {
  const p = parse(text), T = midi.length, U = [];
  let lines = p.lines, timed = p.timed;
  // 時間標記同呢個版本對唔上（例如另一個前奏長度）就當淨文字，靠旋律自己對。
  if (timed && lines.length && lines[lines.length - 1].at > T * HOP - 2) timed = false;
  lines.forEach((l, li) => l.units.forEach((u, i) => U.push({ ...u, li, first: !i, last: i === l.units.length - 1 })));
  if (!U.length) return { units: [], lines: [], timed };
  const vc = new Int32Array(T + 1); for (let t = 0; t < T; t++) vc[t + 1] = vc[t] + (midi[t] ? 1 : 0);
  const total = U.reduce((a, u) => a + u.n, 0), clamp = v => Math.max(8, Math.min(32, v)), D = 130;
  const mean = clamp(vc[T] / total);
  // How much each frame looks like the start of a syllable: the pitch settles somewhere new, or the voice dips and returns.
  const on = new Float32Array(T).fill(-.8), raw = new Float32Array(T), side = (a, b) => { const w = []; for (let k = a; k <= b; k++) if (midi[k]) w.push(midi[k]); return w.length > 1 ? median(w) : 0; };
  for (let t = 2; t < T - 6; t++) {
    if (!midi[t] && !midi[t + 1] && !midi[t + 2]) continue;
    const p = side(t - 6, t - 1), q = side(t + 2, t + 7), before = Math.max(en[t - 2], en[t - 4] || 0, en[t - 5] || 0), low = Math.min(en[t - 1], en[t], en[t + 1]), after = Math.max(en[t + 2], en[t + 3], en[t + 4]);
    const tone = (a, b) => { const w = []; for (let k = a; k <= b; k++) if (midi[k]) w.push(hue[k]); return w.length > 1 ? median(w) : null; }, h0 = tone(t - 6, t - 2), h1 = tone(t + 2, t + 7);
    let v = p && q ? PITCH * Math.min(1, Math.max(0, Math.abs(p - q) - .35) / 1.2) : 0;
    if (h0 !== null && h1 !== null) v += HUE * Math.min(1, Math.max(0, Math.abs(h0 - h1) - .12) * 2);
    v += Math.min(1, Math.max(0, Math.log((Math.min(before, after) + 1e-5) / (low + 1e-5)) - .12) * DIP);
    if (!midi[t - 1] && !midi[t - 2]) v += 1.2; raw[t] = Math.min(2, v);
  }
  for (let t = 2; t < T - 6; t++) { if (!midi[t] && !midi[t + 1] && !midi[t + 2]) continue; let m = 0; for (let k = -3; k <= 3; k++) m = Math.max(m, raw[t + k] || 0); on[t] = raw[t] >= m ? m * GAIN : raw[t] * GAIN * .3; }
  const lo = new Int32Array(U.length), hi = new Int32Array(U.length).fill(T - 1), mu = new Float32Array(U.length).fill(mean);
  if (timed) lines.forEach((l, li) => {
    const a = Math.max(0, Math.min(T - 1, Math.round((l.at - .5) / HOP))), b = Math.max(a + 5, Math.min(T - 1, Math.round((l.end + .3) / HOP)));
    const m = clamp((vc[b] - vc[a]) / l.units.reduce((x, u) => x + u.n, 0));
    U.forEach((u, i) => { if (u.li === li) { lo[i] = a; hi[i] = b; mu[i] = m; if (u.first) hi[i] = Math.min(b, Math.round((l.at + .9) / HOP)); } });
  });
  const NEG = -1e9, prevAt = new Int32Array(U.length * T).fill(-1), endAt = new Int32Array(U.length * T); let S = new Float32Array(T).fill(NEG);
  for (let t = lo[0]; t <= hi[0]; t++) S[t] = on[t] * (1 + 1) - .06 * (timed ? 0 : vc[t]);
  const A = new Float32Array(T + 1), Ab = new Int32Array(T + 1);
  for (let u = 0; u < U.length; u++) {
    if (u % 40 === 0) say(.95 + .04 * u / U.length, '將歌詞對準每個音');
    A.fill(NEG); const m = mu[u] * U[u].n, cap = Math.min(D * 1.2, Math.max(30, m * 7)), pen = new Float32Array(D * 2);
    for (let d = 1; d < pen.length; d++) pen[d] = SPREAD * Math.log(d / m) ** 2;
    for (let t = lo[u]; t <= hi[u]; t++) { const s = S[t]; if (s < NEG / 2) continue;
      for (let d = 4; d <= cap && t + d <= T; d++) {
        const v = s - pen[d] - .05 * (d - vc[t + d] + vc[t]); if (v > A[t + d]) { A[t + d] = v; Ab[t + d] = t; }
      } }
    if (u === U.length - 1) {
      let b = NEG, e = T; for (let t = 1; t <= T; t++) { const v = A[t] - .06 * (timed ? 0 : vc[T] - vc[t]); if (v > b) { b = v; e = t; } }
      let i = u; const units = []; let t = Ab[e];
      if (b < NEG / 2) return { units: [], lines: [], timed, failed: true };
      for (; i >= 0; i--) { units.push({ w: U[i].w, li: U[i].li, s: t * HOP, e: e * HOP }); if (i) { e = endAt[(i - 1) * T + t]; t = prevAt[(i - 1) * T + t]; } }
      return { units: units.reverse(), lines: lines.map(l => l.text), timed };
    }
    const n = new Float32Array(T).fill(NEG);
    if (U[u].last) { let g = NEG, ge = 0;               // a rest is free between lines, but skipping singing is not
      for (let t = 1; t < T; t++) { g -= midi[t - 1] ? .06 : 0; if (A[t] > g) { g = A[t]; ge = t; }
        if (t >= lo[u + 1] && t <= hi[u + 1]) { n[t] = g + on[t] * 2; prevAt[u * T + t] = Ab[ge]; endAt[u * T + t] = ge; } }
    } else for (let t = Math.max(1, lo[u + 1]); t <= Math.min(T - 1, hi[u + 1]); t++) { n[t] = A[t] + on[t]; prevAt[u * T + t] = Ab[t]; endAt[u * T + t] = t; }
    S = n;
  }
}

/* ---------- bars ---------- */
function bars(midi, a, b) {
  const out = []; let run = [], last = -9;
  const close = () => { if (run.length) out.push(run); run = []; };
  for (let t = a; t < b; t++) {
    if (!midi[t]) { if (t - last > 6) close(); continue; }
    if (run.length > 3) {                                // move to a new bar once the pitch has settled elsewhere
      const c = median(run.slice(-12).map(k => midi[k])); let away = 0;
      for (let k = t; k < Math.min(b, t + 6); k++) if (midi[k] && Math.abs(midi[k] - c) > .65) away++;
      if (away >= 5) close();
    }
    run.push(t); last = t;
  }
  close();
  for (let i = 0; i < out.length; i++) if (out.length > 1 && out[i].length < 5) { const j = i ? i - 1 : 1; out[j] = out[j].concat(out[i]).sort((x, y) => x - y); out.splice(i, 1); i--; }
  return out.map(r => ({ s: r[0] * HOP, e: (r[r.length - 1] + 1) * HOP, m: median(r.map(k => midi[k])) }));
}
function makeNotes(midi, units) {
  const T = midi.length, notes = []; let at = 0; const f = s => Math.round(s / HOP);
  const loose = (a, b) => bars(midi, a, b).filter(n => n.e - n.s >= .14).forEach(n => notes.push({ ...n, u: -1, free: units.length > 0 }));
  units.forEach((u, i) => { loose(at, f(u.s)); bars(midi, f(u.s), f(u.e)).forEach((n, k) => notes.push({ ...n, u: i, w: k ? '' : u.w })); at = f(u.e); });
  loose(at, T); return notes;
}

/* ---------- key ---------- */
// Stretch time without changing pitch (WSOLA), then play it back faster or slower.
function shift(chs, semis) {
  const r = 2 ** (semis / 12), len = chs[0].length; if (!semis) return chs;
  const W = 3072, Hs = W / 2, Ha = Hs / r, Q = 420, out = Math.ceil(len * r) + W, env = new Float32Array(W);
  for (let i = 0; i < W; i++) env[i] = .5 - .5 * Math.cos(2 * Math.PI * i / W);
  const y = chs.map(() => new Float32Array(out)), mono = new Float32Array(len + 4 * W), ref = new Float32Array(Hs / 12 | 0), off = W;
  for (const c of chs) for (let i = 0; i < len; i++) mono[i + off] += c[i];
  let prev = 0;
  for (let k = 0; k * Hs + W < out; k++) {
    const aim = Math.round(k * Ha); let best = aim;
    if (k) { let bs = -1e9; const want = prev + Hs + off; for (let i = 0; i < ref.length; i++) ref[i] = mono[want + i * 12] || 0;
      const score = p => { let a = 0, e = 1e-6, j = p + off; if (j < 0 || j + Hs >= mono.length) return -1e9; for (let i = 0; i < ref.length; i++, j += 12) { const v = mono[j]; a += v * ref[i]; e += v * v; } return a / Math.sqrt(e); };
      for (let d = -Q; d <= Q; d += 6) { const s = score(aim + d); if (s > bs) { bs = s; best = aim + d; } }
      const c = best; for (let d = -5; d <= 5; d++) { const s = score(c + d); if (s > bs) { bs = s; best = c + d; } } }
    for (let c = 0; c < chs.length; c++) for (let i = 0; i < W; i++) y[c][k * Hs + i] += (chs[c][best + i] || 0) * env[i];
    prev = best; if (k % 200 === 0) say(k * Hs / out, '轉緊 Key');
  }
  return y.map(s => { const o = new Float32Array(len); for (let i = 0; i < len; i++) { const p = i * r, j = p | 0, f = p - j, a = s[j - 1] || 0, b = s[j] || 0, c = s[j + 1] || 0, d = s[j + 2] || 0;
    o[i] = b + .5 * f * (c - a + f * (2 * a - 5 * b + 4 * c - d + f * (3 * (b - c) + d - a))); } return o; });
}

onmessage = async ({ data: q }) => {
  try {
    if (q.do === 'split') {
      const voice = await split(q.L, q.R), { midi, en, hue } = melody(voice, q.rate);
      postMessage({ done: { L: q.L, R: q.R, voice, midi, en, hue } }, [q.L.buffer, q.R.buffer, voice.buffer, midi.buffer, en.buffer, hue.buffer]);
    } else if (q.do === 'lyrics') {
      const a = q.text.trim() ? align(q.text, q.midi, q.en, q.hue) : { units: [], lines: [] };
      postMessage({ done: { ...a, notes: makeNotes(q.midi, a.units) } });
    } else if (q.do === 'shift') { const o = shift(q.chs, q.semis); postMessage({ done: o }, o.map(c => c.buffer)); }
  } catch (e) { postMessage({ error: String(e && e.message || e) }); }
};
