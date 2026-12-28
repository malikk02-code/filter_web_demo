/**
 * Demo HPF (High-Pass Filter) — Ideal vs Non-Ideal (Dari Nol)
 * Referensi rumus: MODUL I PSWD (ADC, DAC, Sinyal dan Sistem)
 *
 * - HPF Ideal (Brick-Wall, Non-Kausal): FFT/IFFT Radix-2 buatan sendiri
 *   |H_ideal(f)| = 0 untuk f < fc, 1 untuk f >= fc
 * - HPF Non-Ideal (Kausal, Rekursif): Persamaan Selisih RC Digital Orde-1..N
 *   Ts = 1/fs, RC = 1/(2*pi*fc), alpha = RC/(RC + Ts)
 *   y[n] = alpha * (y[n-1] + x[n] - x[n-1])
 */

const state = {
  viewMode: "both", // both | ideal | nonideal
  activeTab: "designer", // designer | time | freq | compare
  fc: 1000,
  order: 1,
  preset: "harmonic",
  sampleRate: 44100,
  audioBuffer: null,
  audioCtx: null,
  sourceNode: null,
  analyserNode: null,
  isPlaying: false,
  playMode: "ASLI", // ASLI | HPF IDEAL | HPF NON-IDEAL
  startTime: 0,
  duration: 12,
  animId: null,
  isDragging: false,
  freqs: [],
  origSpectrum: [],
  timeSamplesOrig: new Float32Array(512),
  timeSamplesIdeal: new Float32Array(512),
  timeSamplesNonIdeal: new Float32Array(512),
  liveTimeSamples: new Float32Array(512),
  // Cache hasil filter untuk pemutaran audio & tabel step-by-step
  cachedKey: "",
  cachedIdealBuf: null,
  cachedNonIdealBuf: null,
  metrics: null,
};

const canvas = document.getElementById("mainCanvas");
const ctx = canvas.getContext("2d");

const F_MIN = 20;
const F_MAX = 12000;
const DB_MIN = -80;
const DB_MAX = 10;

// ============================================================================
// BAGIAN 1: FFT / IFFT RADIX-2 DARI NOL (UNTUK HPF IDEAL BRICK-WALL)
// ============================================================================

function fftRadix2(re, im, inverse = false) {
  const n = re.length;
  // Bit-reversal permutation
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      let tmp = re[i]; re[i] = re[j]; re[j] = tmp;
      tmp = im[i]; im[i] = im[j]; im[j] = tmp;
    }
  }

  for (let len = 2; len <= n; len <<= 1) {
    const half = len >> 1;
    const ang = ((inverse ? 2 : -2) * Math.PI) / len;
    const wLenRe = Math.cos(ang);
    const wLenIm = Math.sin(ang);

    for (let i = 0; i < n; i += len) {
      let wRe = 1.0;
      let wIm = 0.0;
      for (let j = 0; j < half; j++) {
        const uRe = re[i + j];
        const uIm = im[i + j];
        const vRe = re[i + j + half] * wRe - im[i + j + half] * wIm;
        const vIm = re[i + j + half] * wIm + im[i + j + half] * wRe;

        re[i + j] = uRe + vRe;
        im[i + j] = uIm + vIm;
        re[i + j + half] = uRe - vRe;
        im[i + j + half] = uIm - vIm;

        const nextWRe = wRe * wLenRe - wIm * wLenIm;
        wIm = wRe * wLenIm + wIm * wLenRe;
        wRe = nextWRe;
      }
    }
  }

  if (inverse) {
    const invN = 1.0 / n;
    for (let i = 0; i < n; i++) {
      re[i] *= invN;
      im[i] *= invN;
    }
  }
}

/**
 * HPF IDEAL (BRICK-WALL, NON-KAUSAL):
 * STFT 50% overlap dengan jendela Hann (memenuhi COLA: w[n] + w[n+N/2] = 1).
 * Setiap bin frekuensi f < fc dinolkan tepat 0, f >= fc diloloskan tepat 1.
 */
function applyIdealHPF(input, fs, fc) {
  const nx = input.length;
  const nFft = 2048;
  const hop = nFft >> 1;
  const df = fs / nFft;

  const win = new Float32Array(nFft);
  for (let i = 0; i < nFft; i++) {
    win[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / nFft));
  }

  const mask = new Float32Array(nFft);
  for (let k = 0; k < nFft; k++) {
    const f = k <= nFft / 2 ? k * df : (nFft - k) * df;
    mask[k] = f >= fc ? 1.0 : 0.0;
  }

  const padded = new Float32Array(nx + nFft + hop);
  padded.set(input, hop);
  const out = new Float32Array(padded.length);

  const re = new Float64Array(nFft);
  const im = new Float64Array(nFft);

  for (let pos = 0; pos < nx + hop; pos += hop) {
    for (let i = 0; i < nFft; i++) {
      re[i] = padded[pos + i] * win[i];
      im[i] = 0.0;
    }
    fftRadix2(re, im, false);
    for (let k = 0; k < nFft; k++) {
      const m = mask[k];
      re[k] *= m;
      im[k] *= m;
    }
    fftRadix2(re, im, true);
    for (let i = 0; i < nFft; i++) {
      out[pos + i] += re[i];
    }
  }

  return out.subarray(hop, hop + nx);
}

/**
 * HPF NON-IDEAL (KAUSAL, REKURSIF — PERSAMAAN SELISIH MODUL 1):
 *   Ts = 1/fs, RC = 1/(2*pi*fc), alpha = RC / (RC + Ts)
 *   y[n] = alpha * (y[n-1] + x[n] - x[n-1])
 * Diulang `order` kali secara kaskade untuk orde-n.
 */
function applyNonIdealHPF(input, fs, fc, order) {
  const ts = 1.0 / fs;
  const rc = 1.0 / (2.0 * Math.PI * Math.max(1, fc));
  const alpha = rc / (rc + ts);

  let cur = input;
  const stages = Math.max(1, order);
  for (let s = 0; s < stages; s++) {
    const y = new Float32Array(cur.length);
    let yPrev = 0.0;
    let xPrev = 0.0;
    for (let n = 0; n < cur.length; n++) {
      const xn = cur[n];
      const yn = alpha * (yPrev + xn - xPrev);
      y[n] = yn;
      yPrev = yn;
      xPrev = xn;
    }
    cur = y;
  }
  return { output: cur, ts, rc, alpha };
}

// ============================================================================
// BAGIAN 2: RESPONS FREKUENSI TEORETIS (IDEAL vs NON-IDEAL)
// ============================================================================

function initFreqGrid() {
  const N = 360;
  state.freqs = [];
  for (let i = 0; i < N; i++) {
    const t = i / (N - 1);
    state.freqs.push(F_MIN * Math.pow(F_MAX / F_MIN, t));
  }
}

function computeIdealHpfDb(f) {
  return f >= state.fc ? 0.0 : DB_MIN;
}

function computeNonIdealHpfDb(f) {
  // |H(z)| untuk kaskade orde-n HPF RC Digital (tepat sesuai persamaan selisih)
  const fs = state.sampleRate || 44100;
  const ts = 1.0 / fs;
  const rc = 1.0 / (2.0 * Math.PI * Math.max(1, state.fc));
  const alpha = rc / (rc + ts);
  const omega = (2.0 * Math.PI * f) / fs;
  const cosW = Math.cos(omega);
  const sinW = Math.sin(omega);

  // H(z) = alpha * (1 - z^-1) / (1 - alpha * z^-1)
  const numRe = alpha * (1.0 - cosW);
  const numIm = alpha * sinW;
  const denRe = 1.0 - alpha * cosW;
  const denIm = alpha * sinW;

  const mag1 = Math.hypot(numRe, numIm) / Math.max(1e-12, Math.hypot(denRe, denIm));
  const mag = Math.pow(mag1, Math.max(1, state.order));
  const db = 20.0 * Math.log10(Math.max(mag, 1e-6));
  return Math.max(DB_MIN, Math.min(DB_MAX, db));
}

// ============================================================================
// BAGIAN 3: SUMBER AUDIO & ANALISIS
// ============================================================================

function createBuiltInBuffer(audioCtx, presetType) {
  const sr = audioCtx.sampleRate;
  const len = sr * 12;
  const buffer = audioCtx.createBuffer(1, len, sr);
  const data = buffer.getChannelData(0);

  for (let i = 0; i < len; i++) {
    const t = i / sr;
    if (presetType === "harmonic") {
      // Sinyal multi-frekuensi sesuai konsep Modul 1 Pers. (1.18) + hal. 31
      const env = 0.7 + 0.3 * Math.sin(2 * Math.PI * 1.5 * t);
      const sig =
        0.38 * Math.sin(2 * Math.PI * 150 * t) +
        0.28 * Math.sin(2 * Math.PI * 800 * t) +
        0.22 * Math.sin(2 * Math.PI * 2200 * t) +
        0.16 * Math.sin(2 * Math.PI * 3400 * t) +
        0.04 * (Math.random() * 2 - 1);
      data[i] = sig * env * 0.8;
    } else {
      const cycle = t % 4;
      const fInst = 60 * Math.pow(8000 / 60, cycle / 4);
      const chirp = 0.45 * Math.sin(2 * Math.PI * fInst * cycle * 0.5);
      const noise = 0.14 * (Math.random() * 2 - 1);
      data[i] = (chirp + noise) * 0.75;
    }
  }
  return buffer;
}

function getMonoSamples() {
  if (!state.audioBuffer) {
    // Fallback sinyal sintetis 8 kHz (2 detik) sebelum AudioContext diaktifkan user
    const fs = 8000;
    const len = fs * 2;
    const x = new Float32Array(len);
    for (let n = 0; n < len; n++) {
      const t = n / fs;
      x[n] =
        0.38 * Math.sin(2 * Math.PI * 150 * t) +
        0.28 * Math.sin(2 * Math.PI * 800 * t) +
        0.22 * Math.sin(2 * Math.PI * 2200 * t) +
        0.16 * Math.sin(2 * Math.PI * 3400 * t);
    }
    return { samples: x, fs };
  }

  const sr = state.audioBuffer.sampleRate;
  const ch0 = state.audioBuffer.getChannelData(0);
  if (state.audioBuffer.numberOfChannels === 1) {
    return { samples: ch0, fs: sr };
  }
  const ch1 = state.audioBuffer.getChannelData(1);
  const mono = new Float32Array(ch0.length);
  for (let i = 0; i < ch0.length; i++) {
    mono[i] = 0.5 * (ch0[i] + ch1[i]);
  }
  return { samples: mono, fs: sr };
}

function recomputeAnalysisAndFilters() {
  const { samples, fs } = getMonoSamples();
  state.sampleRate = fs;

  // Ambil segmen 8192 sampel untuk analisis metrik, spektrum, dan tabel step-by-step secara cepat
  const segLen = Math.min(samples.length, 8192);
  const startOffset = Math.min(Math.floor(fs * 0.25), Math.max(0, samples.length - segLen));
  const seg = samples.subarray(startOffset, startOffset + segLen);

  const yIdealSeg = applyIdealHPF(seg, fs, state.fc);
  const nonRes = applyNonIdealHPF(seg, fs, state.fc, state.order);
  const yNonSeg = nonRes.output;

  // Simpan potongan 512 sampel untuk tampilan Domain Waktu statis
  const nTime = Math.min(512, segLen);
  state.timeSamplesOrig = new Float32Array(512);
  state.timeSamplesIdeal = new Float32Array(512);
  state.timeSamplesNonIdeal = new Float32Array(512);
  for (let i = 0; i < nTime; i++) {
    state.timeSamplesOrig[i] = seg[i];
    state.timeSamplesIdeal[i] = yIdealSeg[i];
    state.timeSamplesNonIdeal[i] = yNonSeg[i];
  }

  // Hitung spektrum FFT (N = 2048) dari segmen
  const nFft = 2048;
  const calcSpectrum = (arr) => {
    const re = new Float64Array(nFft);
    const im = new Float64Array(nFft);
    const m = Math.min(arr.length, nFft);
    for (let i = 0; i < m; i++) {
      const w = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (m - 1)));
      re[i] = arr[i] * w;
    }
    fftRadix2(re, im, false);
    const mags = new Float64Array(nFft / 2 + 1);
    for (let k = 0; k <= nFft / 2; k++) {
      mags[k] = Math.hypot(re[k], im[k]) / (nFft * 0.5);
    }
    return mags;
  };

  const spOrig = calcSpectrum(seg);
  const spIdeal = calcSpectrum(yIdealSeg);
  const spNon = calcSpectrum(yNonSeg);
  const df = fs / nFft;

  // Petakan spektrum asli ke grid frekuensi logaritmik untuk plot
  state.origSpectrum = state.freqs.map((f) => {
    const k = Math.min(spOrig.length - 1, Math.max(0, Math.round(f / df)));
    const db = 20 * Math.log10(Math.max(spOrig[k], 1e-5)) - 4;
    return Math.max(DB_MIN + 2, Math.min(-4, db));
  });

  // Hitung metrik energi < fc (teredam) dan >= fc (diloloskan)
  let eLowIn = 0, eLowId = 0, eLowNon = 0;
  let eHighIn = 0, eHighId = 0, eHighNon = 0;
  for (let k = 1; k < spOrig.length; k++) {
    const f = k * df;
    const pIn = spOrig[k] * spOrig[k];
    const pId = spIdeal[k] * spIdeal[k];
    const pNon = spNon[k] * spNon[k];
    if (f < state.fc) {
      eLowIn += pIn;
      eLowId += pId;
      eLowNon += pNon;
    } else {
      eHighIn += pIn;
      eHighId += pId;
      eHighNon += pNon;
    }
  }

  const rms = (arr) => {
    let s = 0;
    for (let i = 0; i < arr.length; i++) s += arr[i] * arr[i];
    return Math.sqrt(s / Math.max(1, arr.length));
  };

  // Cari 10 sampel aktif pertama untuk tabel step-by-step
  let sIdx = 0;
  for (let i = 0; i < seg.length; i++) {
    if (Math.abs(seg[i]) >= 0.05) {
      sIdx = i;
      break;
    }
  }
  const rows = [];
  for (let i = sIdx; i < Math.min(sIdx + 10, seg.length); i++) {
    rows.push({
      n: startOffset + i,
      x: seg[i],
      xPrev: i > 0 ? seg[i - 1] : 0.0,
      yNonPrev: i > 0 ? yNonSeg[i - 1] : 0.0,
      yNon: yNonSeg[i],
      yIdeal: yIdealSeg[i],
    });
  }

  state.metrics = {
    fs,
    nyquist: fs / 2,
    ts: nonRes.ts,
    rc: nonRes.rc,
    alpha: nonRes.alpha,
    rmsOrig: rms(seg),
    rmsIdeal: rms(yIdealSeg),
    rmsNonIdeal: rms(yNonSeg),
    idealStopRedam: eLowIn > 1e-18 ? (1 - eLowId / eLowIn) * 100 : 0,
    idealPassLolos: eHighIn > 1e-18 ? (eHighId / eHighIn) * 100 : 0,
    nonIdealStopRedam: eLowIn > 1e-18 ? (1 - eLowNon / eLowIn) * 100 : 0,
    nonIdealPassLolos: eHighIn > 1e-18 ? (eHighNon / eHighIn) * 100 : 0,
    rows,
  };

  // Invalidasi cache buffer pemutaran audio jika parameter berubah
  state.cachedKey = "";
  updateMetricsUI();
}

function updateMetricsUI() {
  const m = state.metrics;
  if (!m) return;

  document.getElementById("qmFsFc").textContent = `${m.fs} Hz / ${Math.round(state.fc)} Hz`;
  document.getElementById("qmNyquist").textContent = `Nyquist (fs/2) = ${Math.round(m.nyquist)} Hz`;
  document.getElementById("qmAlpha").textContent = `alpha = ${m.alpha.toFixed(5)}`;
  document.getElementById("qmRc").textContent = `RC = ${m.rc.toFixed(6)} s | Ts = ${m.ts.toFixed(6)} s`;

  document.getElementById("qmOrd").textContent = String(state.order);
  document.getElementById("qmIdealRedam").textContent = `Redam < fc: ${m.idealStopRedam.toFixed(2)}%`;
  document.getElementById("qmIdealLolos").textContent = `Lolos >= fc: ${m.idealPassLolos.toFixed(2)}%`;
  document.getElementById("qmNonIdealRedam").textContent = `Redam < fc: ${m.nonIdealStopRedam.toFixed(2)}%`;
  document.getElementById("qmNonIdealLolos").textContent = `Lolos >= fc: ${m.nonIdealPassLolos.toFixed(2)}%`;

  document.getElementById("cmpRollOff").textContent = `Landai (-${6 * state.order} dB/oktaf, orde-${state.order})`;
  document.getElementById("cmpIdealStop").textContent = `Teredam ${m.idealStopRedam.toFixed(2)}%`;
  document.getElementById("cmpNonIdealStop").textContent = `Teredam ${m.nonIdealStopRedam.toFixed(2)}%`;
  document.getElementById("cmpIdealPass").textContent = `Diloloskan ${m.idealPassLolos.toFixed(2)}%`;
  document.getElementById("cmpNonIdealPass").textContent = `Diloloskan ${m.nonIdealPassLolos.toFixed(2)}%`;
  document.getElementById("cmpIdealRms").textContent = `${m.rmsIdeal.toFixed(5)} (Asli: ${m.rmsOrig.toFixed(5)})`;
  document.getElementById("cmpNonIdealRms").textContent = `${m.rmsNonIdeal.toFixed(5)} (Asli: ${m.rmsOrig.toFixed(5)})`;

  const tbody = document.getElementById("stepTableBody");
  tbody.innerHTML = m.rows
    .map(
      (r) => `<tr>
        <td>${r.n}</td>
        <td>${r.x >= 0 ? "+" : ""}${r.x.toFixed(5)}</td>
        <td>${r.xPrev >= 0 ? "+" : ""}${r.xPrev.toFixed(5)}</td>
        <td>${r.yNonPrev >= 0 ? "+" : ""}${r.yNonPrev.toFixed(5)}</td>
        <td class="col-nonideal">${r.yNon >= 0 ? "+" : ""}${r.yNon.toFixed(5)}</td>
        <td class="col-ideal">${r.yIdeal >= 0 ? "+" : ""}${r.yIdeal.toFixed(5)}</td>
      </tr>`
    )
    .join("");
}

// ============================================================================
// BAGIAN 4: PEMUTARAN AUDIO (ASLI / HPF IDEAL / HPF NON-IDEAL)
// ============================================================================

function ensureAudioContext() {
  if (!state.audioCtx) {
    const AudioContextClass = window.AudioContext || window.webkitAudioContext;
    state.audioCtx = new AudioContextClass();
  }
  if (state.audioCtx.state === "suspended") {
    state.audioCtx.resume();
  }
}

function buildFilteredAudioBuffer(mode) {
  const key = `${mode}|${Math.round(state.fc)}|${state.order}|${state.audioBuffer.length}`;
  if (mode === "ideal" && state.cachedKey.startsWith("ideal|" + Math.round(state.fc) + "|") && state.cachedIdealBuf) {
    return state.cachedIdealBuf;
  }
  if (mode === "nonideal" && state.cachedKey === key && state.cachedNonIdealBuf) {
    return state.cachedNonIdealBuf;
  }

  const { samples, fs } = getMonoSamples();
  const outSamples =
    mode === "ideal"
      ? applyIdealHPF(samples, fs, state.fc)
      : applyNonIdealHPF(samples, fs, state.fc, state.order).output;

  const buf = state.audioCtx.createBuffer(1, outSamples.length, fs);
  buf.getChannelData(0).set(outSamples);

  if (mode === "ideal") {
    state.cachedIdealBuf = buf;
    state.cachedKey = `ideal|${Math.round(state.fc)}|${state.audioBuffer.length}`;
  } else {
    state.cachedNonIdealBuf = buf;
    state.cachedKey = key;
  }
  return buf;
}

function stopAudio() {
  if (state.sourceNode) {
    try {
      state.sourceNode.stop();
      state.sourceNode.disconnect();
    } catch (_) {}
    state.sourceNode = null;
  }
  state.isPlaying = false;
  if (state.animId) {
    cancelAnimationFrame(state.animId);
    state.animId = null;
  }
  document.getElementById("progressBar").style.width = "0%";
  document.getElementById("currentTime").textContent = "0:00";
}

function playAudio(mode) {
  ensureAudioContext();
  stopAudio();

  if (!state.audioBuffer) {
    state.audioBuffer = createBuiltInBuffer(state.audioCtx, state.preset);
    recomputeAnalysisAndFilters();
  }

  let bufferToPlay = state.audioBuffer;
  let label = "ASLI";
  if (mode === "ideal") {
    bufferToPlay = buildFilteredAudioBuffer("ideal");
    label = "HPF IDEAL";
  } else if (mode === "nonideal") {
    bufferToPlay = buildFilteredAudioBuffer("nonideal");
    label = "HPF NON-IDEAL";
  }

  const src = state.audioCtx.createBufferSource();
  src.buffer = bufferToPlay;
  src.loop = true;

  const analyser = state.audioCtx.createAnalyser();
  analyser.fftSize = 1024;
  src.connect(analyser);
  analyser.connect(state.audioCtx.destination);

  src.start();
  state.sourceNode = src;
  state.analyserNode = analyser;
  state.isPlaying = true;
  state.playMode = label;
  state.startTime = state.audioCtx.currentTime;
  state.duration = bufferToPlay.duration;

  document.getElementById("modeLabel").textContent = label;
  document.getElementById("durationTime").textContent = formatTime(state.duration);
  updatePlaybackLoop();
}

function formatTime(sec) {
  const s = Math.floor(sec % 60);
  const m = Math.floor(sec / 60);
  return `${m}:${s < 10 ? "0" : ""}${s}`;
}

function updatePlaybackLoop() {
  if (!state.isPlaying) return;
  const elapsed = (state.audioCtx.currentTime - state.startTime) % state.duration;
  document.getElementById("progressBar").style.width = `${(elapsed / state.duration) * 100}%`;
  document.getElementById("currentTime").textContent = formatTime(elapsed);

  if (state.analyserNode && state.activeTab === "time") {
    const liveBuf = new Float32Array(state.liveTimeSamples.length);
    state.analyserNode.getFloatTimeDomainData(liveBuf);
    state.liveTimeSamples = liveBuf;
    drawChart();
  }
  state.animId = requestAnimationFrame(updatePlaybackLoop);
}

// ============================================================================
// BAGIAN 5: GRAFIK CANVAS (IDEAL vs NON-IDEAL HPF)
// ============================================================================

function freqToX(f, plot) {
  const ratio = Math.log10(f / F_MIN) / Math.log10(F_MAX / F_MIN);
  return plot.left + ratio * plot.width;
}

function xToFreq(x, plot) {
  const clamped = Math.max(plot.left, Math.min(plot.left + plot.width, x));
  const ratio = (clamped - plot.left) / plot.width;
  return F_MIN * Math.pow(F_MAX / F_MIN, ratio);
}

function dbToY(db, plot) {
  const ratio = (db - DB_MIN) / (DB_MAX - DB_MIN);
  return plot.top + plot.height - ratio * plot.height;
}

function getPlotRect(w, h) {
  return { left: 58, right: 24, top: 24, bottom: 42, width: w - 82, height: h - 66 };
}

function drawChart() {
  if (state.activeTab === "compare") return;
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return;

  if (canvas.width !== Math.floor(rect.width * dpr) || canvas.height !== Math.floor(rect.height * dpr)) {
    canvas.width = Math.floor(rect.width * dpr);
    canvas.height = Math.floor(rect.height * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, rect.width, rect.height);

  if (state.activeTab === "time") {
    drawTimeDomain(rect.width, rect.height);
  } else {
    drawFrequencyChart(rect.width, rect.height, state.activeTab === "designer");
  }
}

function drawFrequencyChart(w, h, showDesignerOverlay) {
  const plot = getPlotRect(w, h);
  const showIdeal = state.viewMode === "both" || state.viewMode === "ideal";
  const showNonIdeal = state.viewMode === "both" || state.viewMode === "nonideal";

  ctx.fillStyle = "#fafbfc";
  ctx.fillRect(plot.left, plot.top, plot.width, plot.height);

  // Arsiran passband HPF (f >= fc)
  if (showDesignerOverlay) {
    const xFc = freqToX(state.fc, plot);
    ctx.fillStyle = "rgba(21, 128, 61, 0.08)";
    ctx.fillRect(xFc, plot.top, plot.left + plot.width - xFc, plot.height);
  }

  // Grid horizontal (dB)
  ctx.font = "11px system-ui, sans-serif";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  [0, -3, -20, -40, -60, -80].forEach((db) => {
    const y = dbToY(db, plot);
    ctx.strokeStyle = db === -3 ? "#cbd5e1" : "#e2e8f0";
    ctx.lineWidth = 1;
    ctx.save();
    if (db === -3) ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(plot.left, y);
    ctx.lineTo(plot.left + plot.width, y);
    ctx.stroke();
    ctx.restore();

    if (db !== -3) {
      ctx.fillStyle = "#64748b";
      ctx.fillText(`${db} dB`, plot.left - 8, y);
    } else {
      ctx.fillStyle = "#94a3b8";
      ctx.fillText("-3 dB", plot.left - 8, y);
    }
  });

  // Grid vertikal (Frekuensi logaritmik)
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  [50, 100, 200, 500, 1000, 2000, 5000, 10000].forEach((f) => {
    const x = freqToX(f, plot);
    ctx.strokeStyle = "#e2e8f0";
    ctx.beginPath();
    ctx.moveTo(x, plot.top);
    ctx.lineTo(x, plot.top + plot.height);
    ctx.stroke();
    ctx.fillStyle = "#64748b";
    ctx.fillText(f >= 1000 ? `${f / 1000}k` : `${f}`, x, plot.top + plot.height + 8);
  });

  ctx.fillStyle = "#475569";
  ctx.fillText("Frekuensi (Hz)", plot.left + plot.width / 2, plot.top + plot.height + 25);
  ctx.save();
  ctx.translate(15, plot.top + plot.height / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText("Magnitudo (dB)", 0, 0);
  ctx.restore();

  // Kurva 1: Spektrum Asli (Biru)
  ctx.strokeStyle = "#1d4ed8";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  state.freqs.forEach((f, i) => {
    const x = freqToX(f, plot);
    const y = dbToY(state.origSpectrum[i], plot);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  // Kurva 2: Spektrum Terfilter HPF Non-Ideal (Hijau)
  if (showNonIdeal) {
    ctx.strokeStyle = "#15803d";
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    state.freqs.forEach((f, i) => {
      const hDb = computeNonIdealHpfDb(f);
      const outDb = Math.max(DB_MIN, state.origSpectrum[i] + hDb);
      const x = freqToX(f, plot);
      const y = dbToY(outDb, plot);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  }

  // Kurva 3: Spektrum Terfilter HPF Ideal (Merah)
  if (showIdeal) {
    ctx.strokeStyle = "#dc2626";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    state.freqs.forEach((f, i) => {
      const hDb = computeIdealHpfDb(f);
      const outDb = Math.max(DB_MIN, state.origSpectrum[i] + hDb);
      const x = freqToX(f, plot);
      const y = dbToY(outDb, plot);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  }

  // Kurva 4: Respon Filter HPF Non-Ideal |H(f)| (Ungu)
  if (showNonIdeal) {
    ctx.strokeStyle = "#7e22ce";
    ctx.lineWidth = 2.3;
    ctx.beginPath();
    state.freqs.forEach((f, i) => {
      const x = freqToX(f, plot);
      const y = dbToY(computeNonIdealHpfDb(f), plot);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  }

  // Kurva 5: Respon Filter HPF Ideal |H_ideal(f)| (Oranye Brick-Wall)
  if (showIdeal) {
    const xFc = freqToX(state.fc, plot);
    const yZero = dbToY(0, plot);
    const yMin = dbToY(DB_MIN, plot);

    ctx.save();
    ctx.strokeStyle = "#ea580c";
    ctx.lineWidth = 2.4;
    ctx.setLineDash([7, 4]);
    ctx.beginPath();
    ctx.moveTo(plot.left, yMin);
    ctx.lineTo(xFc, yMin);
    ctx.lineTo(xFc, yZero);
    ctx.lineTo(plot.left + plot.width, yZero);
    ctx.stroke();
    ctx.restore();
  }

  // Pegangan Geser (Draggable Handle) pada fc
  if (showDesignerOverlay) {
    const xFc = freqToX(state.fc, plot);
    const yHandle = plot.top + plot.height * 0.42;

    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = "#475569";
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(xFc, plot.top);
    ctx.lineTo(xFc, plot.top + plot.height);
    ctx.stroke();
    ctx.restore();

    ctx.fillStyle = "#0f172a";
    ctx.beginPath();
    ctx.arc(xFc, yHandle, 8, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = "#ffffff";
    ctx.beginPath();
    ctx.arc(xFc, yHandle, 3, 0, Math.PI * 2);
    ctx.fill();

    const fcText = state.fc >= 1000 ? `${(state.fc / 1000).toFixed(2)}k Hz` : `${Math.round(state.fc)} Hz`;
    ctx.fillStyle = "#0f172a";
    ctx.font = "bold 11px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(`fc = ${fcText}`, xFc, yHandle - 18);
  }

  ctx.strokeStyle = "#94a3b8";
  ctx.lineWidth = 1;
  ctx.strokeRect(plot.left, plot.top, plot.width, plot.height);
}

function drawTimeDomain(w, h) {
  const plot = getPlotRect(w, h);
  ctx.fillStyle = "#fafbfc";
  ctx.fillRect(plot.left, plot.top, plot.width, plot.height);

  const midY = plot.top + plot.height / 2;
  ctx.strokeStyle = "#cbd5e1";
  ctx.beginPath();
  ctx.moveTo(plot.left, midY);
  ctx.lineTo(plot.left + plot.width, midY);
  ctx.stroke();

  const drawWave = (arr, color, lw) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = lw;
    ctx.beginPath();
    const len = arr.length;
    for (let i = 0; i < len; i++) {
      const x = plot.left + (i / (len - 1)) * plot.width;
      const y = midY - Math.max(-1, Math.min(1, arr[i])) * (plot.height * 0.42);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  };

  if (state.isPlaying) {
    const color =
      state.playMode === "HPF IDEAL" ? "#ea580c" : state.playMode === "HPF NON-IDEAL" ? "#15803d" : "#1d4ed8";
    drawWave(state.liveTimeSamples, color, 2.0);
  } else {
    drawWave(state.timeSamplesOrig, "rgba(29, 78, 216, 0.45)", 1.3);
    if (state.viewMode === "both" || state.viewMode === "ideal") {
      drawWave(state.timeSamplesIdeal, "#ea580c", 1.7);
    }
    if (state.viewMode === "both" || state.viewMode === "nonideal") {
      drawWave(state.timeSamplesNonIdeal, "#15803d", 1.7);
    }
  }

  ctx.strokeStyle = "#94a3b8";
  ctx.strokeRect(plot.left, plot.top, plot.width, plot.height);

  ctx.fillStyle = "#475569";
  ctx.font = "11px system-ui, sans-serif";
  ctx.textAlign = "center";
  const label = state.isPlaying
    ? `Gelombang Real-Time — Mode Aktif: ${state.playMode}`
    : "Perbandingan Gelombang Domain Waktu: Asli (Biru) vs HPF Ideal (Oranye) vs HPF Non-Ideal (Hijau)";
  ctx.fillText(label, plot.left + plot.width / 2, plot.top + plot.height + 22);
}

// ============================================================================
// BAGIAN 6: SINKRONISASI UI & EVENT
// ============================================================================

function syncControls() {
  const badges = {
    both: "HPF: Ideal vs Non-Ideal",
    ideal: "HPF Ideal (Brick-Wall)",
    nonideal: "HPF Non-Ideal (Kausal)",
  };
  document.getElementById("filterBadge").textContent = badges[state.viewMode];

  document.getElementById("fcNumber").value = Math.round(state.fc);
  document.getElementById("fcSlider").value = Math.round(state.fc);
  document.getElementById("orderNumber").value = state.order;
  document.getElementById("orderSlider").value = state.order;
  document.getElementById("rolloffHint").textContent =
    `Roll-off Non-Ideal: -${6 * state.order} dB/oktaf (Kaskade ${state.order}x HPF RC Orde-1)`;

  document.getElementById("orderGroup").style.opacity = state.viewMode === "ideal" ? "0.45" : "1";

  recomputeAnalysisAndFilters();
  drawChart();
}

async function loadAssetWav() {
  stopAudio();
  ensureAudioContext();
  const statusEl = document.getElementById("audioFileName");
  statusEl.textContent = "Memuat assets/billie-jean-...wav...";
  try {
    const res = await fetch("assets/billie-jean-michael-jackson-lyrics_4nUvIRKY.wav");
    if (!res.ok) throw new Error("HTTP " + res.status);
    const arrBuf = await res.arrayBuffer();
    state.audioBuffer = await state.audioCtx.decodeAudioData(arrBuf);
    statusEl.textContent = "File aktif: billie-jean-...wav";
    recomputeAnalysisAndFilters();
    drawChart();
  } catch (_) {
    statusEl.textContent = "Gagal memuat WAV via file:// — gunakan Upload Audio atau jalankan lewat server lokal.";
    state.preset = "harmonic";
    state.audioBuffer = createBuiltInBuffer(state.audioCtx, "harmonic");
    recomputeAnalysisAndFilters();
    drawChart();
  }
}

function bindEvents() {
  // Pilih mode tampilan: Bandingkan / Ideal / Non-Ideal
  document.querySelectorAll(".pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".pill").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.viewMode = btn.dataset.view;
      syncControls();
    });
  });

  // Tab workspace
  document.querySelectorAll(".tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
      tab.classList.add("active");
      state.activeTab = tab.dataset.tab;

      const isCompare = state.activeTab === "compare";
      document.getElementById("chartCard").classList.toggle("hidden", isCompare);
      document.getElementById("compareCard").classList.toggle("hidden", !isCompare);

      const instr = document.getElementById("chartInstruction");
      if (state.activeTab === "designer") {
        instr.innerHTML = "Geser titik/garis f<sub>c</sub> pada grafik untuk membandingkan respon HPF Ideal vs Non-Ideal secara langsung.";
      } else if (state.activeTab === "time") {
        instr.textContent = "Domain Waktu: tekan Asli, Ideal, atau Non-Ideal untuk melihat dan mendengar perbedaannya.";
      } else if (state.activeTab === "freq") {
        instr.textContent = "Domain Frekuensi: perbandingan spektrum asli dengan output HPF Ideal (brick-wall) dan Non-Ideal (kausal).";
      }
      drawChart();
    });
  });

  // Preset audio
  document.querySelectorAll(".preset-item").forEach((item) => {
    item.addEventListener("click", () => {
      document.querySelectorAll(".preset-item").forEach((i) => i.classList.remove("active"));
      item.classList.add("active");
      state.preset = item.dataset.preset;
      if (state.preset === "asset") {
        loadAssetWav();
        return;
      }
      stopAudio();
      ensureAudioContext();
      state.audioBuffer = createBuiltInBuffer(state.audioCtx, state.preset);
      document.getElementById("audioFileName").textContent =
        state.preset === "harmonic" ? "Menggunakan sinyal bawaan (Multi-Frekuensi)" : "Menggunakan sinyal bawaan (Chirp & Noise)";
      recomputeAnalysisAndFilters();
      drawChart();
    });
  });

  // Upload audio
  document.getElementById("audioUpload").addEventListener("change", async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    stopAudio();
    ensureAudioContext();
    const arrayBuf = await file.arrayBuffer();
    state.audioBuffer = await state.audioCtx.decodeAudioData(arrayBuf);
    document.querySelectorAll(".preset-item").forEach((i) => i.classList.remove("active"));
    document.getElementById("audioFileName").textContent = `File aktif: ${file.name}`;
    recomputeAnalysisAndFilters();
    drawChart();
  });

  // Tombol transport
  document.getElementById("btnPlayOriginal").addEventListener("click", () => playAudio("orig"));
  document.getElementById("btnPlayIdeal").addEventListener("click", () => playAudio("ideal"));
  document.getElementById("btnPlayNonIdeal").addEventListener("click", () => playAudio("nonideal"));
  document.getElementById("btnStop").addEventListener("click", stopAudio);

  // Slider & input fc
  const updateFc = (val) => {
    state.fc = Math.max(F_MIN, Math.min(F_MAX, Number(val) || 1000));
    syncControls();
    if (state.isPlaying && state.playMode !== "ASLI") {
      playAudio(state.playMode === "HPF IDEAL" ? "ideal" : "nonideal");
    }
  };
  document.getElementById("fcSlider").addEventListener("input", (e) => updateFc(e.target.value));
  document.getElementById("fcNumber").addEventListener("change", (e) => updateFc(e.target.value));

  // Slider & input order Non-Ideal
  const updateOrder = (val) => {
    state.order = Math.max(1, Math.min(8, Math.round(Number(val) || 1)));
    syncControls();
    if (state.isPlaying && state.playMode === "HPF NON-IDEAL") {
      playAudio("nonideal");
    }
  };
  document.getElementById("orderSlider").addEventListener("input", (e) => updateOrder(e.target.value));
  document.getElementById("orderNumber").addEventListener("change", (e) => updateOrder(e.target.value));

  // Drag garis fc langsung pada grafik
  const handlePointer = (clientX) => {
    const rect = canvas.getBoundingClientRect();
    const plot = getPlotRect(rect.width, rect.height);
    state.fc = Math.round(xToFreq(clientX - rect.left, plot));
    syncControls();
  };

  canvas.addEventListener("pointerdown", (e) => {
    if (state.activeTab !== "designer") return;
    state.isDragging = true;
    canvas.classList.add("dragging");
    handlePointer(e.clientX);
  });

  window.addEventListener("pointermove", (e) => {
    if (!state.isDragging) return;
    handlePointer(e.clientX);
  });

  window.addEventListener("pointerup", () => {
    if (!state.isDragging) return;
    state.isDragging = false;
    canvas.classList.remove("dragging");
    if (state.isPlaying && state.playMode !== "ASLI") {
      playAudio(state.playMode === "HPF IDEAL" ? "ideal" : "nonideal");
    }
  });

  window.addEventListener("resize", drawChart);
}

// Mulai aplikasi
initFreqGrid();
bindEvents();
syncControls();
