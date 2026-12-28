#!/usr/bin/env python3
"""
Web Interface untuk High-Pass Filter (HPF) — Ideal vs Non-Ideal (Single-File Python)
- Fokus HPF saja: membandingkan HPF Ideal (Brick-Wall, Non-Kausal) dan
  HPF Non-Ideal (Orde-1 RC Digital, Kausal — Persamaan Selisih Modul 1 PSWD).
- Berjalan OTOMATIS dengan library ilmiah (numpy/scipy/matplotlib/librosa) JIKA terpasang,
  atau langsung fallback ke 100% Python Standard Library (dari nol + grafik SVG 3-panel)
  tanpa perlu install apapun!

Cara menjalankan:
    python3 hpf_web.py
    python3 hpf_web.py --port 8000 --no-browser
"""

import argparse
import array
import contextlib
import io
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import uuid
import wave
import webbrowser
from collections import OrderedDict
from email.parser import BytesParser
from email.policy import default as email_default_policy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

# --- Deteksi Library Ilmiah Opsional ---
try:
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.signal import lfilter, freqz
    from scipy.io.wavfile import write as write_wav
    HAS_SCIPY_STACK = True
except ImportError:
    np = plt = lfilter = freqz = write_wav = None
    HAS_SCIPY_STACK = False

try:
    import librosa
except ImportError:
    librosa = None

AUDIO_EXTENSIONS = {".mp3", ".wav", ".ogg", ".flac", ".m4a", ".aac"}
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROCESS_LOCK = threading.Lock()
MEDIA_CACHE: "OrderedDict[str, dict]" = OrderedDict()
MAX_CACHE_RUNS = 5
LAST_SIGNAL_CACHE: dict = {}
TWO_PI = 2.0 * math.pi


# ==============================================================================
# ENGINE DSP DARI NOL (PURE PYTHON STDLIB — FALLBACK & REFERENSI MODUL 1)
# ==============================================================================

_FFT_CACHE = {}


def _get_fft_tables(n: int):
    if n in _FFT_CACHE:
        return _FFT_CACHE[n]
    bits = n.bit_length() - 1
    rev = [0] * n
    for i in range(n):
        rev[i] = (rev[i >> 1] >> 1) | ((i & 1) << (bits - 1))
    swaps = [(i, rev[i]) for i in range(n) if i < rev[i]]
    tw_fwd, tw_inv = [], []
    size = 2
    while size <= n:
        half = size >> 1
        step = -TWO_PI / size
        tw_fwd.append((size, half, [complex(math.cos(step * k), math.sin(step * k)) for k in range(half)]))
        tw_inv.append((size, half, [complex(math.cos(-step * k), math.sin(-step * k)) for k in range(half)]))
        size <<= 1
    _FFT_CACHE[n] = (swaps, tw_fwd, tw_inv)
    return _FFT_CACHE[n]


def _fft_radix2_inplace(a: list, inverse: bool = False):
    n = len(a)
    if n <= 1:
        return
    swaps, tw_fwd, tw_inv = _get_fft_tables(n)
    for i, j in swaps:
        a[i], a[j] = a[j], a[i]
    for size, half, tw in (tw_inv if inverse else tw_fwd):
        for start in range(0, n, size):
            mid = start + half
            for k in range(half):
                u = a[start + k]
                v = a[mid + k] * tw[k]
                a[start + k] = u + v
                a[mid + k] = u - v
    if inverse:
        inv_n = 1.0 / n
        for i in range(n):
            a[i] *= inv_n


def _baca_audio_ffmpeg(path: str, max_seconds: float = 0.0):
    """Dekode file audio apa saja (MP3, WAV, M4A, OGG, FLAC, AAC) ke mono float via ffmpeg."""
    ffmpeg_bin = shutil.which("ffmpeg")
    ffprobe_bin = shutil.which("ffprobe")
    if not ffmpeg_bin:
        raise RuntimeError(
            "File non-WAV (seperti .mp3) membutuhkan 'ffmpeg' atau library 'librosa'. "
            "Install ffmpeg atau konversi file ke .wav."
        )

    fs = 44100
    if ffprobe_bin:
        try:
            sr_txt = subprocess.check_output(
                [
                    ffprobe_bin, "-v", "error",
                    "-select_streams", "a:0",
                    "-show_entries", "stream=sample_rate",
                    "-of", "default=noprint_wrappers=1:nokey=1",
                    path,
                ],
                stderr=subprocess.DEVNULL,
            ).decode("utf-8", errors="ignore").strip().splitlines()
            if sr_txt and sr_txt[0].isdigit():
                fs = int(sr_txt[0])
        except Exception:
            pass

    cmd = [ffmpeg_bin, "-v", "error", "-i", path]
    if max_seconds and max_seconds > 0:
        cmd.extend(["-t", str(max_seconds)])
    cmd.extend(["-f", "s16le", "-acodec", "pcm_s16le", "-ac", "1", "-ar", str(fs), "pipe:1"])

    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0 or not proc.stdout:
        err = proc.stderr.decode("utf-8", errors="ignore").strip()
        raise RuntimeError(f"Gagal mendekode audio dengan ffmpeg: {err or 'format tidak valid'}")

    pcm = array.array("h")
    pcm.frombytes(proc.stdout)
    if sys.byteorder == "big":
        pcm.byteswap()
    inv = 1.0 / 32768.0
    x = [s * inv for s in pcm]
    if not x:
        raise RuntimeError("File audio kosong atau tidak memiliki sampel suara.")
    return x, fs


def _baca_wav_stdlib(path: str, max_seconds: float = 0.0):
    with wave.open(path, "rb") as wf:
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        fs = wf.getframerate()
        nframes = wf.getnframes()
        read_frames = min(nframes, int(fs * max_seconds)) if (max_seconds and max_seconds > 0) else nframes
        raw = wf.readframes(read_frames)

    if sw == 2:
        pcm = array.array("h")
        pcm.frombytes(raw)
        if sys.byteorder == "big":
            pcm.byteswap()
        inv = 1.0 / 32768.0
        if nch == 1:
            x = [s * inv for s in pcm]
        else:
            inv_ch = inv / nch
            x = [sum(pcm[i:i + nch]) * inv_ch for i in range(0, len(pcm), nch)]
    elif sw == 1:
        inv = 1.0 / 128.0
        if nch == 1:
            x = [(b - 128) * inv for b in raw]
        else:
            inv_ch = inv / nch
            x = [sum((raw[i + c] - 128) for c in range(nch)) * inv_ch for i in range(0, len(raw), nch)]
    else:
        return _baca_audio_ffmpeg(path, max_seconds=max_seconds)
    return x, fs


def _tulis_wav_bytes_stdlib(x: list, fs: int) -> bytes:
    buf = io.BytesIO()
    pcm = array.array("h")
    for v in x:
        if v > 1.0:
            v = 1.0
        elif v < -1.0:
            v = -1.0
        pcm.append(int(round(v * 32767.0)))
    if sys.byteorder == "big":
        pcm.byteswap()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(fs))
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _hpf_ideal_stdlib(x: list, fs: int, fc: float) -> list:
    """HPF Ideal (Brick-Wall, Non-Kausal) menggunakan Radix-2 FFT/IFFT dari nol."""
    nx = len(x)
    if nx <= 32768:
        n_fft = 1 << (nx - 1).bit_length()
        buf = [complex(v, 0.0) for v in x] + [0j] * (n_fft - nx)
        _fft_radix2_inplace(buf, inverse=False)
        df = fs / n_fft
        for k in range(n_fft):
            f = k * df if k <= n_fft // 2 else (n_fft - k) * df
            if f < fc:
                buf[k] = 0j
        _fft_radix2_inplace(buf, inverse=True)
        return [buf[i].real for i in range(nx)]

    # STFT Hann 50% overlap untuk audio panjang (adaptif agar audio 60s tetap cepat)
    n_fft = 1024 if nx > 1_000_000 else 2048
    hop = n_fft // 2
    df = fs / n_fft
    win = [0.5 * (1.0 - math.cos(TWO_PI * i / n_fft)) for i in range(n_fft)]
    mask = [1.0 if (k * df if k <= n_fft // 2 else (n_fft - k) * df) >= fc else 0.0 for k in range(n_fft)]
    padded = [0.0] * hop + x + [0.0] * (n_fft + hop)
    out = [0.0] * len(padded)
    starts = list(range(0, nx + hop, hop))
    idx = 0
    while idx < len(starts):
        s1 = starts[idx]
        if idx + 1 < len(starts):
            s2 = starts[idx + 1]
            buf = [complex(padded[s1 + i] * win[i], padded[s2 + i] * win[i]) for i in range(n_fft)]
            _fft_radix2_inplace(buf, inverse=False)
            out_buf = [0j] * n_fft
            for k in range(n_fft):
                if mask[k] == 0.0:
                    continue
                zk = buf[k]
                zc = buf[(n_fft - k) % n_fft].conjugate()
                x1k = 0.5 * (zk + zc)
                x2k = -0.5j * (zk - zc)
                out_buf[k] = x1k + 1j * x2k
            _fft_radix2_inplace(out_buf, inverse=True)
            for i in range(n_fft):
                out[s1 + i] += out_buf[i].real
                out[s2 + i] += out_buf[i].imag
            idx += 2
        else:
            buf = [complex(padded[s1 + i] * win[i], 0.0) for i in range(n_fft)]
            _fft_radix2_inplace(buf, inverse=False)
            for k in range(n_fft):
                if mask[k] == 0.0:
                    buf[k] = 0j
            _fft_radix2_inplace(buf, inverse=True)
            for i in range(n_fft):
                out[s1 + i] += buf[i].real
            idx += 1
    return out[hop:hop + nx]


def _hpf_nonideal_stdlib(x: list, fs: int, fc: float):
    """HPF Non-Ideal Orde-1 RC Digital: y[n] = alpha * (y[n-1] + x[n] - x[n-1])."""
    dt = 1.0 / fs
    rc = 1.0 / (TWO_PI * fc)
    alpha = rc / (rc + dt)
    y = [0.0] * len(x)
    y_prev = 0.0
    x_prev = 0.0
    for n, xn in enumerate(x):
        yn = alpha * (y_prev + xn - x_prev)
        y[n] = yn
        y_prev = yn
        x_prev = xn
    return y, dt, rc, alpha


def _spektrum_stdlib(x: list, fs: int, n_fft: int = 2048):
    nx = len(x)
    if nx < n_fft:
        n_fft = 1 << (nx - 1).bit_length()
    half = n_fft // 2 + 1
    win = [0.5 * (1.0 - math.cos(TWO_PI * i / n_fft)) for i in range(n_fft)]
    mag_sum = [0.0] * half
    if nx <= n_fft:
        positions = [0]
    else:
        n_seg = min(10, max(1, nx // n_fft))
        step = max(1, (nx - n_fft) // max(1, n_seg - 1)) if n_seg > 1 else n_fft
        positions = [min(i * step, nx - n_fft) for i in range(n_seg)]
    for pos in positions:
        seg = [complex(x[pos + i] * win[i], 0.0) for i in range(min(n_fft, nx - pos))]
        if len(seg) < n_fft:
            seg.extend([0j] * (n_fft - len(seg)))
        _fft_radix2_inplace(seg, inverse=False)
        for k in range(half):
            mag_sum[k] += abs(seg[k])
    norm = 1.0 / len(positions)
    df = fs / n_fft
    return [k * df for k in range(half)], [m * norm for m in mag_sum]


def _buat_svg_3panel(
    t_vals, x_sub, y_id_sub, y_ni_sub,
    f_sp, m_in, m_id, m_ni,
    f_resp, h_id_resp, h_ni_resp,
    fc: float, f_max: float, view_mode: str,
) -> bytes:
    """Merender grafik 3 panel (Waveform, Spektrum FFT, Respon |H(f)|) dalam format SVG tajam."""
    W, H = 980, 860
    pad_l, pad_r = 72, 26
    pw = W - pad_l - pad_r
    panels = [
        (46, 200, "1. Waveform Audio (Domain Waktu)", "Waktu (detik)", "Amplitudo"),
        (326, 200, "2. Spektrum Frekuensi (FFT) — Input vs HPF Ideal vs Non-Ideal", "Frekuensi (Hz)", "Magnitudo"),
        (606, 200, "3. Kurva Respon Frekuensi |H(f)| — HPF Ideal (Brick-Wall) vs Non-Ideal", "Frekuensi (Hz)", "Gain |H(f)|"),
    ]
    show_id = view_mode in ("both", "ideal")
    show_ni = view_mode in ("both", "nonideal")

    def polyline(xs, ys, x0, x1, y0, y1, top, ph):
        if not xs:
            return ""
        dx = max(1e-12, x1 - x0)
        dy = max(1e-12, y1 - y0)
        step = max(1, len(xs) // 450)
        pts = []
        for i in range(0, len(xs), step):
            px = pad_l + ((xs[i] - x0) / dx) * pw
            py = top + ph - ((ys[i] - y0) / dy) * ph
            py = max(top, min(top + ph, py))
            pts.append(f"{px:.1f},{py:.1f}")
        return " ".join(pts)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>text{font-family:system-ui,-apple-system,sans-serif;fill:#334155}'
        '.title{font-size:13px;font-weight:700;fill:#0f172a}'
        '.axis{font-size:11px;fill:#64748b}'
        '.leg{font-size:11px;font-weight:600}</style>',
    ]

    # Panel frame + grid helper
    def draw_frame(top, ph, title, xl, yl, x0, x1, y0, y1):
        parts.append(f'<text x="{pad_l}" y="{top - 12}" class="title">{title}</text>')
        parts.append(f'<rect x="{pad_l}" y="{top}" width="{pw}" height="{ph}" fill="#fafbfc" stroke="#cbd5e1"/>')
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            gy = top + ph - frac * ph
            yv = y0 + frac * (y1 - y0)
            parts.append(f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{pad_l + pw}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
            parts.append(f'<text x="{pad_l - 8}" y="{gy + 4:.1f}" text-anchor="end" class="axis">{yv:.2f}</text>')
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            gx = pad_l + frac * pw
            xv = x0 + frac * (x1 - x0)
            parts.append(f'<line x1="{gx:.1f}" y1="{top}" x2="{gx:.1f}" y2="{top + ph}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
            parts.append(f'<text x="{gx:.1f}" y="{top + ph + 16}" text-anchor="middle" class="axis">{xv:.1f}</text>')
        parts.append(f'<text x="{pad_l + pw / 2:.1f}" y="{top + ph + 34}" text-anchor="middle" class="axis">{xl}</text>')
        parts.append(f'<text x="18" y="{top + ph / 2:.1f}" text-anchor="middle" class="axis" transform="rotate(-90 18 {top + ph / 2:.1f})">{yl}</text>')

    # --- PANEL 1: WAVEFORM ---
    top1, ph1 = panels[0][0], panels[0][1]
    t_end = t_vals[-1] if t_vals else 1.0
    ymax1 = max(max((abs(v) for v in x_sub), default=1.0), 0.1) * 1.1
    draw_frame(top1, ph1, panels[0][2], panels[0][3], panels[0][4], 0.0, t_end, -ymax1, ymax1)
    parts.append(f'<polyline fill="none" stroke="#1d4ed8" stroke-opacity="0.45" stroke-width="1.3" points="{polyline(t_vals, x_sub, 0.0, t_end, -ymax1, ymax1, top1, ph1)}"/>')
    if show_id:
        parts.append(f'<polyline fill="none" stroke="#ea580c" stroke-opacity="0.85" stroke-width="1.4" points="{polyline(t_vals, y_id_sub, 0.0, t_end, -ymax1, ymax1, top1, ph1)}"/>')
    if show_ni:
        parts.append(f'<polyline fill="none" stroke="#15803d" stroke-opacity="0.85" stroke-width="1.4" points="{polyline(t_vals, y_ni_sub, 0.0, t_end, -ymax1, ymax1, top1, ph1)}"/>')
    parts.append(f'<text x="{W - pad_r}" y="{top1 - 12}" text-anchor="end" class="leg">'
                 '<tspan fill="#1d4ed8">&#9632; Asli   </tspan>'
                 '<tspan fill="#ea580c">&#9632; HPF Ideal   </tspan>'
                 '<tspan fill="#15803d">&#9632; HPF Non-Ideal</tspan></text>')

    # --- PANEL 2: SPEKTRUM FFT ---
    top2, ph2 = panels[1][0], panels[1][1]
    sp_mask = [i for i, f in enumerate(f_sp) if f <= f_max]
    f_sp_s = [f_sp[i] for i in sp_mask]
    mi_s = [m_in[i] for i in sp_mask]
    mid_s = [m_id[i] for i in sp_mask]
    mni_s = [m_ni[i] for i in sp_mask]
    ymax2 = max(max(mi_s, default=1.0), max(mid_s, default=1.0), 1e-6) * 1.08
    draw_frame(top2, ph2, panels[1][2], panels[1][3], panels[1][4], 0.0, f_max, 0.0, ymax2)
    parts.append(f'<polyline fill="none" stroke="#1d4ed8" stroke-opacity="0.55" stroke-width="1.4" points="{polyline(f_sp_s, mi_s, 0.0, f_max, 0.0, ymax2, top2, ph2)}"/>')
    if show_ni:
        parts.append(f'<polyline fill="none" stroke="#15803d" stroke-opacity="0.9" stroke-width="1.6" points="{polyline(f_sp_s, mni_s, 0.0, f_max, 0.0, ymax2, top2, ph2)}"/>')
    if show_id:
        parts.append(f'<polyline fill="none" stroke="#ea580c" stroke-opacity="0.9" stroke-width="1.6" points="{polyline(f_sp_s, mid_s, 0.0, f_max, 0.0, ymax2, top2, ph2)}"/>')
    if 0 < fc <= f_max:
        xc = pad_l + (fc / f_max) * pw
        parts.append(f'<line x1="{xc:.1f}" y1="{top2}" x2="{xc:.1f}" y2="{top2 + ph2}" stroke="#475569" stroke-width="1.4" stroke-dasharray="5,4"/>')
        parts.append(f'<text x="{xc + 5:.1f}" y="{top2 + 15}" class="axis">fc={fc:g} Hz</text>')

    # --- PANEL 3: RESPON FREKUENSI |H(f)| ---
    top3, ph3 = panels[2][0], panels[2][1]
    draw_frame(top3, ph3, panels[2][2], panels[2][3], panels[2][4], 0.0, f_max, 0.0, 1.1)
    # Garis -3 dB (0.7071)
    y3db = top3 + ph3 - (0.7071 / 1.1) * ph3
    parts.append(f'<line x1="{pad_l}" y1="{y3db:.1f}" x2="{pad_l + pw}" y2="{y3db:.1f}" stroke="#94a3b8" stroke-dasharray="2,4"/>')
    parts.append(f'<text x="{pad_l + 6}" y="{y3db - 4:.1f}" class="axis">0.707 (-3 dB)</text>')
    if show_ni:
        parts.append(f'<polyline fill="none" stroke="#7e22ce" stroke-width="2.4" points="{polyline(f_resp, h_ni_resp, 0.0, f_max, 0.0, 1.1, top3, ph3)}"/>')
    if show_id:
        parts.append(f'<polyline fill="none" stroke="#ea580c" stroke-width="2.4" stroke-dasharray="7,4" points="{polyline(f_resp, h_id_resp, 0.0, f_max, 0.0, 1.1, top3, ph3)}"/>')
    if 0 < fc <= f_max:
        xc = pad_l + (fc / f_max) * pw
        parts.append(f'<line x1="{xc:.1f}" y1="{top3}" x2="{xc:.1f}" y2="{top3 + ph3}" stroke="#475569" stroke-width="1.4" stroke-dasharray="5,4"/>')
    parts.append(f'<text x="{W - pad_r}" y="{top3 - 12}" text-anchor="end" class="leg">'
                 '<tspan fill="#ea580c">--- HPF Ideal (Brick-Wall)   </tspan>'
                 '<tspan fill="#7e22ce">&#9473; HPF Non-Ideal (Orde-1)</tspan></text>')

    parts.append("</svg>")
    return "\n".join(parts).encode("utf-8")


# ==============================================================================
# PROSES UTAMA HPF: IDEAL vs NON-IDEAL
# ==============================================================================

def jalankan_hpf(file_input_path: str, fc_val: float, n_tampil_val: int, view_mode: str = "both", display_label: str = None):
    stdout_buf = io.StringIO()

    with PROCESS_LOCK:
        FILE_INPUT = file_input_path
        FC = float(fc_val)
        N_TAMPIL = int(n_tampil_val)
        VIEW = view_mode if view_mode in ("both", "ideal", "nonideal") else "both"

        with contextlib.redirect_stdout(stdout_buf):
            # === 1. MUAT AUDIO ATAU BUAT SINYAL SINTETIS (DENGAN CACHE) ===
            if os.path.exists(FILE_INPUT):
                st = os.stat(FILE_INPUT)
                file_sig = (os.path.abspath(FILE_INPUT), st.st_size, int(st.st_mtime))
            else:
                file_sig = ("__SYNTHETIC__", 0, 0)

            if LAST_SIGNAL_CACHE.get("file_sig") == file_sig:
                x_list = LAST_SIGNAL_CACHE["x_list"]
                fs = LAST_SIGNAL_CACHE["fs"]
                FILE_INPUT = LAST_SIGNAL_CACHE["label"]
                print(f"-> Menggunakan cache audio: {FILE_INPUT} (fs={fs} Hz, {len(x_list):,} sampel)")
            elif os.path.exists(FILE_INPUT):
                if HAS_SCIPY_STACK and librosa is not None:
                    x_np, fs = librosa.load(FILE_INPUT, sr=None)
                    x_list = x_np.tolist()
                    print(f"-> Berhasil memuat file (librosa): {FILE_INPUT}")
                elif FILE_INPUT.lower().endswith(".wav"):
                    try:
                        x_list, fs = _baca_wav_stdlib(FILE_INPUT, max_seconds=0.0)
                        print(f"-> Berhasil memuat file WAV penuh (pure Python stdlib): {FILE_INPUT}")
                    except Exception:
                        x_list, fs = _baca_audio_ffmpeg(FILE_INPUT, max_seconds=0.0)
                        print(f"-> Berhasil memuat file WAV penuh (ffmpeg): {FILE_INPUT}")
                else:
                    x_list, fs = _baca_audio_ffmpeg(FILE_INPUT, max_seconds=0.0)
                    print(f"-> Berhasil memuat file audio penuh (ffmpeg): {FILE_INPUT}")
                LAST_SIGNAL_CACHE.clear()
                LAST_SIGNAL_CACHE.update({"file_sig": file_sig, "x_list": x_list, "fs": fs, "label": FILE_INPUT})
            else:
                print(f"-> File '{FILE_INPUT}' tidak ditemukan. Membuat sinyal audio sintetis untuk demonstrasi...")
                fs = 8000
                duration = 3.0
                n_samp = int(fs * duration)
                rng = random.Random(42)
                x_list = [
                    0.45 * math.sin(TWO_PI * 150.0 * i / fs)
                    + 0.30 * math.sin(TWO_PI * 600.0 * i / fs)
                    + 0.35 * math.sin(TWO_PI * 2000.0 * i / fs)
                    + 0.05 * rng.uniform(-1.0, 1.0)
                    for i in range(n_samp)
                ]
                FILE_INPUT = "Sinyal_Sintetis (Dummy)"
                LAST_SIGNAL_CACHE.clear()
                LAST_SIGNAL_CACHE.update({"file_sig": file_sig, "x_list": x_list, "fs": fs, "label": FILE_INPUT})

            # === 2. HITUNG HPF NON-IDEAL (ORDE-1 RC) & HPF IDEAL (BRICK-WALL) ===
            dt = 1.0 / fs
            rc = 1.0 / (TWO_PI * FC)
            alpha = rc / (rc + dt)

            if not HAS_SCIPY_STACK and LAST_SIGNAL_CACHE.get("fc") == FC and "y_ideal" in LAST_SIGNAL_CACHE:
                y_nonideal = LAST_SIGNAL_CACHE["y_nonideal"]
                y_ideal = LAST_SIGNAL_CACHE["y_ideal"]
                f_sp = LAST_SIGNAL_CACHE["f_sp"]
                m_in = LAST_SIGNAL_CACHE["m_in"]
                m_id = LAST_SIGNAL_CACHE["m_id"]
                m_ni = LAST_SIGNAL_CACHE["m_ni"]
                redaman_low_id = LAST_SIGNAL_CACHE["redaman_low_id"]
                lolos_high_id = LAST_SIGNAL_CACHE["lolos_high_id"]
                redaman_low_ni = LAST_SIGNAL_CACHE["redaman_low_ni"]
                lolos_high_ni = LAST_SIGNAL_CACHE["lolos_high_ni"]
                rms_in = LAST_SIGNAL_CACHE["rms_in"]
                rms_id = LAST_SIGNAL_CACHE["rms_id"]
                rms_ni = LAST_SIGNAL_CACHE["rms_ni"]
            elif HAS_SCIPY_STACK:
                x_arr = np.asarray(x_list, dtype=np.float64)
                # Non-Ideal HPF Orde-1: y[n] = alpha * (y[n-1] + x[n] - x[n-1])
                y_nonideal_arr = lfilter([alpha, -alpha], [1.0, -alpha], x_arr)
                # Ideal HPF (Brick-Wall via FFT penuh)
                freqs_fft = np.fft.rfftfreq(len(x_arr), d=dt)
                X_fft = np.fft.rfft(x_arr)
                H_ideal_fft = (freqs_fft >= FC).astype(np.float64)
                y_ideal_arr = np.fft.irfft(X_fft * H_ideal_fft, n=len(x_arr))

                y_nonideal = y_nonideal_arr.tolist()
                y_ideal = y_ideal_arr.tolist()

                fft_in = np.abs(X_fft)
                fft_id = np.abs(np.fft.rfft(y_ideal_arr))
                fft_ni = np.abs(np.fft.rfft(y_nonideal_arr))
                low = freqs_fft < FC
                high = freqs_fft >= FC
                e_low_in = float(np.sum(fft_in[low] ** 2))
                e_high_in = float(np.sum(fft_in[high] ** 2))

                redaman_low_id = (1.0 - float(np.sum(fft_id[low] ** 2)) / e_low_in) * 100.0 if e_low_in > 0 else float("nan")
                lolos_high_id = (float(np.sum(fft_id[high] ** 2)) / e_high_in) * 100.0 if e_high_in > 0 else float("nan")
                redaman_low_ni = (1.0 - float(np.sum(fft_ni[low] ** 2)) / e_low_in) * 100.0 if e_low_in > 0 else float("nan")
                lolos_high_ni = (float(np.sum(fft_ni[high] ** 2)) / e_high_in) * 100.0 if e_high_in > 0 else float("nan")

                rms_in = float(np.sqrt(np.mean(x_arr ** 2)))
                rms_id = float(np.sqrt(np.mean(y_ideal_arr ** 2)))
                rms_ni = float(np.sqrt(np.mean(y_nonideal_arr ** 2)))
            else:
                y_nonideal, dt, rc, alpha = _hpf_nonideal_stdlib(x_list, fs, FC)
                y_ideal = _hpf_ideal_stdlib(x_list, fs, FC)

                f_sp, m_in = _spektrum_stdlib(x_list, fs)
                _, m_id = _spektrum_stdlib(y_ideal, fs)
                _, m_ni = _spektrum_stdlib(y_nonideal, fs)

                e_low_in = sum(m_in[i] ** 2 for i, f in enumerate(f_sp) if f < FC)
                e_high_in = sum(m_in[i] ** 2 for i, f in enumerate(f_sp) if f >= FC)
                e_low_id = sum(m_id[i] ** 2 for i, f in enumerate(f_sp) if f < FC)
                e_high_id = sum(m_id[i] ** 2 for i, f in enumerate(f_sp) if f >= FC)
                e_low_ni = sum(m_ni[i] ** 2 for i, f in enumerate(f_sp) if f < FC)
                e_high_ni = sum(m_ni[i] ** 2 for i, f in enumerate(f_sp) if f >= FC)

                redaman_low_id = (1.0 - e_low_id / e_low_in) * 100.0 if e_low_in > 1e-18 else float("nan")
                lolos_high_id = (e_high_id / e_high_in) * 100.0 if e_high_in > 1e-18 else float("nan")
                redaman_low_ni = (1.0 - e_low_ni / e_low_in) * 100.0 if e_low_in > 1e-18 else float("nan")
                lolos_high_ni = (e_high_ni / e_high_in) * 100.0 if e_high_in > 1e-18 else float("nan")

                rms_in = math.sqrt(sum(v * v for v in x_list) / len(x_list))
                rms_id = math.sqrt(sum(v * v for v in y_ideal) / len(y_ideal))
                rms_ni = math.sqrt(sum(v * v for v in y_nonideal) / len(y_nonideal))
                LAST_SIGNAL_CACHE.update({
                    "fc": FC, "y_nonideal": y_nonideal, "y_ideal": y_ideal,
                    "f_sp": f_sp, "m_in": m_in, "m_id": m_id, "m_ni": m_ni,
                    "redaman_low_id": redaman_low_id, "lolos_high_id": lolos_high_id,
                    "redaman_low_ni": redaman_low_ni, "lolos_high_ni": lolos_high_ni,
                    "rms_in": rms_in, "rms_id": rms_id, "rms_ni": rms_ni,
                })

            # === 3. CETAK OUTPUT KONSOLE ===
            print("=" * 76)
            print(f"HIGH-PASS FILTER (HPF): IDEAL vs NON-IDEAL  |  File: {FILE_INPUT}")
            print("=" * 76)
            print(f"Engine  = {'SciPy + Matplotlib' if HAS_SCIPY_STACK else 'Pure Python Stdlib (Dari Nol)'}")
            print(f"Durasi  = {len(x_list)/fs:.2f} detik ({len(x_list):,} sampel)")
            print(f"fs      = {fs} Hz   |   fc = {FC:g} Hz   |   Nyquist = {fs/2:g} Hz")
            print(f"dt (Ts) = 1 / {fs} = {dt:.8f} detik")
            print(f"RC      = 1 / (2 * pi * {FC:g}) = {rc:.8f} detik")
            print(f"alpha   = RC / (RC + dt) = {alpha:.6f}")

            start = 0
            for idx_s, val in enumerate(x_list):
                if abs(val) >= 0.05:
                    start = idx_s
                    break
            end = min(start + N_TAMPIL, len(x_list))

            print(f"\nPerhitungan Step-by-Step (n = {start}..{end-1}):")
            print("  Non-Ideal: y[n] = alpha * (y[n-1] + x[n] - x[n-1])")
            print("  Ideal    : |H_ideal(f)| = 0 (f < fc), 1 (f >= fc) via FFT/IFFT")
            print("-" * 76)
            print(f"{'n':>7} | {'x[n]':>9} | {'x[n-1]':>9} | {'y_ni[n-1]':>9} | {'y_NonIdeal':>10} | {'y_Ideal':>10}")
            print("-" * 76)
            for n in range(start, end):
                x_prev = x_list[n - 1] if n > 0 else 0.0
                y_prev = y_nonideal[n - 1] if n > 0 else 0.0
                print(f"{n:>7} | {x_list[n]:>+9.5f} | {x_prev:>+9.5f} | {y_prev:>+9.5f} | {y_nonideal[n]:>+10.5f} | {y_ideal[n]:>+10.5f}")

            print("-" * 76)
            print(f"RMS Input        : {rms_in:.5f}")
            print(f"HPF IDEAL        : RMS = {rms_id:.5f} | Redam < {FC:g} Hz = {redaman_low_id:.2f}% | Lolos >= {FC:g} Hz = {lolos_high_id:.2f}%")
            print(f"HPF NON-IDEAL    : RMS = {rms_ni:.5f} | Redam < {FC:g} Hz = {redaman_low_ni:.2f}% | Lolos >= {FC:g} Hz = {lolos_high_ni:.2f}%")

        # === 4. HITUNG DETAIL RUMUS DINAMIS (MENGIKUTI fs, fc, & N_TAMPIL) ===
        nx_total = len(x_list)
        if HAS_SCIPY_STACK:
            n_fft_ideal = nx_total
            ideal_method_desc = "Full-Signal rFFT Brick-Wall"
        elif nx_total <= 32768:
            n_fft_ideal = 1 << (nx_total - 1).bit_length()
            ideal_method_desc = "Full-Signal Radix-2 FFT Brick-Wall"
        else:
            n_fft_ideal = 1024 if nx_total > 1_000_000 else 2048
            ideal_method_desc = "STFT Brick-Wall (Hann 50% Overlap)"
        df_ideal = fs / n_fft_ideal
        k_cutoff = int(math.ceil(FC / df_ideal)) if df_ideal > 0 else 0
        fcn = FC / fs

        def _h_ideal_sample(k_idx: int) -> float:
            if k_idx == 0:
                return 1.0 - 2.0 * fcn
            return -math.sin(TWO_PI * fcn * k_idx) / (math.pi * k_idx)

        h_ideal_pts = [{"n": k_i, "val": f"{_h_ideal_sample(k_i):+.5f}"} for k_i in (-2, -1, 0, 1, 2)]

        def _h_nonideal_mag(freq_hz: float) -> tuple:
            w = TWO_PI * freq_hz / fs
            cw, sw = math.cos(w), math.sin(w)
            mag = math.hypot(alpha * (1.0 - cw), alpha * sw) / max(1e-12, math.hypot(1.0 - alpha * cw, alpha * sw))
            db = 20.0 * math.log10(max(mag, 1e-9))
            return mag, db

        f_test_low = max(1.0, 0.5 * FC)
        f_test_cut = FC
        f_test_high = min(fs * 0.45, 2.0 * FC)
        mag_low, db_low = _h_nonideal_mag(f_test_low)
        mag_cut, db_cut = _h_nonideal_mag(f_test_cut)
        mag_high, db_high = _h_nonideal_mag(f_test_high)

        # === 5. BUAT GRAFIK 3 PANEL (PNG Matplotlib ATAU SVG Pure-Python) ===
        f_max = min(fs / 2.0, max(FC * 5.0, 4000.0))
        step = max(1, len(x_list) // 4000)

        if HAS_SCIPY_STACK:
            t_arr = np.arange(0, len(x_list), step) / fs
            f_resp, h_resp = freqz([alpha, -alpha], [1.0, -alpha], worN=2048, fs=fs)
            m_resp = f_resp <= f_max
            h_ideal_resp = (f_resp[m_resp] >= FC).astype(np.float64)

            fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 9), constrained_layout=True)
            ax1.plot(t_arr, x_arr[::step], alpha=0.45, color="#1d4ed8", label="Input Asli x(t)")
            if VIEW in ("both", "ideal"):
                ax1.plot(t_arr, y_ideal_arr[::step], alpha=0.8, color="#ea580c", label="Output HPF Ideal")
            if VIEW in ("both", "nonideal"):
                ax1.plot(t_arr, y_nonideal_arr[::step], alpha=0.8, color="#15803d", label="Output HPF Non-Ideal (Orde-1)")
            ax1.set(title="1. Waveform Audio (Domain Waktu)", xlabel="Waktu (detik)", ylabel="Amplitudo")
            ax1.legend(); ax1.grid(True, ls=":")

            mask = freqs_fft <= f_max
            s_step = max(1, int(np.sum(mask)) // 1200)
            ax2.plot(freqs_fft[mask][::s_step], fft_in[mask][::s_step], alpha=0.5, color="#1d4ed8", label="Spektrum Input")
            if VIEW in ("both", "nonideal"):
                ax2.plot(freqs_fft[mask][::s_step], fft_ni[mask][::s_step], alpha=0.85, color="#15803d", label="Spektrum HPF Non-Ideal")
            if VIEW in ("both", "ideal"):
                ax2.plot(freqs_fft[mask][::s_step], fft_id[mask][::s_step], alpha=0.85, color="#ea580c", label="Spektrum HPF Ideal")
            ax2.axvline(FC, color="#475569", ls="--", label=f"Cutoff fc = {FC:g} Hz")
            ax2.set(title="2. Spektrum Frekuensi (FFT) — Ideal vs Non-Ideal", xlabel="Frekuensi (Hz)", ylabel="Magnitudo")
            ax2.legend(); ax2.grid(True, ls=":")

            if VIEW in ("both", "ideal"):
                ax3.plot(f_resp[m_resp], h_ideal_resp, color="#ea580c", ls="--", lw=2.2, label="HPF Ideal |H_ideal(f)| (Brick-Wall)")
            if VIEW in ("both", "nonideal"):
                ax3.plot(f_resp[m_resp], np.abs(h_resp[m_resp]), color="#7e22ce", lw=2.2, label="HPF Non-Ideal |H(f)| (Orde-1 RC)")
            ax3.axhline(0.7071, color="#94a3b8", ls=":", lw=1.1, label="0.707 (-3 dB)")
            ax3.axvline(FC, color="#475569", ls="--", label=f"Cutoff fc = {FC:g} Hz")
            ax3.set(title="3. Kurva Respon Frekuensi HPF — Ideal vs Non-Ideal", xlabel="Frekuensi (Hz)", ylabel="Gain |H(f)|", ylim=(-0.02, 1.1))
            ax3.legend(); ax3.grid(True, ls=":")

            plot_buf = io.BytesIO()
            fig.savefig(plot_buf, format="png", dpi=135)
            plt.close(fig)
            plot_bytes = plot_buf.getvalue()
            plot_ctype = "image/png"
            plot_ext = "plot.png"

            def to_wav_bytes(arr):
                b = io.BytesIO()
                write_wav(b, int(fs), np.int16(np.clip(arr, -1.0, 1.0) * 32767))
                return b.getvalue()

            orig_wav_bytes = to_wav_bytes(x_arr)
            ideal_wav_bytes = to_wav_bytes(y_ideal_arr)
            nonideal_wav_bytes = to_wav_bytes(y_nonideal_arr)
        else:
            t_vals = [i / fs for i in range(0, len(x_list), step)]
            x_sub = x_list[::step]
            y_id_sub = y_ideal[::step]
            y_ni_sub = y_nonideal[::step]

            n_pts = 320
            f_resp = [i * f_max / (n_pts - 1) for i in range(n_pts)]
            h_id_resp = [1.0 if f >= FC else 0.0 for f in f_resp]
            h_ni_resp = []
            for f in f_resp:
                w = TWO_PI * f / fs
                cw, sw = math.cos(w), math.sin(w)
                mag = math.hypot(alpha * (1.0 - cw), alpha * sw) / max(1e-12, math.hypot(1.0 - alpha * cw, alpha * sw))
                h_ni_resp.append(mag)

            plot_bytes = _buat_svg_3panel(
                t_vals, x_sub, y_id_sub, y_ni_sub,
                f_sp, m_in, m_id, m_ni,
                f_resp, h_id_resp, h_ni_resp,
                FC, f_max, VIEW,
            )
            plot_ctype = "image/svg+xml"
            plot_ext = "plot.svg"

            orig_wav_bytes = _tulis_wav_bytes_stdlib(x_list, fs)
            ideal_wav_bytes = _tulis_wav_bytes_stdlib(y_ideal, fs)
            nonideal_wav_bytes = _tulis_wav_bytes_stdlib(y_nonideal, fs)

        # Simpan hasil WAV terbaru di disk juga (opsional seperti kode sebelumnya)
        with open("HPF_ideal.wav", "wb") as f_out:
            f_out.write(ideal_wav_bytes)
        with open("HPF_nonideal.wav", "wb") as f_out:
            f_out.write(nonideal_wav_bytes)

        rows = []
        diffs_table = []
        for n in range(start, end):
            xn = float(x_list[n])
            x_prev = float(x_list[n - 1]) if n > 0 else 0.0
            y_prev = float(y_nonideal[n - 1]) if n > 0 else 0.0
            y_ni = float(y_nonideal[n])
            y_id = float(y_ideal[n])
            dx = xn - x_prev
            inner = y_prev + dx
            diff = abs(y_ni - y_id)
            diffs_table.append(diff)
            rows.append({
                "n": int(n),
                "x_n": f"{xn:+.5f}",
                "x_prev": f"{x_prev:+.5f}",
                "y_prev": f"{y_prev:+.5f}",
                "delta_x": f"{dx:+.5f}",
                "inner_sum": f"{inner:+.5f}",
                "y_nonideal": f"{y_ni:+.5f}",
                "y_ideal": f"{y_id:+.5f}",
                "diff": f"{diff:.5f}",
            })

        mae_table = sum(diffs_table) / len(diffs_table) if diffs_table else 0.0
        max_diff_table = max(diffs_table) if diffs_table else 0.0

        run_id = uuid.uuid4().hex[:12]
        MEDIA_CACHE[run_id] = {
            "original.wav": (orig_wav_bytes, "audio/wav"),
            "ideal.wav": (ideal_wav_bytes, "audio/wav"),
            "nonideal.wav": (nonideal_wav_bytes, "audio/wav"),
            plot_ext: (plot_bytes, plot_ctype),
        }
        while len(MEDIA_CACHE) > MAX_CACHE_RUNS:
            MEDIA_CACHE.popitem(last=False)

        shown_file = display_label if (display_label and FILE_INPUT != "Sinyal_Sintetis (Dummy)") else FILE_INPUT

        return {
            "run_id": run_id,
            "engine": "SciPy + Matplotlib" if HAS_SCIPY_STACK else "Pure Python (Dari Nol)",
            "view_mode": VIEW,
            "file_name": shown_file,
            "durasi": round(len(x_list) / fs, 2),
            "jumlah_sampel": int(len(x_list)),
            "fs": int(fs),
            "fc": _safe_float(FC),
            "nyquist": _safe_float(fs / 2.0),
            "dt": f"{dt:.8f}",
            "rc": f"{rc:.8f}",
            "alpha": f"{alpha:.6f}",
            "start": int(start),
            "end": int(end - 1) if end > start else int(start),
            "n_tampil": int(len(rows)),
            "rows": rows,
            "rms_in": f"{rms_in:.5f}",
            "rms_ideal": f"{rms_id:.5f}",
            "rms_nonideal": f"{rms_ni:.5f}",
            "redaman_low_ideal": _safe_float(redaman_low_id),
            "lolos_high_ideal": _safe_float(lolos_high_id),
            "redaman_low_nonideal": _safe_float(redaman_low_ni),
            "lolos_high_nonideal": _safe_float(lolos_high_ni),
            "calc": {
                "ideal_method": ideal_method_desc,
                "n_fft_ideal": int(n_fft_ideal),
                "df_ideal": f"{df_ideal:.2f}",
                "k_cutoff": int(k_cutoff),
                "fcn": f"{fcn:.6f}",
                "h_ideal_pts": h_ideal_pts,
                "f_test_low": round(f_test_low, 1),
                "f_test_cut": round(f_test_cut, 1),
                "f_test_high": round(f_test_high, 1),
                "mag_low": f"{mag_low:.4f}",
                "db_low": f"{db_low:+.2f}",
                "mag_cut": f"{mag_cut:.4f}",
                "db_cut": f"{db_cut:+.2f}",
                "mag_high": f"{mag_high:.4f}",
                "db_high": f"{db_high:+.2f}",
                "mae_table": f"{mae_table:.5f}",
                "max_diff_table": f"{max_diff_table:.5f}",
            },
            "console_output": stdout_buf.getvalue(),
            "urls": {
                "original_audio": f"/media/{run_id}/original.wav",
                "ideal_audio": f"/media/{run_id}/ideal.wav",
                "nonideal_audio": f"/media/{run_id}/nonideal.wav",
                "download_ideal": f"/download/{run_id}/HPF_ideal.wav",
                "download_nonideal": f"/download/{run_id}/HPF_nonideal.wav",
                "plot": f"/media/{run_id}/{plot_ext}",
            },
        }


# ==============================================================================
# HTML + CSS + JAVASCRIPT (UI WEB HPF IDEAL vs NON-IDEAL)
# ==============================================================================

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="id">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>HPF — Ideal vs Non-Ideal (Web Python)</title>
  <style>
    :root {
      --bg: #f1f5f9;
      --surface: #ffffff;
      --subtle: #f8fafc;
      --border: #dbe3ee;
      --text: #0f172a;
      --muted: #64748b;
      --primary: #2563eb;
      --primary-hover: #1d4ed8;
      --green: #15803d;
      --green-bg: #f0fdf4;
      --green-border: #bbf7d0;
      --orange: #c2410c;
      --orange-bg: #fff7ed;
      --orange-border: #fed7aa;
      --code-bg: #0f172a;
      --code-text: #e2e8f0;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
      min-height: 100vh;
    }
    .topbar {
      background: var(--surface);
      border-bottom: 1px solid var(--border);
      padding: 14px 24px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      position: sticky;
      top: 0;
      z-index: 10;
    }
    .brand-title { font-size: 1.08rem; font-weight: 700; }
    .brand-sub { font-size: 0.79rem; color: var(--muted); }
    .badge {
      padding: 5px 11px;
      border-radius: 999px;
      font-size: 0.78rem;
      font-weight: 600;
      background: #eff6ff;
      color: var(--primary);
      border: 1px solid #bfdbfe;
    }
    .container {
      max-width: 1440px;
      margin: 0 auto;
      padding: 18px 20px 36px;
      display: grid;
      grid-template-columns: 340px 1fr;
      gap: 18px;
      align-items: start;
    }
    .sidebar { display: flex; flex-direction: column; gap: 14px; position: sticky; top: 76px; }
    .main { display: flex; flex-direction: column; gap: 16px; min-width: 0; }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px;
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .card-kicker {
      font-size: 0.72rem;
      font-weight: 700;
      letter-spacing: 0.06em;
      text-transform: uppercase;
      color: var(--muted);
      margin-bottom: 10px;
    }
    .card-title {
      font-size: 0.96rem;
      font-weight: 700;
      margin-bottom: 10px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      flex-wrap: wrap;
    }
    .mode-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; margin-bottom: 12px; }
    .view-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; margin-bottom: 12px; }
    .mode-btn, .view-btn {
      border: 1px solid var(--border);
      background: var(--subtle);
      color: var(--text);
      padding: 7px 6px;
      border-radius: 8px;
      font-size: 0.78rem;
      font-weight: 600;
      cursor: pointer;
    }
    .mode-btn.active, .view-btn.active {
      background: #eff6ff;
      color: var(--primary);
      border-color: var(--primary);
    }
    .field { margin-bottom: 12px; }
    .field:last-child { margin-bottom: 0; }
    .field-label {
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 0.83rem;
      font-weight: 600;
      margin-bottom: 5px;
    }
    .unit-input { display: flex; align-items: center; gap: 5px; font-size: 0.78rem; color: var(--muted); }
    input[type="number"], select {
      border: 1px solid var(--border);
      border-radius: 7px;
      padding: 6px 8px;
      font-size: 0.84rem;
      font-weight: 600;
      color: var(--text);
      background: var(--surface);
    }
    .unit-input input[type="number"] { width: 90px; text-align: right; }
    select { width: 100%; font-weight: 500; }
    input[type="range"] { width: 100%; cursor: pointer; accent-color: var(--primary); }
    .upload-box {
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 4px;
      border: 1.5px dashed #94a3b8;
      border-radius: 10px;
      padding: 12px 10px;
      background: var(--subtle);
      cursor: pointer;
      text-align: center;
      font-size: 0.8rem;
      color: var(--primary);
      font-weight: 600;
    }
    .upload-box input[type="file"] { display: none; }
    .hint { font-size: 0.74rem; color: var(--muted); margin-top: 4px; }
    .btn-run {
      width: 100%;
      border: none;
      border-radius: 9px;
      padding: 11px 14px;
      font-size: 0.88rem;
      font-weight: 700;
      background: var(--primary);
      color: #ffffff;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 8px;
      margin-top: 6px;
    }
    .btn-run:hover { background: var(--primary-hover); }
    .btn-run:disabled { opacity: 0.65; cursor: wait; }
    .btn-outline {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 6px 10px;
      border-radius: 7px;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--text);
      text-decoration: none;
      font-size: 0.76rem;
      font-weight: 600;
      cursor: pointer;
    }
    .formula-box {
      background: var(--subtle);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 8px 10px;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 0.74rem;
      line-height: 1.55;
      color: #1e293b;
      overflow-x: auto;
      white-space: pre;
    }
    .metrics-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; }
    .metric {
      background: var(--subtle);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px 12px;
    }
    .metric-label { font-size: 0.71rem; color: var(--muted); font-weight: 700; margin-bottom: 3px; }
    .metric-val { font-size: 0.94rem; font-weight: 700; font-variant-numeric: tabular-nums; }
    .metric-sub { font-size: 0.72rem; color: var(--muted); margin-top: 2px; }
    .metric.orange { background: var(--orange-bg); border-color: var(--orange-border); }
    .metric.orange .metric-val { color: var(--orange); }
    .metric.green { background: var(--green-bg); border-color: var(--green-border); }
    .metric.green .metric-val { color: var(--green); }
    .audio-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px; }
    .audio-box {
      background: var(--subtle);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 11px;
    }
    .audio-box.ideal { background: var(--orange-bg); border-color: var(--orange-border); }
    .audio-box.nonideal { background: var(--green-bg); border-color: var(--green-border); }
    .audio-box-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 8px;
      font-size: 0.81rem;
      font-weight: 700;
    }
    audio { width: 100%; height: 36px; }
    .plot-wrap {
      width: 100%;
      background: #ffffff;
      border: 1px solid var(--border);
      border-radius: 10px;
      overflow: hidden;
    }
    .plot-wrap img { width: 100%; height: auto; display: block; }
    .table-wrap { overflow-x: auto; border: 1px solid var(--border); border-radius: 9px; }
    table {
      width: 100%;
      border-collapse: collapse;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 0.8rem;
    }
    th, td { padding: 7px 11px; text-align: right; border-bottom: 1px solid #e2e8f0; white-space: nowrap; }
    th { background: var(--subtle); color: #334155; font-weight: 700; }
    tr:last-child td { border-bottom: none; }
    td.col-ni { color: var(--green); font-weight: 700; }
    td.col-id { color: var(--orange); font-weight: 700; }
    .console-box {
      background: var(--code-bg);
      color: var(--code-text);
      border-radius: 10px;
      padding: 13px;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 0.76rem;
      line-height: 1.5;
      overflow-x: auto;
      white-space: pre;
    }
    .calc-banner {
      background: #eff6ff;
      border: 1px solid #bfdbfe;
      border-radius: 9px;
      padding: 11px 14px;
      color: #1e3a8a;
      margin-bottom: 12px;
    }
    .calc-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 12px;
      margin-bottom: 12px;
    }
    .calc-grid.single-col { grid-template-columns: 1fr; }
    .calc-panel {
      border-radius: 10px;
      padding: 12px 14px;
      border: 1px solid var(--border);
      background: var(--subtle);
      min-width: 0;
    }
    .calc-panel.ideal { background: var(--orange-bg); border-color: var(--orange-border); }
    .calc-panel.nonideal { background: var(--green-bg); border-color: var(--green-border); }
    .calc-panel.compare { background: #f5f3ff; border-color: #ddd6fe; margin-bottom: 12px; }
    .calc-panel-title {
      font-size: 0.84rem;
      font-weight: 700;
      margin-bottom: 8px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 6px;
      flex-wrap: wrap;
    }
    .calc-panel.ideal .calc-panel-title { color: var(--orange); }
    .calc-panel.nonideal .calc-panel-title { color: var(--green); }
    .calc-panel.compare .calc-panel-title { color: #6d28d9; }
    .calc-eq {
      background: rgba(255, 255, 255, 0.92);
      border: 1px solid rgba(15, 23, 42, 0.08);
      border-radius: 8px;
      padding: 10px 13px;
      color: #0f172a;
      overflow-x: auto;
    }
    /* --- Tipografi Rumus Matematika (LaTeX-style, 100% Offline) --- */
    .math-sec {
      font-family: system-ui, -apple-system, sans-serif;
      font-size: 0.76rem;
      font-weight: 700;
      color: #334155;
      margin: 10px 0 5px;
      letter-spacing: 0.01em;
    }
    .math-sec:first-child { margin-top: 0; }
    .math-line {
      font-family: "STIX Two Math", "Cambria Math", "Latin Modern Math", Georgia, "Times New Roman", serif;
      font-size: 0.96rem;
      line-height: 1.5;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 4px;
      margin: 5px 0;
      color: #0f172a;
    }
    .math-line.compact { font-size: 0.88rem; margin: 3px 0; }
    .math-note {
      font-family: system-ui, -apple-system, sans-serif;
      font-size: 0.74rem;
      color: #475569;
      margin-top: 4px;
    }
    .mv { font-style: italic; }
    .mfn { font-style: normal; }
    .mval { font-family: "STIX Two Math", "Cambria Math", Georgia, serif; font-weight: 700; }
    .mval.id { color: var(--orange); }
    .mval.ni { color: var(--green); }
    .mval.cmp { color: #6d28d9; }
    .mval.ok { color: var(--green); }
    .mval.bad { color: #b91c1c; }
    .mfrac {
      display: inline-flex;
      flex-direction: column;
      align-items: center;
      vertical-align: middle;
      margin: 0 3px;
      line-height: 1.15;
      font-size: 0.88em;
    }
    .mfrac .mnum {
      border-bottom: 1.3px solid currentColor;
      padding: 0 5px 2px;
      text-align: center;
      white-space: nowrap;
    }
    .mfrac .mden {
      padding: 2px 5px 0;
      text-align: center;
      white-space: nowrap;
    }
    .mcases {
      display: inline-flex;
      align-items: stretch;
      vertical-align: middle;
      margin: 0 3px;
    }
    .mcases-brace {
      display: flex;
      align-items: center;
      font-size: 2.35em;
      font-weight: 300;
      line-height: 0.9;
      padding-right: 4px;
      transform: scaleY(1.12);
    }
    .mcases-rows {
      display: flex;
      flex-direction: column;
      justify-content: center;
      gap: 2px;
      font-size: 0.9em;
    }
    .mcases-row {
      display: flex;
      align-items: center;
      gap: 10px;
      white-space: nowrap;
    }
    .mchip-row {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin-top: 5px;
    }
    .mchip {
      font-family: "STIX Two Math", "Cambria Math", Georgia, serif;
      font-size: 0.83rem;
      background: #f8fafc;
      border: 1px solid #e2e8f0;
      border-radius: 6px;
      padding: 2px 7px;
      white-space: nowrap;
    }
    .mchip.hl { background: #ffedd5; border-color: #fdba74; font-weight: 700; color: #9a3412; }
    .mini-resp-table {
      width: 100%;
      border-collapse: collapse;
      margin: 6px 0;
      font-family: "STIX Two Math", "Cambria Math", Georgia, serif;
      font-size: 0.86rem;
    }
    .mini-resp-table th, .mini-resp-table td {
      padding: 4px 8px;
      border: 1px solid #e2e8f0;
      text-align: center;
    }
    .mini-resp-table th { background: #f8fafc; font-family: system-ui, sans-serif; font-size: 0.72rem; }
    .cmp-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 8px;
    }
    .cmp-item {
      background: #ffffff;
      border: 1px solid #ede9fe;
      border-radius: 7px;
      padding: 7px 10px;
    }
    .cmp-item-lbl {
      font-family: system-ui, sans-serif;
      font-size: 0.72rem;
      font-weight: 700;
      color: #5b21b6;
      margin-bottom: 3px;
    }
    .sample-eq-list {
      max-height: 320px;
      overflow-y: auto;
      border: 1px solid var(--border);
      border-radius: 9px;
      background: #ffffff;
    }
    .sample-eq-item {
      padding: 9px 13px;
      border-bottom: 1px solid #e2e8f0;
    }
    .sample-eq-item:last-child { border-bottom: none; }
    .sample-eq-item:nth-child(even) { background: #f8fafc; }
    .sample-eq-head {
      font-family: system-ui, sans-serif;
      font-size: 0.76rem;
      font-weight: 700;
      color: #1e293b;
      margin-bottom: 4px;
    }
    .badge-inline {
      display: inline-block;
      font-family: system-ui, sans-serif;
      font-size: 0.68rem;
      font-weight: 700;
      padding: 1px 6px;
      border-radius: 4px;
      margin-right: 4px;
    }
    .badge-inline.ni { background: #dcfce7; color: #166534; }
    .badge-inline.id { background: #ffedd5; color: #9a3412; }
    .badge-inline.cmp { background: #ede9fe; color: #5b21b6; }
    @media (max-width: 1040px) {
      .calc-grid, .cmp-grid { grid-template-columns: 1fr; }
    }
    .alert { padding: 10px 12px; border-radius: 9px; font-size: 0.82rem; display: none; }
    .alert.show { display: block; }
    .alert.error { background: #fef2f2; border: 1px solid #fecaca; color: #b91c1c; }
    .alert.warn { background: #fffbeb; border: 1px solid #fde68a; color: #92400e; }
    .hidden { display: none !important; }
    .spinner {
      width: 14px; height: 14px;
      border: 2px solid rgba(255,255,255,0.35);
      border-top-color: #ffffff;
      border-radius: 50%;
      animation: spin 0.7s linear infinite;
      display: none;
    }
    .btn-run.loading .spinner { display: inline-block; }
    @keyframes spin { to { transform: rotate(360deg); } }
    @media (max-width: 1040px) {
      .container { grid-template-columns: 1fr; }
      .sidebar { position: static; }
      .metrics-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .audio-grid { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <header class="topbar">
    <div>
      <div class="brand-title">High-Pass Filter (HPF) — Ideal vs Non-Ideal</div>
      <div class="brand-sub">Web Python — Perbandingan HPF Ideal (Brick-Wall) dan Non-Ideal (Orde-1 RC Modul 1)</div>
    </div>
    <span class="badge" id="statusBadge">Siap memproses</span>
  </header>

  <main class="container">
    <aside class="sidebar">
      <form id="hpfForm" class="card">
        <div class="card-kicker">1. Mode Grafik HPF</div>
        <div class="view-grid" role="group" aria-label="Mode Grafik">
          <button type="button" class="view-btn active" data-view="both">Bandingkan</button>
          <button type="button" class="view-btn" data-view="ideal">HPF Ideal</button>
          <button type="button" class="view-btn" data-view="nonideal">Non-Ideal</button>
        </div>

        <div class="card-kicker">2. Sumber Audio</div>
        <div class="mode-grid" role="group" aria-label="Sumber Audio">
          <button type="button" class="mode-btn active" data-mode="synthetic">Sintetis (Modul 1)</button>
          <button type="button" class="mode-btn" data-mode="local" id="btnModeLocal">File di Folder</button>
          <button type="button" class="mode-btn" data-mode="upload">Upload WAV/MP3</button>
          <button type="button" class="mode-btn" data-mode="default">Default (HPF.mp3)</button>
        </div>

        <div id="boxSynthetic" class="field">
          <div class="hint">Sinyal sintetis 3 dtk @ 8 kHz (150 Hz + 600 Hz + 2000 Hz + noise).</div>
        </div>
        <div id="boxDefault" class="field hidden">
          <div class="hint">Memuat <code>HPF.mp3</code> jika ada, atau fallback ke sinyal sintetis 8 kHz.</div>
        </div>
        <div id="boxUpload" class="field hidden">
          <label class="upload-box" for="audioFile">
            <span>Klik pilih file WAV / MP3</span>
            <span class="hint" id="uploadFileName" style="margin-top:0">Belum ada file dipilih</span>
            <input type="file" id="audioFile" name="audio_file" accept="audio/*,.wav,.mp3" />
          </label>
        </div>
        <div id="boxLocal" class="field hidden">
          <select id="localFileSelect" name="local_file"></select>
          <div class="hint">File audio di folder kerja / <code>assets/</code>.</div>
        </div>

        <div class="field">
          <div class="field-label">
            <label for="fcNumber">Frekuensi Cutoff (<code>fc</code>)</label>
            <div class="unit-input">
              <input type="number" id="fcNumber" name="fc" min="10" max="20000" step="10" value="1000" />
              <span>Hz</span>
            </div>
          </div>
          <input type="range" id="fcSlider" min="20" max="10000" step="10" value="1000" />
        </div>

        <div class="field">
          <div class="field-label">
            <label for="nTampil">Sampel Tabel (<code>N_TAMPIL</code>)</label>
            <div class="unit-input">
              <input type="number" id="nTampil" name="n_tampil" min="1" max="100" step="1" value="10" />
              <span>baris</span>
            </div>
          </div>
        </div>

        <button type="submit" id="btnRun" class="btn-run">
          <span class="spinner"></span>
          <span id="btnRunText">Jalankan HPF Ideal &amp; Non-Ideal</span>
        </button>
      </form>

      <section class="card">
        <div class="card-kicker">Rumus HPF (Modul 1 PSWD)</div>
        <div class="hint" style="font-weight:700;color:#c2410c;margin-bottom:5px">1. HPF Ideal (Brick-Wall, Non-Kausal)</div>
        <div class="calc-eq" style="padding:7px 9px;margin-bottom:8px">
          <div class="math-line compact">
            |<span class="mv">H</span><sub>ideal</sub>(<span class="mv">f</span>)| =
            <span class="mcases"><span class="mcases-brace">{</span><span class="mcases-rows">
              <span class="mcases-row"><span>0,</span><span><span class="mv">f</span> &lt; <span class="mv">f</span><sub>c</sub></span></span>
              <span class="mcases-row"><span>1,</span><span><span class="mv">f</span> &ge; <span class="mv">f</span><sub>c</sub></span></span>
            </span></span>
          </div>
          <div class="math-line compact">
            <span class="mv">h</span><sub>ideal</sub>[<span class="mv">n</span>] = &delta;[<span class="mv">n</span>] &minus;
            <span class="mfrac"><span class="mnum">sin(2&pi;<span class="mv">f</span><sub>c</sub><span class="mv">n</span>/<span class="mv">f</span><sub>s</sub>)</span><span class="mden">&pi;<span class="mv">n</span></span></span>
          </div>
        </div>
        <div class="hint" style="font-weight:700;color:#15803d;margin-bottom:5px">2. HPF Non-Ideal (Orde-1 RC, Kausal)</div>
        <div class="calc-eq" style="padding:7px 9px">
          <div class="math-line compact">
            <span class="mv">T</span><sub>s</sub> = <span class="mfrac"><span class="mnum">1</span><span class="mden"><span class="mv">f</span><sub>s</sub></span></span>,
            &nbsp;<span class="mv">RC</span> = <span class="mfrac"><span class="mnum">1</span><span class="mden">2&pi;<span class="mv">f</span><sub>c</sub></span></span>,
            &nbsp;&alpha; = <span class="mfrac"><span class="mnum"><span class="mv">RC</span></span><span class="mden"><span class="mv">RC</span> + <span class="mv">T</span><sub>s</sub></span></span>
          </div>
          <div class="math-line compact">
            <span class="mv">y</span>[<span class="mv">n</span>] = &alpha; &middot; (<span class="mv">y</span>[<span class="mv">n</span>&minus;1] + <span class="mv">x</span>[<span class="mv">n</span>] &minus; <span class="mv">x</span>[<span class="mv">n</span>&minus;1])
          </div>
        </div>
      </section>
    </aside>

    <section class="main">
      <div id="errorAlert" class="alert error"></div>
      <div id="warnAlert" class="alert warn"></div>

      <section class="card">
        <div class="card-title">
          <span>Ringkasan &amp; Perbandingan Metrik HPF</span>
          <span class="hint" id="activeFileLabel" style="margin-top:0">Menunggu proses...</span>
        </div>
        <div class="metrics-grid">
          <div class="metric">
            <div class="metric-label">Durasi &amp; Sampel</div>
            <div class="metric-val" id="mDurasi">-</div>
            <div class="metric-sub" id="mSampel">-</div>
          </div>
          <div class="metric">
            <div class="metric-label">Sampling (fs) &amp; Cutoff (fc)</div>
            <div class="metric-val" id="mFsFc">-</div>
            <div class="metric-sub" id="mNyquist">-</div>
          </div>
          <div class="metric">
            <div class="metric-label">Konstanta Non-Ideal</div>
            <div class="metric-val" id="mAlpha">-</div>
            <div class="metric-sub" id="mDtRc">-</div>
          </div>
          <div class="metric">
            <div class="metric-label">Engine Perhitungan</div>
            <div class="metric-val" id="mEngine">-</div>
            <div class="metric-sub" id="mRmsIn">RMS Asli: -</div>
          </div>
          <div class="metric orange" style="grid-column: span 2;">
            <div class="metric-label">HPF IDEAL (Brick-Wall, Non-Kausal)</div>
            <div class="metric-val" id="mIdealVal">-</div>
            <div class="metric-sub" id="mIdealSub">-</div>
          </div>
          <div class="metric green" style="grid-column: span 2;">
            <div class="metric-label">HPF NON-IDEAL (Orde-1 RC, Kausal)</div>
            <div class="metric-val" id="mNonIdealVal">-</div>
            <div class="metric-sub" id="mNonIdealSub">-</div>
          </div>
        </div>
      </section>

      <!-- Display Rumus & Substitusi Perhitungan Dinamis -->
      <section class="card" id="formulaDisplayCard">
        <div class="card-title">
          <span id="calcDisplayTitle">Display Rumus &amp; Perhitungan HPF (Mengikuti fc &amp; Sampel Tabel)</span>
          <span class="badge" id="calcModeBadge">Mode: Bandingkan (Ideal + Non-Ideal)</span>
        </div>

        <div id="calcNyquistBox" class="calc-banner">Menghitung parameter sampling &amp; Nyquist...</div>

        <div class="calc-grid" id="calcGrid">
          <div class="calc-panel ideal" id="calcIdealPanel">
            <div class="calc-panel-title">
              <span>1. Rumus &amp; Substitusi HPF IDEAL (Brick-Wall, Non-Kausal)</span>
            </div>
            <div id="calcIdealEq" class="calc-eq">-</div>
          </div>

          <div class="calc-panel nonideal" id="calcNonIdealPanel">
            <div class="calc-panel-title">
              <span>2. Rumus &amp; Substitusi HPF NON-IDEAL (Orde-1 RC, Kausal)</span>
            </div>
            <div id="calcNonIdealEq" class="calc-eq">-</div>
          </div>
        </div>

        <div class="calc-panel compare" id="calcComparePanel">
          <div class="calc-panel-title">
            <span>3. Perbandingan Langsung: HPF Ideal vs HPF Non-Ideal</span>
          </div>
          <div id="calcCompareEq" class="calc-eq">-</div>
        </div>

        <div class="card-title" style="margin-bottom:6px;font-size:0.86rem;">
          <span id="sampleEqTitle">4. Penjabaran Substitusi Rumus Per Sampel Tabel</span>
          <span class="hint" style="margin-top:0">Otomatis mengikuti nilai <code>fc</code> dan <code>N_TAMPIL</code></span>
        </div>
        <div id="sampleEqList" class="sample-eq-list"></div>
      </section>

      <section class="card">
        <div class="card-title">
          <span>Pemutar Audio: Asli vs HPF Ideal vs HPF Non-Ideal</span>
          <div style="display:flex;gap:6px;flex-wrap:wrap">
            <a id="btnDlIdeal" class="btn-outline" href="#" download="HPF_ideal.wav">Unduh Ideal WAV</a>
            <a id="btnDlNonIdeal" class="btn-outline" href="#" download="HPF_nonideal.wav">Unduh Non-Ideal WAV</a>
          </div>
        </div>
        <div class="audio-grid">
          <div class="audio-box">
            <div class="audio-box-head"><span>1. Audio Asli x(t)</span><span class="hint" style="margin-top:0">Input</span></div>
            <audio id="audioOrig" controls preload="metadata"></audio>
          </div>
          <div class="audio-box ideal">
            <div class="audio-box-head"><span>2. HPF Ideal</span><span class="hint" style="margin-top:0">Brick-Wall</span></div>
            <audio id="audioIdeal" controls preload="metadata"></audio>
          </div>
          <div class="audio-box nonideal">
            <div class="audio-box-head"><span>3. HPF Non-Ideal</span><span class="hint" style="margin-top:0">Orde-1 RC</span></div>
            <audio id="audioNonIdeal" controls preload="metadata"></audio>
          </div>
        </div>
      </section>

      <section class="card">
        <div class="card-title">
          <span>Grafik 3 Panel: Waveform, Spektrum FFT &amp; Respon |H(f)|</span>
          <a id="btnOpenPlot" class="btn-outline" href="#" target="_blank" rel="noopener">Buka Gambar Penuh</a>
        </div>
        <div class="plot-wrap">
          <img id="plotImg" alt="Grafik HPF Ideal vs Non-Ideal" />
        </div>
      </section>

      <section class="card">
        <div class="card-title">
          <span id="tableTitle">Perhitungan Step-by-Step</span>
          <span class="hint" style="margin-top:0">Perbandingan sampel <code>y_NonIdeal[n]</code> vs <code>y_Ideal[n]</code></span>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>n</th>
                <th>x[n]</th>
                <th>x[n-1]</th>
                <th>y_ni[n-1]</th>
                <th>y_NonIdeal[n]</th>
                <th>y_Ideal[n]</th>
                <th>|Selisih|</th>
              </tr>
            </thead>
            <tbody id="stepTableBody"></tbody>
          </table>
        </div>
      </section>

      <section class="card">
        <div class="card-title">
          <span>Output Teks Console</span>
          <button type="button" id="btnCopyConsole" class="btn-outline">Salin Output</button>
        </div>
        <div id="consoleOutput" class="console-box">Memuat hasil...</div>
      </section>
    </section>
  </main>

  <script>
    const state = { sourceMode: "synthetic", viewMode: "both" };
    const els = {
      form: document.getElementById("hpfForm"),
      modeBtns: document.querySelectorAll(".mode-btn"),
      viewBtns: document.querySelectorAll(".view-btn"),
      btnModeLocal: document.getElementById("btnModeLocal"),
      boxDefault: document.getElementById("boxDefault"),
      boxSynthetic: document.getElementById("boxSynthetic"),
      boxUpload: document.getElementById("boxUpload"),
      boxLocal: document.getElementById("boxLocal"),
      audioFile: document.getElementById("audioFile"),
      uploadFileName: document.getElementById("uploadFileName"),
      localFileSelect: document.getElementById("localFileSelect"),
      fcNumber: document.getElementById("fcNumber"),
      fcSlider: document.getElementById("fcSlider"),
      nTampil: document.getElementById("nTampil"),
      btnRun: document.getElementById("btnRun"),
      btnRunText: document.getElementById("btnRunText"),
      statusBadge: document.getElementById("statusBadge"),
      errorAlert: document.getElementById("errorAlert"),
      warnAlert: document.getElementById("warnAlert"),
      activeFileLabel: document.getElementById("activeFileLabel"),
      mDurasi: document.getElementById("mDurasi"),
      mSampel: document.getElementById("mSampel"),
      mFsFc: document.getElementById("mFsFc"),
      mNyquist: document.getElementById("mNyquist"),
      mAlpha: document.getElementById("mAlpha"),
      mDtRc: document.getElementById("mDtRc"),
      mEngine: document.getElementById("mEngine"),
      mRmsIn: document.getElementById("mRmsIn"),
      mIdealVal: document.getElementById("mIdealVal"),
      mIdealSub: document.getElementById("mIdealSub"),
      mNonIdealVal: document.getElementById("mNonIdealVal"),
      mNonIdealSub: document.getElementById("mNonIdealSub"),
      audioOrig: document.getElementById("audioOrig"),
      audioIdeal: document.getElementById("audioIdeal"),
      audioNonIdeal: document.getElementById("audioNonIdeal"),
      btnDlIdeal: document.getElementById("btnDlIdeal"),
      btnDlNonIdeal: document.getElementById("btnDlNonIdeal"),
      plotImg: document.getElementById("plotImg"),
      btnOpenPlot: document.getElementById("btnOpenPlot"),
      tableTitle: document.getElementById("tableTitle"),
      stepTableBody: document.getElementById("stepTableBody"),
      calcDisplayTitle: document.getElementById("calcDisplayTitle"),
      calcModeBadge: document.getElementById("calcModeBadge"),
      calcNyquistBox: document.getElementById("calcNyquistBox"),
      calcGrid: document.getElementById("calcGrid"),
      calcIdealPanel: document.getElementById("calcIdealPanel"),
      calcNonIdealPanel: document.getElementById("calcNonIdealPanel"),
      calcComparePanel: document.getElementById("calcComparePanel"),
      calcIdealEq: document.getElementById("calcIdealEq"),
      calcNonIdealEq: document.getElementById("calcNonIdealEq"),
      calcCompareEq: document.getElementById("calcCompareEq"),
      sampleEqTitle: document.getElementById("sampleEqTitle"),
      sampleEqList: document.getElementById("sampleEqList"),
      consoleOutput: document.getElementById("consoleOutput"),
      btnCopyConsole: document.getElementById("btnCopyConsole"),
    };

    function setMode(mode) {
      state.sourceMode = mode;
      els.modeBtns.forEach((b) => b.classList.toggle("active", b.dataset.mode === mode));
      els.boxDefault.classList.toggle("hidden", mode !== "default");
      els.boxSynthetic.classList.toggle("hidden", mode !== "synthetic");
      els.boxUpload.classList.toggle("hidden", mode !== "upload");
      els.boxLocal.classList.toggle("hidden", mode !== "local");
    }

    els.modeBtns.forEach((b) => b.addEventListener("click", () => setMode(b.dataset.mode)));
    els.viewBtns.forEach((b) => b.addEventListener("click", () => {
      state.viewMode = b.dataset.view;
      els.viewBtns.forEach((v) => v.classList.toggle("active", v.dataset.view === state.viewMode));
      runProcess();
    }));

    els.fcSlider.addEventListener("input", () => { els.fcNumber.value = els.fcSlider.value; });
    els.fcNumber.addEventListener("input", () => {
      const v = Number(els.fcNumber.value);
      if (!Number.isNaN(v)) els.fcSlider.value = Math.min(10000, Math.max(20, v));
    });
    els.audioFile.addEventListener("change", () => {
      const f = els.audioFile.files[0];
      els.uploadFileName.textContent = f ? `${f.name} (${(f.size / 1024).toFixed(1)} KB)` : "Belum ada file dipilih";
    });
    els.btnCopyConsole.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(els.consoleOutput.textContent);
        els.btnCopyConsole.textContent = "Tersalin!";
        setTimeout(() => (els.btnCopyConsole.textContent = "Salin Output"), 1500);
      } catch (_) {}
    });

    function showError(msg) { els.errorAlert.textContent = msg; els.errorAlert.classList.toggle("show", Boolean(msg)); }
    function showWarn(msg) { els.warnAlert.textContent = msg; els.warnAlert.classList.toggle("show", Boolean(msg)); }
    function setLoading(loading) {
      els.btnRun.disabled = loading;
      els.btnRun.classList.toggle("loading", loading);
      els.btnRunText.textContent = loading ? "Memproses HPF..." : "Jalankan HPF Ideal & Non-Ideal";
      els.statusBadge.textContent = loading ? "Sedang menghitung..." : "Selesai";
    }

    async function loadLocalFiles() {
      try {
        const res = await fetch("/api/local-files");
        const data = await res.json();
        const files = data.files || [];
        els.localFileSelect.innerHTML = "";
        if (files.length === 0) {
          els.btnModeLocal.disabled = true;
          els.btnModeLocal.style.opacity = "0.5";
        } else {
          files.forEach((f) => {
            const opt = document.createElement("option");
            opt.value = f.path;
            opt.textContent = `${f.label} (${f.size_kb} KB)`;
            els.localFileSelect.appendChild(opt);
          });
        }
      } catch (_) {}
    }

    function fmtPct(v) { return (v === null || v === undefined || Number.isNaN(v)) ? "N/A" : `${Number(v).toFixed(2)}%`; }

    function renderResult(d) {
      els.activeFileLabel.textContent = `File: ${d.file_name}`;
      els.mDurasi.textContent = `${Number(d.durasi).toFixed(2)} detik`;
      els.mSampel.textContent = `${Number(d.jumlah_sampel).toLocaleString("id-ID")} sampel`;
      els.mFsFc.textContent = `${d.fs} Hz / ${d.fc} Hz`;
      els.mNyquist.textContent = `Nyquist (fs/2) = ${d.nyquist} Hz`;
      els.mAlpha.textContent = `alpha = ${d.alpha}`;
      els.mDtRc.textContent = `dt = ${d.dt} s | RC = ${d.rc} s`;
      els.mEngine.textContent = d.engine;
      els.mRmsIn.textContent = `RMS Input: ${d.rms_in}`;

      els.mIdealVal.textContent = `Redam < ${d.fc} Hz: ${fmtPct(d.redaman_low_ideal)}  |  Lolos >= ${d.fc} Hz: ${fmtPct(d.lolos_high_ideal)}`;
      els.mIdealSub.textContent = `RMS Output Ideal: ${d.rms_ideal} (transisi tegak lurus 0 Hz)`;

      els.mNonIdealVal.textContent = `Redam < ${d.fc} Hz: ${fmtPct(d.redaman_low_nonideal)}  |  Lolos >= ${d.fc} Hz: ${fmtPct(d.lolos_high_nonideal)}`;
      els.mNonIdealSub.textContent = `RMS Output Non-Ideal: ${d.rms_nonideal} (roll-off -6 dB/oktaf)`;

      showWarn(d.nyquist && d.fc >= d.nyquist ? `Catatan: fc (${d.fc} Hz) >= Nyquist (${d.nyquist} Hz).` : "");

      els.audioOrig.src = d.urls.original_audio;
      els.audioIdeal.src = d.urls.ideal_audio;
      els.audioNonIdeal.src = d.urls.nonideal_audio;
      els.audioOrig.load();
      els.audioIdeal.load();
      els.audioNonIdeal.load();
      els.btnDlIdeal.href = d.urls.download_ideal;
      els.btnDlNonIdeal.href = d.urls.download_nonideal;
      els.plotImg.src = d.urls.plot;
      els.btnOpenPlot.href = d.urls.plot;

      els.tableTitle.textContent = `Perhitungan Step-by-Step (n = ${d.start}..${d.end}, ${d.n_tampil} baris)`;
      els.stepTableBody.innerHTML = d.rows.map((r) => `<tr>
        <td>${r.n}</td><td>${r.x_n}</td><td>${r.x_prev}</td><td>${r.y_prev}</td>
        <td class="col-ni">${r.y_nonideal}</td><td class="col-id">${r.y_ideal}</td><td>${r.diff}</td>
      </tr>`).join("");

      // === RENDER DISPLAY RUMUS & SUBSTITUSI DINAMIS (NOTASI MATEMATIKA) ===
      const frac = (num, den) => `<span class="mfrac"><span class="mnum">${num}</span><span class="mden">${den}</span></span>`;
      const modeNames = {
        both: "Mode: Bandingkan (Ideal + Non-Ideal)",
        ideal: "Mode: HPF Ideal Saja",
        nonideal: "Mode: HPF Non-Ideal Saja",
      };
      const vm = d.view_mode || state.viewMode || "both";
      const showIdeal = vm === "both" || vm === "ideal";
      const showNonIdeal = vm === "both" || vm === "nonideal";
      const showCompare = vm === "both";
      const c = d.calc || {};

      els.calcDisplayTitle.textContent = `Display Rumus & Perhitungan HPF (fc = ${d.fc} Hz, ${d.n_tampil} sampel tabel)`;
      els.calcModeBadge.textContent = modeNames[vm] || modeNames.both;
      els.calcIdealPanel.classList.toggle("hidden", !showIdeal);
      els.calcNonIdealPanel.classList.toggle("hidden", !showNonIdeal);
      els.calcComparePanel.classList.toggle("hidden", !showCompare);
      els.calcGrid.classList.toggle("single-col", !(showIdeal && showNonIdeal));

      const nyqOk = d.fc < d.nyquist;
      els.calcNyquistBox.innerHTML = `
        <div class="math-sec" style="color:#1e3a8a">Parameter Sampling &amp; Kriteria Nyquist (Modul 1 Pers. 1.28–1.31)</div>
        <div class="math-line">
          <span class="mv">T</span><sub>s</sub> = ${frac("1", '<span class="mv">f</span><sub>s</sub>')} = ${frac("1", d.fs)} = <span class="mval">${d.dt} s</span>
          &nbsp;&nbsp;|&nbsp;&nbsp;
          <span class="mv">f</span><sub>Nyquist</sub> = ${frac('<span class="mv">f</span><sub>s</sub>', "2")} = ${frac(d.fs, "2")} = <span class="mval">${d.nyquist} Hz</span>
          &nbsp;&nbsp;|&nbsp;&nbsp;
          <span class="mv">f</span><sub>c</sub> = <span class="mval">${d.fc} Hz</span>
          ${nyqOk
            ? `&lt; ${d.nyquist} Hz &nbsp;<span class="mval ok">(&#10003; Memenuhi f<sub>s</sub> &ge; 2f<sub>c</sub>)</span>`
            : `&ge; ${d.nyquist} Hz &nbsp;<span class="mval bad">(&#9888; Melanggar Nyquist)</span>`}
        </div>`;

      const hChips = (c.h_ideal_pts || [])
        .map((p) => `<span class="mchip${p.n < 0 ? " hl" : ""}"><span class="mv">h</span>[${p.n >= 0 ? "+" + p.n : p.n}] = ${p.val}</span>`)
        .join("");

      els.calcIdealEq.innerHTML = `
        <div class="math-sec">A. Domain Frekuensi (${c.ideal_method || "FFT"})</div>
        <div class="math-line">
          |<span class="mv">H</span><sub>ideal</sub>(<span class="mv">f</span>)| =
          <span class="mcases"><span class="mcases-brace">{</span><span class="mcases-rows">
            <span class="mcases-row"><span>0,</span><span><span class="mv">f</span> &lt; <b>${d.fc} Hz</b></span></span>
            <span class="mcases-row"><span>1,</span><span><span class="mv">f</span> &ge; <b>${d.fc} Hz</b></span></span>
          </span></span>
        </div>
        <div class="math-line">
          &Delta;<span class="mv">f</span> = ${frac('<span class="mv">f</span><sub>s</sub>', '<span class="mv">N</span><sub>fft</sub>')}
          = ${frac(d.fs, c.n_fft_ideal)} = <span class="mval id">${c.df_ideal} Hz</span>
          &nbsp;,&nbsp;&nbsp;
          <span class="mv">k</span><sub>c</sub> = &lceil;${frac(d.fc, c.df_ideal)}&rceil; = <span class="mval id">${c.k_cutoff}</span>
        </div>
        <div class="math-line">
          <span class="mv">Y</span><sub>ideal</sub>[<span class="mv">k</span>] = <span class="mv">X</span>[<span class="mv">k</span>] &middot; <span class="mv">H</span><sub>ideal</sub>[<span class="mv">k</span>]
          &nbsp;&rArr;&nbsp;
          <span class="mv">y</span><sub>ideal</sub>[<span class="mv">n</span>] = <span class="mfn">IFFT</span>(<span class="mv">Y</span><sub>ideal</sub>[<span class="mv">k</span>])
        </div>

        <div class="math-sec">B. Respons Impuls Teoretis (Modul 1 Pers. 1.10)</div>
        <div class="math-line">
          <span class="mv">f</span><sub>cn</sub> = ${frac('<span class="mv">f</span><sub>c</sub>', '<span class="mv">f</span><sub>s</sub>')}
          = ${frac(d.fc, d.fs)} = <span class="mval id">${c.fcn}</span>
        </div>
        <div class="math-line">
          <span class="mv">h</span><sub>ideal</sub>[<span class="mv">n</span>] = &delta;[<span class="mv">n</span>] &minus;
          ${frac(`sin(2&pi; &middot; ${c.fcn} &middot; <span class="mv">n</span>)`, '&pi;<span class="mv">n</span>')}
        </div>
        <div class="mchip-row">${hChips}</div>
        <div class="math-note">Nilai tersorot pada <b>n &lt; 0</b> (h[&minus;1] &ne; 0) membuktikan HPF Ideal bersifat <b>Non-Kausal</b>.</div>

        <div class="math-sec">C. Evaluasi Energi Spektral (f<sub>c</sub> = ${d.fc} Hz)</div>
        <div class="math-line">
          Redam (&lt; ${d.fc} Hz) = <span class="mval id">${fmtPct(d.redaman_low_ideal)}</span>
          &nbsp;&nbsp;|&nbsp;&nbsp;
          Lolos (&ge; ${d.fc} Hz) = <span class="mval id">${fmtPct(d.lolos_high_ideal)}</span>
        </div>`;

      els.calcNonIdealEq.innerHTML = `
        <div class="math-sec">A. Konstanta Waktu RC &amp; Koefisien &alpha;</div>
        <div class="math-line">
          <span class="mv">RC</span> = ${frac("1", '2&pi;<span class="mv">f</span><sub>c</sub>')}
          = ${frac("1", `2&pi; &middot; ${d.fc}`)} = <span class="mval ni">${d.rc} s</span>
        </div>
        <div class="math-line">
          &alpha; = ${frac('<span class="mv">RC</span>', '<span class="mv">RC</span> + <span class="mv">T</span><sub>s</sub>')}
          = ${frac(d.rc, `${d.rc} + ${d.dt}`)} = <span class="mval ni">${d.alpha}</span>
        </div>

        <div class="math-sec">B. Fungsi Transfer H(z) &amp; Respon |H(f)| (Modul 1 Bag. 1.2.1d)</div>
        <div class="math-line">
          <span class="mv">H</span>(<span class="mv">z</span>) = ${frac('<span class="mv">Y</span>(<span class="mv">z</span>)', '<span class="mv">X</span>(<span class="mv">z</span>)')}
          = ${frac(`${d.alpha}(1 &minus; <span class="mv">z</span><sup>&minus;1</sup>)`, `1 &minus; ${d.alpha}<span class="mv">z</span><sup>&minus;1</sup>`)}
        </div>
        <table class="mini-resp-table">
          <thead><tr><th>Titik Frekuensi</th><th>Frekuensi (Hz)</th><th>Gain |H(f)|</th><th>Magnitudo (dB)</th></tr></thead>
          <tbody>
            <tr><td>0.5 &middot; f<sub>c</sub> (Stopband)</td><td>${c.f_test_low} Hz</td><td><b>${c.mag_low}</b></td><td>${c.db_low} dB</td></tr>
            <tr><td>f<sub>c</sub> (Cutoff)</td><td>${c.f_test_cut} Hz</td><td><b>${c.mag_cut}</b></td><td>${c.db_cut} dB</td></tr>
            <tr><td>2 &middot; f<sub>c</sub> (Passband)</td><td>${c.f_test_high} Hz</td><td><b>${c.mag_high}</b></td><td>${c.db_high} dB</td></tr>
          </tbody>
        </table>

        <div class="math-sec">C. Persamaan Selisih (Kausal, Rekursif — Modul 1 Bag. 1.2.1c)</div>
        <div class="math-line">
          <span class="mv">y</span>[<span class="mv">n</span>] = <span class="mval ni">${d.alpha}</span> &middot;
          (<span class="mv">y</span>[<span class="mv">n</span>&minus;1] + <span class="mv">x</span>[<span class="mv">n</span>] &minus; <span class="mv">x</span>[<span class="mv">n</span>&minus;1])
        </div>
        <div class="math-line">
          Redam (&lt; ${d.fc} Hz) = <span class="mval ni">${fmtPct(d.redaman_low_nonideal)}</span>
          &nbsp;&nbsp;|&nbsp;&nbsp;
          Lolos (&ge; ${d.fc} Hz) = <span class="mval ni">${fmtPct(d.lolos_high_nonideal)}</span>
        </div>`;

      const dStop = (d.redaman_low_ideal !== null && d.redaman_low_nonideal !== null)
        ? (d.redaman_low_ideal - d.redaman_low_nonideal).toFixed(2) + "%" : "N/A";
      const dPass = (d.lolos_high_ideal !== null && d.lolos_high_nonideal !== null)
        ? (d.lolos_high_ideal - d.lolos_high_nonideal).toFixed(2) + "%" : "N/A";
      const dRms = (Number(d.rms_ideal) - Number(d.rms_nonideal)).toFixed(5);

      els.calcCompareEq.innerHTML = `
        <div class="cmp-grid">
          <div class="cmp-item">
            <div class="cmp-item-lbl">&Delta; Redaman Stopband (f &lt; ${d.fc} Hz)</div>
            <div class="math-line compact">${fmtPct(d.redaman_low_ideal)} &minus; ${fmtPct(d.redaman_low_nonideal)} = <span class="mval cmp">${dStop}</span></div>
          </div>
          <div class="cmp-item">
            <div class="cmp-item-lbl">&Delta; Energi Passband (f &ge; ${d.fc} Hz)</div>
            <div class="math-line compact">${fmtPct(d.lolos_high_ideal)} &minus; ${fmtPct(d.lolos_high_nonideal)} = <span class="mval cmp">${dPass}</span></div>
          </div>
          <div class="cmp-item">
            <div class="cmp-item-lbl">&Delta; RMS Output (Ideal &minus; Non-Ideal)</div>
            <div class="math-line compact">${d.rms_ideal} &minus; ${d.rms_nonideal} = <span class="mval cmp">${dRms}</span></div>
          </div>
          <div class="cmp-item">
            <div class="cmp-item-lbl">Deviasi ${d.n_tampil} Sampel Tabel (n = ${d.start}..${d.end})</div>
            <div class="math-line compact">
              MAE = ${frac("1", d.n_tampil)}&sum;|<span class="mv">y</span><sub>ni</sub> &minus; <span class="mv">y</span><sub>id</sub>| = <span class="mval cmp">${c.mae_table}</span>
              &nbsp;|&nbsp; Max = <span class="mval cmp">${c.max_diff_table}</span>
            </div>
          </div>
        </div>`;

      els.sampleEqTitle.textContent = `4. Penjabaran Substitusi Rumus Per Sampel Tabel (n = ${d.start}..${d.end}, ${d.n_tampil} baris)`;
      els.sampleEqList.innerHTML = d.rows.map((r) => {
        const lines = [];
        if (showNonIdeal) {
          lines.push(
            `<div class="math-line compact">` +
            `<span class="badge-inline ni">Non-Ideal</span>` +
            `<span class="mv">y</span><sub>ni</sub>[${r.n}] = ${d.alpha} &times; ((${r.y_prev}) + (${r.x_n}) &minus; (${r.x_prev})) = ${d.alpha} &times; (${r.inner_sum}) = <span class="mval ni">${r.y_nonideal}</span>` +
            `</div>`
          );
        }
        if (showIdeal) {
          lines.push(
            `<div class="math-line compact">` +
            `<span class="badge-inline id">Ideal</span>` +
            `<span class="mv">y</span><sub>id</sub>[${r.n}] = <span class="mfn">IFFT</span>(<span class="mv">X</span>[<span class="mv">k</span>] &middot; <span class="mv">H</span><sub>ideal</sub>[<span class="mv">k</span>; <span class="mv">f</span><sub>c</sub>=${d.fc} Hz])[${r.n}] = <span class="mval id">${r.y_ideal}</span>` +
            `</div>`
          );
        }
        if (showCompare) {
          lines.push(
            `<div class="math-line compact">` +
            `<span class="badge-inline cmp">Banding</span>` +
            `|<span class="mv">y</span><sub>ni</sub>[${r.n}] &minus; <span class="mv">y</span><sub>id</sub>[${r.n}]| = |(${r.y_nonideal}) &minus; (${r.y_ideal})| = <span class="mval cmp">${r.diff}</span>` +
            `</div>`
          );
        }
        return `<div class="sample-eq-item"><div class="sample-eq-head">Sampel n = ${r.n} &nbsp;(x[${r.n}] = ${r.x_n})</div>${lines.join("")}</div>`;
      }).join("");

      els.consoleOutput.textContent = d.console_output;
    }

    async function runProcess() {
      showError("");
      if (state.sourceMode === "upload" && (!els.audioFile.files || !els.audioFile.files.length)) {
        showError("Silakan pilih file audio terlebih dahulu.");
        return;
      }
      const fd = new FormData();
      fd.append("source_mode", state.sourceMode);
      fd.append("view_mode", state.viewMode);
      fd.append("fc", els.fcNumber.value || "1000");
      fd.append("n_tampil", els.nTampil.value || "10");
      if (state.sourceMode === "upload") fd.append("audio_file", els.audioFile.files[0]);
      if (state.sourceMode === "local") fd.append("local_file", els.localFileSelect.value);

      setLoading(true);
      try {
        const res = await fetch("/api/process", { method: "POST", body: fd });
        const data = await res.json();
        if (!res.ok || data.error) throw new Error(data.error || "Gagal memproses.");
        renderResult(data);
        els.statusBadge.textContent = `Aktif • fs=${data.fs} Hz, fc=${data.fc} Hz`;
      } catch (err) {
        showError(err.message || String(err));
        els.statusBadge.textContent = "Gagal memproses";
      } finally {
        setLoading(false);
      }
    }

    els.form.addEventListener("submit", (e) => { e.preventDefault(); runProcess(); });
    (async () => { await loadLocalFiles(); await runProcess(); })();
  </script>
</body>
</html>
"""


# ==============================================================================
# SERVER HTTP & HELPER
# ==============================================================================

def _safe_float(val):
    f = float(val)
    return None if (math.isnan(f) or math.isinf(f)) else f


def _sanitize_filename(filename: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", os.path.basename(filename or "audio.wav"))
    return cleaned or "audio.wav"


def list_local_audio_files() -> list:
    found = []
    seen = set()
    skip = {"HPF_filtered.wav", "HPF_ideal.wav", "HPF_nonideal.wav"}
    skip_suffixes = ("_hpf_ideal.wav", "_hpf_input.wav", "_hpf_nonideal_fir.wav", "_hpf_nonideal_iir.wav")
    for folder in (BASE_DIR, os.path.join(BASE_DIR, "assets")):
        if not os.path.isdir(folder):
            continue
        for entry in sorted(os.listdir(folder)):
            if entry in skip or entry.lower().endswith(skip_suffixes):
                continue
            full_path = os.path.join(folder, entry)
            if not os.path.isfile(full_path):
                continue
            if os.path.splitext(entry)[1].lower() in AUDIO_EXTENSIONS:
                rel = os.path.relpath(full_path, BASE_DIR)
                if rel not in seen:
                    seen.add(rel)
                    found.append({"label": rel, "path": rel, "size_kb": round(os.path.getsize(full_path) / 1024, 1)})
    return found


def parse_multipart(content_type: str, body: bytes):
    header = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8")
    msg = BytesParser(policy=email_default_policy).parsebytes(header + body)
    fields, files = {}, {}
    if msg.is_multipart():
        for part in msg.iter_parts():
            name = part.get_param("name", header="content-disposition")
            filename = part.get_param("filename", header="content-disposition")
            if not name:
                continue
            payload = part.get_payload(decode=True) or b""
            if filename is not None:
                files[name] = (_sanitize_filename(filename), payload)
            else:
                fields[name] = payload.decode("utf-8", errors="replace")
    return fields, files


class HPFRequestHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        sys.stderr.write(f"[HPF-Web] {self.address_string()} - {format % args}\n")

    def _send_json(self, code: int, payload: dict):
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _send_bytes(self, data: bytes, content_type: str, download_name: str = None):
        total = len(data)
        range_header = self.headers.get("Range")
        if range_header and range_header.startswith("bytes="):
            try:
                spec = range_header.replace("bytes=", "", 1).split(",")[0].strip()
                s_str, e_str = spec.split("-", 1)
                start = max(0, min(int(s_str) if s_str else 0, total - 1))
                end = max(start, min(int(e_str) if e_str else total - 1, total - 1))
                chunk = data[start:end + 1]
                self.send_response(206)
                self.send_header("Content-Type", content_type)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)
                return
            except Exception:
                pass
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(total))
        self.send_header("Cache-Control", "no-store")
        if download_name:
            self.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/api/local-files":
            self._send_json(200, {"files": list_local_audio_files()})
            return

        if path.startswith("/media/"):
            parts = path.strip("/").split("/")
            if len(parts) == 3:
                _, run_id, media_name = parts
                entry = MEDIA_CACHE.get(run_id)
                if entry and media_name in entry:
                    self._send_bytes(*entry[media_name])
                    return
            self._send_json(404, {"error": "Media tidak ditemukan."})
            return

        if path.startswith("/download/"):
            parts = path.strip("/").split("/")
            if len(parts) == 3:
                _, run_id, filename = parts
                entry = MEDIA_CACHE.get(run_id)
                key = "ideal.wav" if "ideal" in filename.lower() and "non" not in filename.lower() else "nonideal.wav"
                if entry and key in entry:
                    data, ctype = entry[key]
                    self._send_bytes(data, ctype, download_name=_sanitize_filename(filename))
                    return
            self._send_json(404, {"error": "File unduhan tidak ditemukan."})
            return

        self._send_json(404, {"error": "Endpoint tidak ditemukan."})

    def do_POST(self):
        if urlparse(self.path).path != "/api/process":
            self._send_json(404, {"error": "Endpoint tidak ditemukan."})
            return
        temp_dir = None
        try:
            length = int(self.headers.get("Content-Length", "0"))
            ctype = self.headers.get("Content-Type", "")
            raw = self.rfile.read(length)
            if "multipart/form-data" in ctype:
                fields, files = parse_multipart(ctype, raw)
            elif "application/json" in ctype:
                fields, files = json.loads(raw.decode("utf-8") or "{}"), {}
            else:
                fields, files = {}, {}

            source_mode = str(fields.get("source_mode", "synthetic")).strip()
            view_mode = str(fields.get("view_mode", "both")).strip()
            fc = float(fields.get("fc", 1000.0))
            n_tampil = int(fields.get("n_tampil", 10))
            if fc <= 0:
                raise ValueError("Frekuensi cutoff (fc) harus > 0 Hz.")
            if not (1 <= n_tampil <= 1000):
                raise ValueError("N_TAMPIL harus antara 1 sampai 1000.")

            display_label = None
            if source_mode == "upload":
                if "audio_file" not in files or not files["audio_file"][1]:
                    raise ValueError("File audio belum diunggah.")
                orig_name, fbytes = files["audio_file"]
                temp_dir = tempfile.mkdtemp(prefix="hpf_web_")
                file_input = os.path.join(temp_dir, orig_name)
                with open(file_input, "wb") as f_out:
                    f_out.write(fbytes)
                display_label = orig_name
            elif source_mode == "local":
                req = str(fields.get("local_file", "")).strip()
                allowed = {item["path"] for item in list_local_audio_files()}
                if req not in allowed:
                    raise ValueError("File audio lokal tidak valid.")
                file_input = os.path.join(BASE_DIR, req)
                display_label = req
            elif source_mode == "synthetic":
                file_input = "__HPF_SINTETIS_DUMMY__.wav"
            else:
                file_input = "HPF.mp3"

            result = jalankan_hpf(file_input, fc, n_tampil, view_mode=view_mode, display_label=display_label)
            self._send_json(200, result)
        except Exception as exc:
            self._send_json(400, {"error": str(exc)})
        finally:
            if temp_dir and os.path.isdir(temp_dir):
                shutil.rmtree(temp_dir, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description="Web server HPF Ideal vs Non-Ideal.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    os.chdir(BASE_DIR)
    server = ThreadingHTTPServer((args.host, args.port), HPFRequestHandler)
    url = f"http://{args.host}:{args.port}"
    print("=" * 72)
    print(f"Web HPF (Ideal vs Non-Ideal) aktif di: {url}")
    print(f"Engine aktif: {'SciPy + Matplotlib' if HAS_SCIPY_STACK else 'Pure Python Stdlib (Dari Nol)'}")
    print("Tekan Ctrl+C untuk menghentikan server.")
    print("=" * 72)

    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer dihentikan.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
