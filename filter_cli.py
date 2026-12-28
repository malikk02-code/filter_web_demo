#!/usr/bin/env python3
"""
================================================================================
FILTER AUDIO DIGITAL DARI NOL (COMMAND LINE / TANPA GUI)
Filter Ideal (Brick-Wall) vs Filter Non-Ideal (FIR Konvolusi & IIR Persamaan Selisih)
================================================================================
Mengadaptasi langsung rumus dan struktur algoritma dari:
  MODUL I PSWD — ADC, DAC, Sinyal dan Sistem
  (Laboratorium Pengolahan Sinyal Digital, Telkom University)

100% Python Standard Library (tanpa numpy, scipy, librosa, atau matplotlib).
Semua operasi DSP ditulis dari nol:
  1. Unit impuls delta(n) [Pers. 1.10] & sinyal sinusoidal diskrit [Pers. 1.18]
  2. Sampling & verifikasi Kriteria Nyquist fs >= 2*fmax [Pers. 1.27 - 1.31]
  3. Kuantisasi & Encoding ADC n-bit [Pers. 1.32 - 1.34]
  4. Operasi pergeseran sinyal [Pers. 1.20], penguatan & penjumlahan [Hal. 30-31]
  5. Konvolusi diskrit manual persis loop Modul 1 [Pers. 1.21, Hal. 28]
  6. FFT / IFFT Cooley-Tukey Radix-2 dari nol
  7. Filter Ideal (Non-Kausal, Brick-Wall) vs Filter Non-Ideal (Kausal):
     - Non-Ideal FIR (Non-Rekursif, Windowed-Sinc via Konvolusi)
     - Non-Ideal IIR (Rekursif, Persamaan Selisih RC Digital Orde-N)

Cara menjalankan:
  Mode interaktif (menu CLI):
      python3 filter_cli.py

  Mode argumen langsung:
      python3 filter_cli.py --input assets/billie-jean-michael-jackson-lyrics_4nUvIRKY.wav \\
                            --type hpf --fc 1000 --fir-order 64 --iir-order 1 --duration 5

      python3 filter_cli.py --synthetic --type lpf --fc 500 --bits 8
      python3 filter_cli.py --synthetic --type bpf --f1 300 --f2 1500
      python3 filter_cli.py --synthetic --type bsf --f1 400 --f2 1200
================================================================================
"""

import argparse
import array
import math
import os
import sys
import time
import wave

TWO_PI = 2.0 * math.pi


# ==============================================================================
# BAGIAN 1: PRIMITIF DSP MODUL 1 PSWD (DARI NOL)
# ==============================================================================

def unit_impuls(n: int) -> float:
    """Persamaan (1.10) Modul 1: delta(n) = 1 jika n == 0, selain itu 0."""
    return 1.0 if n == 0 else 0.0


def unit_step(n: int) -> float:
    """Persamaan (1.12) Modul 1: u(n) = 1 jika n >= 0, selain itu 0."""
    return 1.0 if n >= 0 else 0.0


def buat_sinusoidal_diskrit(amp: float, freq: float, fs: int, durasi: float, theta: float = 0.0) -> list[float]:
    """
    Persamaan (1.18) & (1.28)-(1.30) Modul 1:
        x(n) = A * sin(2 * pi * f * n * Ts + theta), dengan Ts = 1 / fs
    """
    ts = 1.0 / fs
    n_samples = int(fs * durasi)
    return [amp * math.sin(TWO_PI * freq * n * ts + theta) for n in range(n_samples)]


def buat_sinyal_uji_sintetis(fs: int = 8000, durasi: float = 2.0) -> tuple[list[float], list[tuple[float, float]]]:
    """
    Membuat sinyal uji gabungan multi-frekuensi memakai Persamaan (1.18) dan
    penjumlahan sinyal (Modul 1 hal. 31: x3 = x1 + x2).
    Default fs = 8000 Hz mengikuti Modul 1 hal. 29-30 (suara manusia maks 4000 Hz).
    """
    komponen = [
        (0.40, 150.0),   # Frekuensi rendah (bass)
        (0.30, 800.0),   # Frekuensi menengah-bawah
        (0.25, 2200.0),  # Frekuensi menengah-tinggi
        (0.20, 3400.0),  # Frekuensi tinggi (masih < fs/2 = 4000 Hz)
    ]
    n_samples = int(fs * durasi)
    x = [0.0] * n_samples
    for amp, freq in komponen:
        if freq < fs / 2.0:
            s = buat_sinusoidal_diskrit(amp, freq, fs, durasi)
            x = jumlahkan_sinyal(x, s)
    # Normalisasi agar puncak <= 0.95
    peak = max((abs(v) for v in x), default=1.0)
    if peak > 0.95:
        x = penguatan_sinyal(x, 0.95 / peak)
    return x, komponen


def penguatan_sinyal(x: list[float], gain: float) -> list[float]:
    """Operasi penguatan/pelemahan sinyal audio (Modul 1 hal. 30: x2 = k * x1)."""
    return [gain * v for v in x]


def jumlahkan_sinyal(x1: list[float], x2: list[float]) -> list[float]:
    """Operasi penjumlahan dua sinyal audio (Modul 1 hal. 31: x3 = x1 + x2)."""
    n = min(len(x1), len(x2))
    return [x1[i] + x2[i] for i in range(n)]


def cek_nyquist(f_target: float, fs: int) -> tuple[bool, float]:
    """
    Persamaan (1.31) Modul 1 — Kriteria Nyquist:
        fs >= 2 * f_max  <=>  f_target <= fs / 2
    """
    f_nyquist = fs / 2.0
    return (f_target < f_nyquist), f_nyquist


def kuantisasi_adc(x: list[float], bits: int) -> tuple[list[float], dict]:
    """
    Proses ADC Kuantisasi & Encoding dari nol (Modul 1 Pers. 1.32 - 1.34):
        L         = 2^n
        step_size = (Xmax - Xmin) / (L - 1)
        eq(n)     = xq(n) - x(n)
    """
    if bits < 2 or bits > 16:
        raise ValueError("Jumlah bit kuantisasi harus antara 2 sampai 16.")
    levels = 1 << bits  # L = 2^n
    x_min = min(x) if x else -1.0
    x_max = max(x) if x else 1.0
    if x_max == x_min:
        x_min, x_max = -1.0, 1.0
    step_size = (x_max - x_min) / (levels - 1)

    xq = [0.0] * len(x)
    sum_sq_err = 0.0
    sum_abs_err = 0.0
    max_abs_err = 0.0
    sample_codes = []

    for i, val in enumerate(x):
        idx = int(round((val - x_min) / step_size))
        if idx < 0:
            idx = 0
        elif idx >= levels:
            idx = levels - 1
        q_val = x_min + idx * step_size
        xq[i] = q_val
        eq = q_val - val
        abs_eq = abs(eq)
        sum_abs_err += abs_eq
        sum_sq_err += eq * eq
        if abs_eq > max_abs_err:
            max_abs_err = abs_eq
        if len(sample_codes) < 8 and abs(val) >= 0.02:
            sample_codes.append((i, val, q_val, eq, format(idx, f"0{bits}b")))

    n = max(1, len(x))
    rms_signal = math.sqrt(sum(v * v for v in x) / n)
    rms_error = math.sqrt(sum_sq_err / n)
    sqnr_db = 20.0 * math.log10(rms_signal / rms_error) if rms_error > 1e-12 else float("inf")

    info = {
        "bits": bits,
        "L": levels,
        "x_min": x_min,
        "x_max": x_max,
        "step_size": step_size,
        "mae": sum_abs_err / n,
        "rmse": rms_error,
        "max_err": max_abs_err,
        "sqnr_db": sqnr_db,
        "sample_codes": sample_codes,
    }
    return xq, info


def konvolusi_manual_modul1(x: list[float], h: list[float]) -> list[float]:
    """
    KONVOLUSI MANUAL DARI NOL — Persamaan (1.21) & kode MATLAB Modul 1 hal. 28:
        n = length(x) + length(h) - 1;
        xx = [x zeros(1, n - length(x))];
        hh = [h zeros(1, n - length(h))];
        y = zeros(1, n);
        for i = 1:n
            for j = 1:i
                y(i) = y(i) + xx(j) * hh(i - j + 1);
            end
        end
    (Indeks 0-based di Python: y[i] += xx[j] * hh[i - j])
    """
    len_x = len(x)
    len_h = len(h)
    n = len_x + len_h - 1
    xx = list(x) + [0.0] * (n - len_x)
    hh = list(h) + [0.0] * (n - len_h)
    y = [0.0] * n
    for i in range(n):
        acc = 0.0
        for j in range(i + 1):
            acc += xx[j] * hh[i - j]
        y[i] = acc
    return y


def konvolusi_langsung_fir(x: list[float], h: list[float]) -> list[float]:
    """
    Konvolusi langsung y[n] = sum_{k=0}^{M} h[k] * x[n - k] (Pers. 1.21),
    ekuivalen dengan loop Modul 1 tanpa perkalian elemen nol yang tidak perlu.
    Mengembalikan panjang len(x) (terkompensasi group delay M//2 agar sejajar fase).
    """
    nx = len(x)
    nh = len(h)
    delay = nh // 2
    y = [0.0] * nx
    for n in range(nx):
        acc = 0.0
        idx_base = n + delay
        # Hanya hitung k dimana 0 <= idx_base - k < nx
        k_start = max(0, idx_base - nx + 1)
        k_end = min(nh, idx_base + 1)
        for k in range(k_start, k_end):
            acc += h[k] * x[idx_base - k]
        y[n] = acc
    return y


# ==============================================================================
# BAGIAN 2: FFT / IFFT COOLEY-TUKEY RADIX-2 (DARI NOL)
# ==============================================================================

_FFT_CACHE: dict[int, tuple[list[int], list[tuple[int, int, list[complex]]], list[tuple[int, int, list[complex]]]]] = {}


def _get_fft_tables(n: int):
    """Precompute tabel bit-reversal dan twiddle factor untuk Radix-2 FFT."""
    if n in _FFT_CACHE:
        return _FFT_CACHE[n]
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Ukuran FFT harus pangkat 2, didapat {n}")

    bits = n.bit_length() - 1
    rev = [0] * n
    for i in range(n):
        rev[i] = (rev[i >> 1] >> 1) | ((i & 1) << (bits - 1))

    tw_fwd = []
    tw_inv = []
    size = 2
    while size <= n:
        half = size >> 1
        step = -TWO_PI / size
        fwd = [complex(math.cos(step * k), math.sin(step * k)) for k in range(half)]
        inv = [complex(math.cos(-step * k), math.sin(-step * k)) for k in range(half)]
        tw_fwd.append((size, half, fwd))
        tw_inv.append((size, half, inv))
        size <<= 1

    _FFT_CACHE[n] = (rev, tw_fwd, tw_inv)
    return _FFT_CACHE[n]


def fft_radix2_inplace(a: list[complex], inverse: bool = False) -> None:
    """Algoritma FFT/IFFT Cooley-Tukey Radix-2 iteratif dari nol."""
    n = len(a)
    if n <= 1:
        return
    rev, tw_fwd, tw_inv = _get_fft_tables(n)
    for i in range(n):
        j = rev[i]
        if i < j:
            a[i], a[j] = a[j], a[i]

    tables = tw_inv if inverse else tw_fwd
    for size, half, tw in tables:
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


def fft_radix2(x: list[float], n_fft: int | None = None) -> list[complex]:
    """Hitung FFT dari sinyal riil x dengan padding ke pangkat 2."""
    if n_fft is None:
        n_fft = 1 << (len(x) - 1).bit_length() if x else 1
    buf = [complex(v, 0.0) for v in x] + [0j] * (n_fft - len(x))
    fft_radix2_inplace(buf, inverse=False)
    return buf


def konvolusi_overlap_add_dari_nol(x: list[float], h: list[float]) -> list[float]:
    """
    Konvolusi diskrit eksak (Pers. 1.21) menggunakan metode Overlap-Add
    berbasis FFT Radix-2 buatan sendiri.
    Secara matematis menghasilkan output 100% identik dengan konvolusi manual Modul 1,
    namun jauh lebih cepat untuk sinyal audio panjang (O(N log M) vs O(N * M)).
    Mengembalikan sinyal dengan panjang len(x) terkompensasi delay M//2.
    """
    nx = len(x)
    nh = len(h)
    # Pilih ukuran blok FFT pangkat 2 >= 4 * nh
    n_fft = 1024
    while n_fft < nh * 4:
        n_fft <<= 1
    block_len = n_fft - nh + 1

    # FFT respons impuls h[n] sekali saja
    H = fft_radix2(h, n_fft)

    full_len = nx + nh - 1
    y_full = [0.0] * full_len

    # Proses blok berpasangan (2 blok riil per 1 FFT kompleks -> 2x lebih cepat)
    blocks = list(range(0, nx, block_len))
    idx = 0
    while idx < len(blocks):
        pos1 = blocks[idx]
        end1 = min(pos1 + block_len, nx)
        has_second = (idx + 1) < len(blocks)

        if has_second:
            pos2 = blocks[idx + 1]
            end2 = min(pos2 + block_len, nx)
            # Gabungkan 2 blok riil: z[n] = x1[n] + j * x2[n]
            buf = [0j] * n_fft
            len1 = end1 - pos1
            len2 = end2 - pos2
            m_min = min(len1, len2)
            for i in range(m_min):
                buf[i] = complex(x[pos1 + i], x[pos2 + i])
            for i in range(m_min, len1):
                buf[i] = complex(x[pos1 + i], 0.0)
            for i in range(m_min, len2):
                buf[i] = complex(0.0, x[pos2 + i])

            fft_radix2_inplace(buf, inverse=False)

            # Pisahkan X1[k] dan X2[k] memakai simetri Hermitian, kalikan H[k],
            # lalu gabung kembali Y_mix[k] = X1[k]*H[k] + j * X2[k]*H[k]
            out_buf = [0j] * n_fft
            for k in range(n_fft):
                zk = buf[k]
                z_conj = buf[(n_fft - k) % n_fft].conjugate()
                x1k = 0.5 * (zk + z_conj)
                x2k = -0.5j * (zk - z_conj)
                hk = H[k]
                out_buf[k] = (x1k * hk) + 1j * (x2k * hk)

            fft_radix2_inplace(out_buf, inverse=True)

            lim1 = min(n_fft, full_len - pos1)
            for i in range(lim1):
                y_full[pos1 + i] += out_buf[i].real
            lim2 = min(n_fft, full_len - pos2)
            for i in range(lim2):
                y_full[pos2 + i] += out_buf[i].imag
            idx += 2
        else:
            buf = [complex(x[pos1 + i], 0.0) for i in range(end1 - pos1)] + [0j] * (n_fft - (end1 - pos1))
            fft_radix2_inplace(buf, inverse=False)
            for k in range(n_fft):
                buf[k] *= H[k]
            fft_radix2_inplace(buf, inverse=True)
            lim1 = min(n_fft, full_len - pos1)
            for i in range(lim1):
                y_full[pos1 + i] += buf[i].real
            idx += 1

    delay = nh // 2
    return y_full[delay:delay + nx]


# ==============================================================================
# BAGIAN 3: DESAIN FILTER IDEAL VS NON-IDEAL (DARI NOL)
# ==============================================================================

def _mask_ideal(freq_hz: float, filter_type: str, fc: float, f1: float, f2: float) -> float:
    """
    Respons Frekuensi Filter Ideal (Brick-Wall):
      LPF : 1 jika f <= fc, else 0
      HPF : 1 jika f >= fc, else 0
      BPF : 1 jika f1 <= f <= f2, else 0
      BSF : 0 jika f1 <= f <= f2, else 1
    """
    f = abs(freq_hz)
    if filter_type == "lpf":
        return 1.0 if f <= fc else 0.0
    if filter_type == "hpf":
        return 1.0 if f >= fc else 0.0
    if filter_type == "bpf":
        return 1.0 if (f1 <= f <= f2) else 0.0
    if filter_type == "bsf":
        return 0.0 if (f1 <= f <= f2) else 1.0
    raise ValueError(f"Jenis filter tidak dikenal: {filter_type}")


def respons_impuls_ideal(n: int, fs: int, filter_type: str, fc: float, f1: float, f2: float) -> float:
    """
    Respons Impuls Teoretis Filter Ideal h_ideal(n) untuk -inf < n < +inf (NON-KAUSAL):
      - LPF : h_lp(n) = sin(2*pi*fc*n/fs) / (pi*n), dengan h_lp(0) = 2*fc/fs
      - HPF : h_hp(n) = delta(n) - h_lp(n)               [pakai Pers. 1.10 delta(n)]
      - BPF : h_bp(n) = h_lp(n; f2) - h_lp(n; f1)
      - BSF : h_bs(n) = delta(n) - h_bp(n)
    """
    def h_lp(k: int, cutoff: float) -> float:
        fcn = cutoff / fs
        if k == 0:
            return 2.0 * fcn
        return math.sin(TWO_PI * fcn * k) / (math.pi * k)

    if filter_type == "lpf":
        return h_lp(n, fc)
    if filter_type == "hpf":
        return unit_impuls(n) - h_lp(n, fc)
    if filter_type == "bpf":
        return h_lp(n, f2) - h_lp(n, f1)
    if filter_type == "bsf":
        return unit_impuls(n) - (h_lp(n, f2) - h_lp(n, f1))
    raise ValueError(f"Jenis filter tidak dikenal: {filter_type}")


def terapkan_filter_ideal(
    x: list[float],
    fs: int,
    filter_type: str,
    fc: float,
    f1: float,
    f2: float,
) -> tuple[list[float], dict]:
    """
    FILTER IDEAL (BRICK-WALL, NON-KAUSAL):
      - Untuk sinyal <= 32768 sampel: 1x FFT penuh (eksak brick-wall pada seluruh sinyal).
      - Untuk sinyal panjang (> 32768 sampel): STFT Brick-Wall dengan jendela Hann
        50% overlap (memenuhi kondisi COLA: w[n] + w[n + N/2] = 1, tanpa klik antar blok).
    """
    nx = len(x)
    if nx <= 32768:
        n_fft = 1 << (nx - 1).bit_length()
        X = fft_radix2(x, n_fft)
        df = fs / n_fft
        for k in range(n_fft):
            freq = k * df if k <= n_fft // 2 else (n_fft - k) * df
            gain = _mask_ideal(freq, filter_type, fc, f1, f2)
            X[k] *= gain
        fft_radix2_inplace(X, inverse=True)
        y = [X[i].real for i in range(nx)]
        return y, {"metode": "Full-Signal FFT Brick-Wall", "n_fft": n_fft, "df_hz": df}

    # Untuk audio panjang: Overlap-Add Hann 50% (N_fft = 4096, hop = 2048)
    n_fft = 4096
    hop = n_fft // 2
    df = fs / n_fft
    win = [0.5 * (1.0 - math.cos(TWO_PI * i / n_fft)) for i in range(n_fft)]
    mask = [
        _mask_ideal(k * df if k <= n_fft // 2 else (n_fft - k) * df, filter_type, fc, f1, f2)
        for k in range(n_fft)
    ]

    # Pad awal & akhir sebesar hop agar tepi awal/akhir juga memenuhi COLA
    padded = [0.0] * hop + x + [0.0] * (n_fft + hop)
    out = [0.0] * len(padded)
    starts = list(range(0, nx + hop, hop))

    idx = 0
    while idx < len(starts):
        s1 = starts[idx]
        has_second = (idx + 1) < len(starts)
        if has_second:
            s2 = starts[idx + 1]
            buf = [complex(padded[s1 + i] * win[i], padded[s2 + i] * win[i]) for i in range(n_fft)]
            fft_radix2_inplace(buf, inverse=False)

            out_buf = [0j] * n_fft
            for k in range(n_fft):
                mk = mask[k]
                if mk == 0.0:
                    continue
                zk = buf[k]
                z_conj = buf[(n_fft - k) % n_fft].conjugate()
                x1k = 0.5 * (zk + z_conj)
                x2k = -0.5j * (zk - z_conj)
                out_buf[k] = (x1k * mk) + 1j * (x2k * mk)

            fft_radix2_inplace(out_buf, inverse=True)
            for i in range(n_fft):
                out[s1 + i] += out_buf[i].real
                out[s2 + i] += out_buf[i].imag
            idx += 2
        else:
            buf = [complex(padded[s1 + i] * win[i], 0.0) for i in range(n_fft)]
            fft_radix2_inplace(buf, inverse=False)
            for k in range(n_fft):
                buf[k] *= mask[k]
            fft_radix2_inplace(buf, inverse=True)
            for i in range(n_fft):
                out[s1 + i] += buf[i].real
            idx += 1

    y = out[hop:hop + nx]
    return y, {"metode": "STFT Brick-Wall (Hann 50% Overlap)", "n_fft": n_fft, "df_hz": df}


def desain_fir_nonideal(
    fs: int,
    filter_type: str,
    fc: float,
    f1: float,
    f2: float,
    order: int = 64,
    window: str = "hamming",
) -> list[float]:
    """
    FILTER NON-IDEAL 1: FIR (NON-REKURSIF, KAUSAL) — WINDOWED-SINC:
      1. Ambil respons impuls ideal h_ideal(n) yang non-kausal & tak hingga.
      2. Lakukan OPERASI PERGESERAN kanan sejauh M/2 [Modul 1 Pers. 1.20]:
             h_geser(n) = h_ideal(n - M/2),   untuk 0 <= n <= M
         agar sistem menjadi KAUSAL [Modul 1 Bagian 1.2.2d].
      3. Kalikan dengan jendela w(n) untuk mengurangi efek Gibbs:
         - Hamming     : w(n) = 0.54 - 0.46 * cos(2*pi*n / M)
         - Hann        : w(n) = 0.50 - 0.50 * cos(2*pi*n / M)
         - Rectangular : w(n) = 1.0  (pemotongan murni -> ripple Gibbs terbesar)
    """
    # Pastikan orde genap agar titik pusat M/2 adalah bilangan bulat (simetris tipe-I)
    m = order if order % 2 == 0 else order + 1
    half = m // 2
    h = [0.0] * (m + 1)

    for n in range(m + 1):
        k = n - half  # Pergeseran kanan sejauh M/2
        h_id = respons_impuls_ideal(k, fs, filter_type, fc, f1, f2)
        if window == "hamming":
            w = 0.54 - 0.46 * math.cos(TWO_PI * n / m)
        elif window == "hann":
            w = 0.50 - 0.50 * math.cos(TWO_PI * n / m)
        elif window == "rectangular":
            w = 1.0
        else:
            raise ValueError(f"Window tidak dikenal: {window}")
        h[n] = h_id * w

    # Normalisasi gain passband = 1.0 (0 dB)
    if filter_type in ("lpf", "bsf"):
        f_ref = 0.0
    elif filter_type == "hpf":
        f_ref = fs / 2.0
    else:  # bpf
        f_ref = 0.5 * (f1 + f2)

    omega_ref = TWO_PI * f_ref / fs
    re = sum(h[n] * math.cos(omega_ref * n) for n in range(m + 1))
    im = -sum(h[n] * math.sin(omega_ref * n) for n in range(m + 1))
    gain_ref = math.hypot(re, im)
    if gain_ref > 1e-9:
        h = [v / gain_ref for v in h]
    return h


def respons_frekuensi_fir(h: list[float], freqs: list[float], fs: int) -> list[float]:
    """Hitung |H(e^{j*omega})| dari definisi DTFT: H(f) = sum_{n=0}^{M} h[n] * e^{-j 2*pi*f*n/fs}."""
    m_plus_1 = len(h)
    mags = []
    for f in freqs:
        omega = TWO_PI * f / fs
        re = 0.0
        im = 0.0
        for n in range(m_plus_1):
            ang = omega * n
            re += h[n] * math.cos(ang)
            im -= h[n] * math.sin(ang)
        mags.append(math.hypot(re, im))
    return mags


def _iir_lpf_orde1(x: list[float], fs: int, fc: float) -> tuple[list[float], float]:
    """
    Persamaan Selisih LPF RC Digital Orde-1 (Rekursif, Kausal — Modul 1 Bag. 1.2.1c):
        Ts    = 1 / fs
        RC    = 1 / (2 * pi * fc)
        alpha = Ts / (RC + Ts)
        y[n]  = alpha * x[n] + (1 - alpha) * y[n-1]
    """
    ts = 1.0 / fs
    rc = 1.0 / (TWO_PI * fc)
    alpha = ts / (rc + ts)
    one_minus = 1.0 - alpha
    y = [0.0] * len(x)
    y_prev = 0.0
    for n, xn in enumerate(x):
        yn = alpha * xn + one_minus * y_prev
        y[n] = yn
        y_prev = yn
    return y, alpha


def _iir_hpf_orde1(x: list[float], fs: int, fc: float) -> tuple[list[float], float]:
    """
    Persamaan Selisih HPF RC Digital Orde-1 (Rekursif, Kausal — Modul 1 Bag. 1.2.1c):
        Ts    = 1 / fs
        RC    = 1 / (2 * pi * fc)
        alpha = RC / (RC + Ts)
        y[n]  = alpha * (y[n-1] + x[n] - x[n-1])
    """
    ts = 1.0 / fs
    rc = 1.0 / (TWO_PI * fc)
    alpha = rc / (rc + ts)
    y = [0.0] * len(x)
    y_prev = 0.0
    x_prev = 0.0
    for n, xn in enumerate(x):
        yn = alpha * (y_prev + xn - x_prev)
        y[n] = yn
        y_prev = yn
        x_prev = xn
    return y, alpha


def terapkan_filter_nonideal_iir(
    x: list[float],
    fs: int,
    filter_type: str,
    fc: float,
    f1: float,
    f2: float,
    order: int = 1,
) -> tuple[list[float], dict]:
    """
    FILTER NON-IDEAL 2: IIR RC DIGITAL (REKURSIF, KAUSAL — PERSAMAAN SELISIH):
      - LPF : kaskade `order` tingkat LPF Orde-1
      - HPF : kaskade `order` tingkat HPF Orde-1
      - BPF : kaskade `order` tingkat HPF(f1) diikuti LPF(f2)
      - BSF : paralel LPF(f1) + HPF(f2) menggunakan `jumlahkan_sinyal` (Modul 1 hal. 31)
    """
    ts = 1.0 / fs
    y = x
    params: dict = {"order": order, "ts": ts}

    if filter_type == "lpf":
        for _ in range(order):
            y, alpha = _iir_lpf_orde1(y, fs, fc)
        params.update({"rc": 1.0 / (TWO_PI * fc), "alpha": alpha, "rumus": "y[n] = alpha*x[n] + (1-alpha)*y[n-1]"})
    elif filter_type == "hpf":
        for _ in range(order):
            y, alpha = _iir_hpf_orde1(y, fs, fc)
        params.update({"rc": 1.0 / (TWO_PI * fc), "alpha": alpha, "rumus": "y[n] = alpha*(y[n-1] + x[n] - x[n-1])"})
    elif filter_type == "bpf":
        for _ in range(order):
            y, alpha_hp = _iir_hpf_orde1(y, fs, f1)
            y, alpha_lp = _iir_lpf_orde1(y, fs, f2)
        params.update({
            "alpha_hp": alpha_hp,
            "alpha_lp": alpha_lp,
            "rumus": "Kaskade HPF(f1) -> LPF(f2)",
        })
    elif filter_type == "bsf":
        y_lp = x
        y_hp = x
        for _ in range(order):
            y_lp, alpha_lp = _iir_lpf_orde1(y_lp, fs, f1)
            y_hp, alpha_hp = _iir_hpf_orde1(y_hp, fs, f2)
        # Operasi penjumlahan sinyal Modul 1 hal. 31: x3 = x1 + x2
        y = jumlahkan_sinyal(y_lp, y_hp)
        params.update({
            "alpha_lp": alpha_lp,
            "alpha_hp": alpha_hp,
            "rumus": "Paralel y[n] = y_LPF(f1)[n] + y_HPF(f2)[n]",
        })
    else:
        raise ValueError(f"Jenis filter tidak dikenal: {filter_type}")

    return y, params


def respons_frekuensi_iir(
    freqs: list[float],
    fs: int,
    filter_type: str,
    fc: float,
    f1: float,
    f2: float,
    order: int = 1,
) -> list[float]:
    """
    Hitung |H(z)| pada z = e^{j*omega} langsung dari Fungsi Transfer H(z) = Y(z)/X(z)
    (Modul 1 Bagian 1.2.1d):
      - LPF Orde-1: H_lp(z) = alpha / (1 - (1 - alpha) * z^-1)
      - HPF Orde-1: H_hp(z) = alpha * (1 - z^-1) / (1 - alpha * z^-1)
    """
    ts = 1.0 / fs

    def h_lp_z(z_inv: complex, cutoff: float) -> complex:
        rc = 1.0 / (TWO_PI * cutoff)
        a = ts / (rc + ts)
        return a / (1.0 - (1.0 - a) * z_inv)

    def h_hp_z(z_inv: complex, cutoff: float) -> complex:
        rc = 1.0 / (TWO_PI * cutoff)
        a = rc / (rc + ts)
        return (a * (1.0 - z_inv)) / (1.0 - a * z_inv)

    mags = []
    for f in freqs:
        omega = TWO_PI * f / fs
        z_inv = complex(math.cos(omega), -math.sin(omega))
        if filter_type == "lpf":
            hz = h_lp_z(z_inv, fc) ** order
        elif filter_type == "hpf":
            hz = h_hp_z(z_inv, fc) ** order
        elif filter_type == "bpf":
            hz = (h_hp_z(z_inv, f1) * h_lp_z(z_inv, f2)) ** order
        else:  # bsf
            hz = (h_lp_z(z_inv, f1) ** order) + (h_hp_z(z_inv, f2) ** order)
        mags.append(abs(hz))
    return mags


# ==============================================================================
# BAGIAN 4: AUDIO WAV I/O & ANALISIS SPEKTRUM (DARI NOL)
# ==============================================================================

def baca_wav(path: str, max_duration: float | None = None) -> tuple[list[float], int, dict]:
    """
    Membaca file WAV PCM (8/16/24/32-bit, mono/stereo) memakai stdlib `wave`.
    Setara dengan `audioread` di MATLAB Modul 1 hal. 29.
    """
    with wave.open(path, "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        fs = wf.getframerate()
        total_frames = wf.getnframes()

        frames_to_read = total_frames
        if max_duration is not None and max_duration > 0:
            frames_to_read = min(total_frames, int(fs * max_duration))

        raw = wf.readframes(frames_to_read)

    if sampwidth == 2:
        pcm = array.array("h")
        pcm.frombytes(raw)
        if sys.byteorder == "big":
            pcm.byteswap()
        inv = 1.0 / 32768.0
        if n_channels == 1:
            x = [s * inv for s in pcm]
        else:
            inv_ch = inv / n_channels
            x = [sum(pcm[i:i + n_channels]) * inv_ch for i in range(0, len(pcm), n_channels)]
    elif sampwidth == 1:
        # 8-bit unsigned PCM
        inv = 1.0 / 128.0
        if n_channels == 1:
            x = [(b - 128) * inv for b in raw]
        else:
            inv_ch = inv / n_channels
            x = [sum((raw[i + c] - 128) for c in range(n_channels)) * inv_ch for i in range(0, len(raw), n_channels)]
    elif sampwidth == 3:
        # 24-bit signed little-endian PCM
        inv = 1.0 / 8388608.0
        stride = 3 * n_channels
        x = []
        for i in range(0, len(raw), stride):
            acc = 0.0
            for c in range(n_channels):
                off = i + c * 3
                val = raw[off] | (raw[off + 1] << 8) | (raw[off + 2] << 16)
                if val & 0x800000:
                    val -= 0x1000000
                acc += val
            x.append((acc / n_channels) * inv)
    elif sampwidth == 4:
        pcm = array.array("i")
        pcm.frombytes(raw)
        if sys.byteorder == "big":
            pcm.byteswap()
        inv = 1.0 / 2147483648.0
        if n_channels == 1:
            x = [s * inv for s in pcm]
        else:
            inv_ch = inv / n_channels
            x = [sum(pcm[i:i + n_channels]) * inv_ch for i in range(0, len(pcm), n_channels)]
    else:
        raise ValueError(f"Format bit depth WAV tidak didukung: {sampwidth * 8}-bit")

    meta = {
        "channels": n_channels,
        "bits": sampwidth * 8,
        "total_frames": total_frames,
        "loaded_frames": len(x),
        "total_duration": total_frames / fs,
        "loaded_duration": len(x) / fs,
    }
    return x, fs, meta


def simpan_wav(path: str, x: list[float], fs: int) -> None:
    """
    Menyimpan sinyal ke file WAV 16-bit PCM mono memakai stdlib `wave`.
    Setara dengan `audiowrite` di MATLAB Modul 1 hal. 29.
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    pcm = array.array("h")
    for v in x:
        if v > 1.0:
            v = 1.0
        elif v < -1.0:
            v = -1.0
        pcm.append(int(round(v * 32767.0)))
    if sys.byteorder == "big":
        pcm.byteswap()
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(fs)
        wf.writeframes(pcm.tobytes())


def hitung_rms(x: list[float]) -> float:
    if not x:
        return 0.0
    return math.sqrt(sum(v * v for v in x) / len(x))


def hitung_spektrum_rata(x: list[float], fs: int, n_fft: int = 2048) -> tuple[list[float], list[float]]:
    """
    Menghitung spektrum magnitudo rata-rata (Welch sederhana) memakai FFT Radix-2 buatan sendiri.
    """
    nx = len(x)
    if nx < n_fft:
        n_fft = 1 << (nx - 1).bit_length()
    half = n_fft // 2 + 1
    win = [0.5 * (1.0 - math.cos(TWO_PI * i / n_fft)) for i in range(n_fft)]
    mag_sum = [0.0] * half

    # Ambil maksimal 12 segmen tersebar merata agar cepat & representatif
    if nx <= n_fft:
        positions = [0]
    else:
        n_seg = min(12, max(1, nx // n_fft))
        step = max(1, (nx - n_fft) // max(1, n_seg - 1)) if n_seg > 1 else n_fft
        positions = [min(i * step, nx - n_fft) for i in range(n_seg)]

    for pos in positions:
        seg = [complex(x[pos + i] * win[i], 0.0) for i in range(min(n_fft, nx - pos))]
        if len(seg) < n_fft:
            seg.extend([0j] * (n_fft - len(seg)))
        fft_radix2_inplace(seg, inverse=False)
        for k in range(half):
            mag_sum[k] += abs(seg[k])

    inv_norm = 1.0 / (len(positions) * n_fft)
    mags = [m * inv_norm for m in mag_sum]
    df = fs / n_fft
    freqs = [k * df for k in range(half)]
    return freqs, mags


def evaluasi_energi_pita(
    freqs: list[float],
    mag_in: list[float],
    mag_out: list[float],
    filter_type: str,
    fc: float,
    f1: float,
    f2: float,
) -> tuple[float, float]:
    """Menghitung persentase energi yang teredam di stopband dan diloloskan di passband."""
    e_pass_in = e_pass_out = 0.0
    e_stop_in = e_stop_out = 0.0
    for f, mi, mo in zip(freqs, mag_in, mag_out):
        pi = mi * mi
        po = mo * mo
        is_pass = _mask_ideal(f, filter_type, fc, f1, f2) > 0.5
        if is_pass:
            e_pass_in += pi
            e_pass_out += po
        else:
            e_stop_in += pi
            e_stop_out += po

    redaman_stop = (1.0 - (e_stop_out / e_stop_in)) * 100.0 if e_stop_in > 1e-18 else 0.0
    lolos_pass = (e_pass_out / e_pass_in) * 100.0 if e_pass_in > 1e-18 else 0.0
    return redaman_stop, lolos_pass


# ==============================================================================
# BAGIAN 5: VISUALISASI ASCII DI COMMAND LINE (TANPA GUI)
# ==============================================================================

def plot_ascii_multi(
    x_vals: list[float],
    series: list[tuple[str, str, list[float]]],
    judul: str,
    x_label: str,
    y_label: str,
    y_min: float = 0.0,
    y_max: float = 1.05,
    vlines: list[float] | None = None,
    width: int = 66,
    height: int = 14,
    peak_bin: bool = False,
) -> str:
    """Merender grafik kurva multi-seri ke teks ASCII (pengganti `plot` tanpa GUI)."""
    if not x_vals:
        return ""
    x_min, x_max = x_vals[0], x_vals[-1]
    if x_max == x_min:
        x_max = x_min + 1.0

    grid = [[" "] * width for _ in range(height)]

    # Garis vertikal cutoff
    if vlines:
        for vx in vlines:
            if x_min <= vx <= x_max:
                col = int(round((vx - x_min) / (x_max - x_min) * (width - 1)))
                for row in range(height):
                    grid[row][col] = ":"

    # Plot tiap seri (dari belakang ke depan supaya seri pertama di atas saat bertumpuk)
    n_pts = len(x_vals)
    for _, char, y_vals in reversed(series):
        for col in range(width):
            if peak_bin and n_pts > width:
                i0 = int(col * n_pts / width)
                i1 = max(i0 + 1, int((col + 1) * n_pts / width))
                yv = max(y_vals[i0:min(i1, len(y_vals))])
            else:
                target_x = x_min + (col / (width - 1)) * (x_max - x_min)
                idx = int(round((target_x - x_min) / (x_max - x_min) * (n_pts - 1)))
                idx = max(0, min(len(y_vals) - 1, idx))
                yv = y_vals[idx]
            if yv < y_min:
                yv = y_min
            elif yv > y_max:
                yv = y_max
            row = int(round((y_max - yv) / (y_max - y_min) * (height - 1)))
            row = max(0, min(height - 1, row))
            grid[row][col] = char

    lines = [f"\n{judul}"]
    legenda = "  ".join(f"[{ch}] {nama}" for nama, ch, _ in series)
    if vlines:
        legenda += "  [:] Cutoff"
    lines.append(f"  {legenda}")
    lines.append(f"  ({y_label})")
    for r in range(height):
        val = y_max - (r / (height - 1)) * (y_max - y_min)
        label = f"{val:6.2f}" if r in (0, height // 2, height - 1) else "      "
        lines.append(f"{label} |{''.join(grid[r])}|")
    lines.append("       +" + "-" * width + "+")

    # Label sumbu-X
    mid_x = 0.5 * (x_min + x_max)
    left_lbl = f"{x_min:g}"
    mid_lbl = f"{mid_x:g}"
    right_lbl = f"{x_max:g}"
    pad1 = max(1, (width // 2) - len(left_lbl) - len(mid_lbl) // 2)
    pad2 = max(1, width - len(left_lbl) - pad1 - len(mid_lbl) - len(right_lbl))
    lines.append(f"        {left_lbl}{' ' * pad1}{mid_lbl}{' ' * pad2}{right_lbl}  ({x_label})")
    return "\n".join(lines)


def stem_ascii(n_vals: list[int], h_vals: list[float], judul: str, width: int = 32) -> str:
    """Merender stem plot diskrit ke teks ASCII (pengganti `stem(n, hn)` Modul 1 hal. 25)."""
    max_abs = max((abs(v) for v in h_vals), default=1.0)
    if max_abs < 1e-12:
        max_abs = 1.0
    half = width // 2
    lines = [f"\n{judul}"]
    for n, v in zip(n_vals, h_vals):
        pos = int(round((v / max_abs) * half))
        bar = [" "] * (2 * half + 1)
        bar[half] = "|"
        if pos > 0:
            for c in range(half + 1, min(2 * half, half + pos) + 1):
                bar[c] = "-"
            bar[min(2 * half, half + pos)] = "o"
        elif pos < 0:
            for c in range(max(0, half + pos), half):
                bar[c] = "-"
            bar[max(0, half + pos)] = "o"
        else:
            bar[half] = "o"
        lines.append(f"  n={n:+3d} |{''.join(bar)}| {v:+.5f}")
    return "\n".join(lines)


# ==============================================================================
# BAGIAN 6: PIPELINE EKSEKUSI & LAPORAN CLI
# ==============================================================================

def jalankan_pipeline(args: argparse.Namespace) -> None:
    t_mulai = time.perf_counter()
    ftype = args.type.lower()

    print("=" * 78)
    print("  FILTER AUDIO DIGITAL DARI NOL (CLI) — IDEAL vs NON-IDEAL")
    print("  Referensi Rumus & Kode: MODUL I PSWD (ADC, DAC, Sinyal & Sistem)")
    print("=" * 78)

    # ------------------------------------------------------------------
    # 1. MUAT AUDIO ATAU BUAT SINYAL SINTETIS (MODUL 1 PERS. 1.18 / HAL. 29)
    # ------------------------------------------------------------------
    komponen_sintetis = None
    if args.synthetic or not args.input:
        fs = args.fs
        durasi = args.duration if args.duration else 2.0
        x_asli, komponen_sintetis = buat_sinyal_uji_sintetis(fs=fs, durasi=durasi)
        sumber_label = f"Sinyal Sintetis Multi-Sinusoidal (fs={fs} Hz, {durasi:.2f} dtk)"
        prefix = f"sintetis_{ftype}"
    else:
        if not os.path.exists(args.input):
            print(f"[ERROR] File input tidak ditemukan: {args.input}", file=sys.stderr)
            sys.exit(1)
        x_asli, fs, meta = baca_wav(args.input, max_duration=args.duration)
        sumber_label = (
            f"{args.input} ({meta['channels']} ch -> mono, {meta['bits']}-bit, "
            f"{meta['loaded_duration']:.2f}/{meta['total_duration']:.2f} dtk)"
        )
        base_name = os.path.splitext(os.path.basename(args.input))[0]
        prefix = f"{base_name}_{ftype}"

    # Validasi frekuensi cutoff terhadap Kriteria Nyquist (Modul 1 Pers. 1.31)
    if ftype in ("lpf", "hpf"):
        fc, f1, f2 = args.fc, 0.0, 0.0
        ok_nyq, f_nyq = cek_nyquist(fc, fs)
        if not ok_nyq or fc <= 0:
            print(f"[ERROR] fc={fc} Hz melanggar Kriteria Nyquist (harus 0 < fc < fs/2 = {f_nyq} Hz)!", file=sys.stderr)
            sys.exit(1)
        cutoff_desc = f"fc = {fc:g} Hz"
        vlines = [fc]
    else:
        fc, f1, f2 = 0.0, args.f1, args.f2
        ok1, f_nyq = cek_nyquist(f1, fs)
        ok2, _ = cek_nyquist(f2, fs)
        if not (ok1 and ok2 and 0 < f1 < f2):
            print(f"[ERROR] f1={f1}, f2={f2} Hz tidak valid (harus 0 < f1 < f2 < fs/2 = {f_nyq} Hz)!", file=sys.stderr)
            sys.exit(1)
        cutoff_desc = f"f1 = {f1:g} Hz, f2 = {f2:g} Hz (BW = {f2 - f1:g} Hz)"
        vlines = [f1, f2]

    ts = 1.0 / fs
    print(f"Sumber Audio    : {sumber_label}")
    print(f"Sampling (ADC)  : fs = {fs} Hz | Ts = 1/fs = {ts:.8f} detik | Nyquist (fs/2) = {fs / 2.0:g} Hz [OK]")
    print(f"Jumlah Sampel   : {len(x_asli):,} sampel ({len(x_asli) / fs:.2f} detik)")
    print(f"Jenis Filter    : {ftype.upper()} | {cutoff_desc}")
    print(f"Non-Ideal FIR   : Orde M = {args.fir_order} | Window = {args.window}")
    print(f"Non-Ideal IIR   : Orde N = {args.iir_order} (Persamaan Selisih RC Digital)")

    if komponen_sintetis:
        komp_str = ", ".join(f"{a:g}*sin(2pi*{f:g}t)" for a, f in komponen_sintetis if f < fs / 2.0)
        print(f"Komponen Sinyal : {komp_str}")

    # Opsional: Simulasi Kuantisasi & Encoding ADC (Modul 1 Pers. 1.32 - 1.34)
    x = x_asli
    if args.bits is not None:
        x, q_info = kuantisasi_adc(x_asli, args.bits)
        print("\n" + "-" * 78)
        print(f"[ADC KUANTISASI & ENCODING — MODUL 1 PERS. 1.32 - 1.34 ({q_info['bits']}-bit)]")
        print("-" * 78)
        print(f"  Level Kuantisasi L = 2^{q_info['bits']} = {q_info['L']} level")
        print(f"  Rentang Dinamis    = [{q_info['x_min']:+.5f}, {q_info['x_max']:+.5f}]")
        print(f"  Step Size (Delta)  = (Xmax - Xmin)/(L - 1) = {q_info['step_size']:.6f}")
        print(f"  Error Kuantisasi   = MAE: {q_info['mae']:.6f} | RMSE: {q_info['rmse']:.6f} | SQNR: {q_info['sqnr_db']:.2f} dB")
        if q_info["sample_codes"]:
            print("  Contoh Encoding Biner (n | x(n) | xq(n) | eq(n) | Kode Biner):")
            for idx_n, val, qv, eq, bcode in q_info["sample_codes"][:5]:
                print(f"    n={idx_n:<6d} | {val:+.5f} | {qv:+.5f} | {eq:+.5f} | {bcode}")

    # ------------------------------------------------------------------
    # 2. JALANKAN FILTER IDEAL (BRICK-WALL, NON-KAUSAL)
    # ------------------------------------------------------------------
    print("\n" + "-" * 78)
    print("[PROSES 1/3] Menjalankan Filter IDEAL (Brick-Wall, Non-Kausal)...")
    t0 = time.perf_counter()
    y_ideal, info_ideal = terapkan_filter_ideal(x, fs, ftype, fc, f1, f2)
    dt_ideal = time.perf_counter() - t0
    print(f"  -> Selesai dalam {dt_ideal:.2f} dtk | Metode: {info_ideal['metode']} (N_fft={info_ideal['n_fft']}, df={info_ideal['df_hz']:.2f} Hz)")

    # ------------------------------------------------------------------
    # 3. JALANKAN FILTER NON-IDEAL 1: FIR WINDOWED-SINC (KONVOLUSI MODUL 1)
    # ------------------------------------------------------------------
    print("[PROSES 2/3] Menjalankan Filter NON-IDEAL FIR (Windowed-Sinc, Kausal, Non-Rekursif)...")
    t0 = time.perf_counter()
    h_fir = desain_fir_nonideal(fs, ftype, fc, f1, f2, order=args.fir_order, window=args.window)
    if args.exact_loop and len(x) <= 20000:
        y_fir_full = konvolusi_manual_modul1(x, h_fir)
        delay = len(h_fir) // 2
        y_fir = y_fir_full[delay:delay + len(x)]
        metode_conv = "Loop Konvolusi Manual Modul 1 hal. 28 (exact O(N*M))"
    else:
        y_fir = konvolusi_overlap_add_dari_nol(x, h_fir)
        metode_conv = "Konvolusi Overlap-Add via FFT Radix-2 dari nol (eksak = Pers. 1.21)"
    dt_fir = time.perf_counter() - t0
    print(f"  -> Selesai dalam {dt_fir:.2f} dtk | Panjang h[n]: {len(h_fir)} tap | {metode_conv}")

    # Verifikasi konsistensi konvolusi manual Modul 1 vs Overlap-Add pada 128 sampel pertama
    uji_len = min(128, len(x))
    y_uji_manual = konvolusi_manual_modul1(x[:uji_len], h_fir)
    delay = len(h_fir) // 2
    y_uji_manual_aligned = y_uji_manual[delay:delay + uji_len]
    y_uji_oa = konvolusi_overlap_add_dari_nol(x[:uji_len], h_fir)
    max_diff_conv = max(abs(a - b) for a, b in zip(y_uji_manual_aligned, y_uji_oa))
    print(f"  -> Verifikasi Loop Konvolusi Modul 1 vs Overlap-Add ({uji_len} sampel): max diff = {max_diff_conv:.2e}")

    # ------------------------------------------------------------------
    # 4. JALANKAN FILTER NON-IDEAL 2: IIR RC DIGITAL (PERSAMAAN SELISIH MODUL 1)
    # ------------------------------------------------------------------
    print("[PROSES 3/3] Menjalankan Filter NON-IDEAL IIR (Persamaan Selisih, Kausal, Rekursif)...")
    t0 = time.perf_counter()
    y_iir, info_iir = terapkan_filter_nonideal_iir(x, fs, ftype, fc, f1, f2, order=args.iir_order)
    dt_iir = time.perf_counter() - t0
    print(f"  -> Selesai dalam {dt_iir:.2f} dtk | Rumus: {info_iir['rumus']}")
    if "alpha" in info_iir:
        print(f"  -> Parameter RC = {info_iir['rc']:.8f} s | alpha = {info_iir['alpha']:.6f}")
    else:
        print(f"  -> Parameter alpha_LP = {info_iir['alpha_lp']:.6f} | alpha_HP = {info_iir['alpha_hp']:.6f}")

    # ------------------------------------------------------------------
    # 5. TABEL PERHITUNGAN STEP-BY-STEP (SAMPEL AKTIF)
    # ------------------------------------------------------------------
    start = 0
    for idx_s, v in enumerate(x):
        if abs(v) >= 0.05:
            start = idx_s
            break
    n_tampil = args.samples
    end = min(start + n_tampil, len(x))

    print("\n" + "=" * 78)
    print(f"  PERBANDINGAN SAMPEL STEP-BY-STEP (n = {start} .. {end - 1})")
    print("=" * 78)
    print(f"{'n':>7} | {'x[n] Input':>11} | {'y_IDEAL[n]':>11} | {'y_FIR[n]':>11} | {'y_IIR[n]':>11} | {'|FIR-ID|':>9}")
    print("-" * 78)
    for n in range(start, end):
        diff = abs(y_fir[n] - y_ideal[n])
        print(f"{n:>7d} | {x[n]:>+11.5f} | {y_ideal[n]:>+11.5f} | {y_fir[n]:>+11.5f} | {y_iir[n]:>+11.5f} | {diff:>9.5f}")

    # Demo perhitungan konvolusi manual Modul 1 pada potongan kecil (persis hal. 28)
    if args.show_conv_demo:
        x_kecil = [2.0, 5.0, 0.0, 4.0]
        h_kecil = [0.5, 0.5]
        y_kecil = konvolusi_manual_modul1(x_kecil, h_kecil)
        print("\n" + "-" * 78)
        print("  VERIFIKASI CONTOH KONVOLUSI MODUL 1 HAL. 28:")
        print(f"    x = {x_kecil}  |  h = {h_kecil}")
        print(f"    y = konvolusi_manual_modul1(x, h) = {y_kecil}  (panjang = {len(x_kecil)}+{len(h_kecil)}-1 = {len(y_kecil)})")

    # ------------------------------------------------------------------
    # 6. ANALISIS SPEKTRUM & PERBANDINGAN METRIK IDEAL VS NON-IDEAL
    # ------------------------------------------------------------------
    freqs_sp, mag_in = hitung_spektrum_rata(x, fs)
    _, mag_id = hitung_spektrum_rata(y_ideal, fs)
    _, mag_fir = hitung_spektrum_rata(y_fir, fs)
    _, mag_iir = hitung_spektrum_rata(y_iir, fs)

    red_id, lol_id = evaluasi_energi_pita(freqs_sp, mag_in, mag_id, ftype, fc, f1, f2)
    red_fir, lol_fir = evaluasi_energi_pita(freqs_sp, mag_in, mag_fir, ftype, fc, f1, f2)
    red_iir, lol_iir = evaluasi_energi_pita(freqs_sp, mag_in, mag_iir, ftype, fc, f1, f2)

    rms_in = hitung_rms(x)
    rms_id = hitung_rms(y_ideal)
    rms_fir = hitung_rms(y_fir)
    rms_iir = hitung_rms(y_iir)

    print("\n" + "=" * 78)
    print("  TABEL PERBANDINGAN: FILTER IDEAL vs NON-IDEAL (FIR & IIR)")
    print("=" * 78)
    print(f"{'Filter':<24} | {'Sifat Sistem (Modul 1)':<24} | {'RMS':>7} | {'Stop Redam':>10} | {'Pass Lolos':>10}")
    print("-" * 78)
    print(f"{'Input Asli x[n]':<24} | {'Sinyal Referensi':<24} | {rms_in:>7.4f} | {'0.00%':>10} | {'100.00%':>10}")
    print(f"{'1. IDEAL (Brick-Wall)':<24} | {'Non-Kausal, Linier, LTI':<24} | {rms_id:>7.4f} | {red_id:>9.2f}% | {lol_id:>9.2f}%")
    print(f"{'2. NON-IDEAL FIR':<24} | {'Kausal, Non-Rekursif':<24} | {rms_fir:>7.4f} | {red_fir:>9.2f}% | {lol_fir:>9.2f}%")
    print(f"{'3. NON-IDEAL IIR':<24} | {'Kausal, Rekursif, BIBO':<24} | {rms_iir:>7.4f} | {red_iir:>9.2f}% | {lol_iir:>9.2f}%")
    print("-" * 78)

    # Ringkasan perbedaan konseptual
    print("Catatan Perbedaan:")
    print("  * IDEAL     : Transisi tegak lurus (0 Hz) tepat di cutoff, redaman stopband ~100%,")
    print("                tetapi respons impuls h(n) tak hingga & NON-KAUSAL (butuh sampel masa depan).")
    print("  * NON-IDEAL : Dapat direalisasikan secara KAUSAL (real-time), tetapi memiliki pita transisi:")
    print(f"                - FIR (M={len(h_fir)-1}, {args.window}): fase linier, makin besar M makin mendekati ideal.")
    print(f"                - IIR (orde={args.iir_order}): sangat ringan (persamaan selisih), roll-off landai -6*N dB/oktaf.")

    # ------------------------------------------------------------------
    # 7. GRAFIK ASCII DI TERMINAL (TANPA GUI)
    # ------------------------------------------------------------------
    if not args.no_plot:
        f_plot_max = min(fs / 2.0, max((fc if ftype in ("lpf", "hpf") else f2) * 3.0, 4000.0))
        n_pts = 160
        f_grid = [i * f_plot_max / (n_pts - 1) for i in range(n_pts)]
        h_mag_id = [_mask_ideal(f, ftype, fc, f1, f2) for f in f_grid]
        h_mag_fir = respons_frekuensi_fir(h_fir, f_grid, fs)
        h_mag_iir = respons_frekuensi_iir(f_grid, fs, ftype, fc, f1, f2, order=args.iir_order)

        print(plot_ascii_multi(
            x_vals=f_grid,
            series=[
                ("Ideal (Brick-Wall)", "#", h_mag_id),
                (f"Non-Ideal FIR (M={len(h_fir)-1})", "*", h_mag_fir),
                (f"Non-Ideal IIR (N={args.iir_order})", "o", h_mag_iir),
            ],
            judul="=== GRAFIK 1: KURVA RESPON FREKUENSI |H(f)| — IDEAL vs NON-IDEAL ===",
            x_label="Frekuensi (Hz)",
            y_label="Gain |H(f)|",
            y_min=0.0,
            y_max=1.1,
            vlines=vlines,
        ))

        # Grafik 2: Spektrum Magnitudo (FFT)
        sp_idx = [i for i, f in enumerate(freqs_sp) if f <= f_plot_max]
        f_sp_sub = [freqs_sp[i] for i in sp_idx]
        m_in_sub = [mag_in[i] for i in sp_idx]
        m_id_sub = [mag_id[i] for i in sp_idx]
        m_fir_sub = [mag_fir[i] for i in sp_idx]
        m_iir_sub = [mag_iir[i] for i in sp_idx]
        sp_max = max(max(m_in_sub, default=1e-6), max(m_id_sub, default=1e-6), 1e-6)
        # Normalisasi ke [0, 1] untuk tampilan ASCII yang jelas
        print(plot_ascii_multi(
            x_vals=f_sp_sub,
            series=[
                ("Output Ideal", "#", [v / sp_max for v in m_id_sub]),
                ("Output Non-Ideal FIR", "*", [v / sp_max for v in m_fir_sub]),
                ("Output Non-Ideal IIR", "o", [v / sp_max for v in m_iir_sub]),
                ("Spektrum Input", ".", [v / sp_max for v in m_in_sub]),
            ],
            judul="=== GRAFIK 2: SPEKTRUM FREKUENSI (FFT DARI NOL, TERNORMALISASI) ===",
            x_label="Frekuensi (Hz)",
            y_label="|X(f)| norm",
            y_min=0.0,
            y_max=1.05,
            vlines=vlines,
            peak_bin=True,
        ))

        # Grafik 3: Stem Plot Respons Impuls h_ideal(n) (Non-Kausal) vs h_FIR(n) (Kausal)
        n_id_range = list(range(-8, 9))
        h_id_samples = [respons_impuls_ideal(n, fs, ftype, fc, f1, f2) for n in n_id_range]
        print(stem_ascii(
            n_id_range,
            h_id_samples,
            "=== GRAFIK 3A: RESPONS IMPULS IDEAL h_ideal(n) [NON-KAUSAL, n < 0 ada nilai!] ===",
        ))

        mid = len(h_fir) // 2
        n_fir_start = max(0, mid - 8)
        n_fir_end = min(len(h_fir), mid + 9)
        print(stem_ascii(
            list(range(n_fir_start, n_fir_end)),
            h_fir[n_fir_start:n_fir_end],
            f"=== GRAFIK 3B: RESPONS IMPULS NON-IDEAL FIR h_FIR(n) [KAUSAL, digeser M/2={mid}] ===",
        ))

    # ------------------------------------------------------------------
    # 8. SIMPAN OUTPUT AUDIO WAV (DAC / AUDIOWRITE)
    # ------------------------------------------------------------------
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)
    saved = []

    if args.synthetic or args.duration is not None or args.bits is not None:
        p_in = os.path.join(out_dir, f"{prefix}_input.wav")
        simpan_wav(p_in, x, fs)
        saved.append(("Input (sebelum filter)", p_in))

    p_id = os.path.join(out_dir, f"{prefix}_ideal.wav")
    p_fir = os.path.join(out_dir, f"{prefix}_nonideal_fir.wav")
    p_iir = os.path.join(out_dir, f"{prefix}_nonideal_iir.wav")
    simpan_wav(p_id, y_ideal, fs)
    simpan_wav(p_fir, y_fir, fs)
    simpan_wav(p_iir, y_iir, fs)
    saved.extend([
        ("Filter Ideal (Brick-Wall)", p_id),
        ("Filter Non-Ideal FIR", p_fir),
        ("Filter Non-Ideal IIR", p_iir),
    ])

    print("\n" + "=" * 78)
    print("  FILE AUDIO OUTPUT (WAV 16-bit PCM)")
    print("=" * 78)
    for lbl, fpath in saved:
        sz_kb = os.path.getsize(fpath) / 1024.0
        print(f"  - {lbl:<26}: {fpath} ({sz_kb:.1f} KB)")
    print(f"\nTotal waktu eksekusi: {time.perf_counter() - t_mulai:.2f} detik.")
    print("=" * 78)


# ==============================================================================
# BAGIAN 7: PARSER ARGUMEN & MODE INTERAKTIF CLI
# ==============================================================================

def _tanya(prompt: str, default: str) -> str:
    try:
        jawaban = input(f"{prompt} [{default}]: ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\nDibatalkan.")
        sys.exit(0)
    return jawaban if jawaban else default


def mode_interaktif() -> argparse.Namespace:
    print("=" * 78)
    print("  MODE INTERAKTIF CLI — FILTER AUDIO IDEAL vs NON-IDEAL (DARI NOL)")
    print("=" * 78)

    # Cari file WAV yang ada di direktori kerja / assets
    kandidat_wav = []
    for root in (".", "assets"):
        if os.path.isdir(root):
            for fn in sorted(os.listdir(root)):
                if fn.lower().endswith(".wav"):
                    kandidat_wav.append(os.path.join(root, fn))

    print("\nPilih sumber audio:")
    print("  0. Sinyal Sintetis Multi-Sinusoidal (Modul 1: 150, 800, 2200, 3400 Hz @ 8 kHz)")
    for idx, p in enumerate(kandidat_wav, start=1):
        print(f"  {idx}. {p}")
    print("  M. Masukkan path file WAV manual")

    pilih_src = _tanya("Pilihan sumber", "1" if kandidat_wav else "0")
    use_synth = False
    input_path = None
    fs = 8000
    durasi: float | None = None

    if pilih_src == "0":
        use_synth = True
        fs = int(_tanya("Frekuensi sampling fs (Hz)", "8000"))
        durasi = float(_tanya("Durasi sinyal sintetis (detik)", "2.0"))
    elif pilih_src.lower() == "m":
        input_path = _tanya("Path file WAV", "")
        d_str = _tanya("Batas durasi detik (kosong = seluruh file)", "5")
        durasi = float(d_str) if d_str else None
    else:
        i = int(pilih_src) - 1
        input_path = kandidat_wav[i]
        d_str = _tanya("Batas durasi detik (kosong = seluruh file)", "5")
        durasi = float(d_str) if d_str else None

    ftype = _tanya("Jenis filter (lpf / hpf / bpf / bsf)", "hpf").lower()
    fc = 1000.0
    f1 = 400.0
    f2 = 2000.0
    if ftype in ("lpf", "hpf"):
        fc = float(_tanya("Frekuensi cutoff fc (Hz)", "1000"))
    else:
        f1 = float(_tanya("Frekuensi cutoff bawah f1 (Hz)", "400"))
        f2 = float(_tanya("Frekuensi cutoff atas f2 (Hz)", "2000"))

    fir_order = int(_tanya("Orde Filter Non-Ideal FIR (genap, mis. 32 / 64 / 128)", "64"))
    window = _tanya("Window FIR (hamming / hann / rectangular)", "hamming").lower()
    iir_order = int(_tanya("Orde Filter Non-Ideal IIR (1 / 2 / 4)", "1"))
    bits_str = _tanya("Simulasi kuantisasi ADC n-bit? (kosong = tidak, mis. 8)", "")
    bits = int(bits_str) if bits_str else None
    out_dir = _tanya("Folder simpan output WAV", "output_cli")

    return argparse.Namespace(
        input=input_path,
        synthetic=use_synth,
        fs=fs,
        duration=durasi,
        type=ftype,
        fc=fc,
        f1=f1,
        f2=f2,
        fir_order=fir_order,
        window=window,
        iir_order=iir_order,
        bits=bits,
        samples=10,
        out_dir=out_dir,
        exact_loop=False,
        no_plot=False,
        show_conv_demo=True,
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Filter Audio Digital dari Nol (CLI) — Ideal vs Non-Ideal berbasis Modul 1 PSWD",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("-i", "--input", type=str, default=None, help="Path file audio input (.wav)")
    p.add_argument("--synthetic", action="store_true", help="Gunakan sinyal sintetis multi-sinusoidal (Modul 1)")
    p.add_argument("--fs", type=int, default=8000, help="Frekuensi sampling untuk sinyal sintetis (default: 8000 Hz)")
    p.add_argument("-d", "--duration", type=float, default=None, help="Batas durasi proses dalam detik (default: penuh / 2s sintetis)")
    p.add_argument("-t", "--type", choices=["lpf", "hpf", "bpf", "bsf"], default="hpf", help="Jenis filter: lpf, hpf, bpf, bsf (default: hpf)")
    p.add_argument("--fc", type=float, default=1000.0, help="Frekuensi cutoff LPF/HPF dalam Hz (default: 1000)")
    p.add_argument("--f1", type=float, default=400.0, help="Frekuensi cutoff bawah BPF/BSF dalam Hz (default: 400)")
    p.add_argument("--f2", type=float, default=2000.0, help="Frekuensi cutoff atas BPF/BSF dalam Hz (default: 2000)")
    p.add_argument("--fir-order", type=int, default=64, help="Orde filter Non-Ideal FIR (default: 64)")
    p.add_argument("--window", choices=["hamming", "hann", "rectangular"], default="hamming", help="Window FIR (default: hamming)")
    p.add_argument("--iir-order", type=int, default=1, help="Orde filter Non-Ideal IIR kaskade (default: 1)")
    p.add_argument("--bits", type=int, default=None, help="Aktifkan simulasi kuantisasi ADC n-bit (Modul 1 Pers. 1.32-1.34)")
    p.add_argument("--samples", type=int, default=10, help="Jumlah sampel tabel step-by-step (default: 10)")
    p.add_argument("-o", "--out-dir", type=str, default="output_cli", help="Direktori penyimpanan file WAV hasil (default: output_cli)")
    p.add_argument("--exact-loop", action="store_true", help="Gunakan loop konvolusi manual O(N*M) Modul 1 untuk seluruh sinyal (<=20k sampel)")
    p.add_argument("--no-plot", action="store_true", help="Matikan grafik ASCII di terminal")
    p.add_argument("--show-conv-demo", action="store_true", help="Tampilkan verifikasi contoh konvolusi Modul 1 hal. 28")
    return p


def main() -> None:
    if len(sys.argv) == 1:
        args = mode_interaktif()
    else:
        args = build_parser().parse_args()
        if not args.input and not args.synthetic:
            args.synthetic = True
    jalankan_pipeline(args)


if __name__ == "__main__":
    main()
