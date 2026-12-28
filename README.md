# Filter Audio Digital (Ideal vs Non-Ideal) — Referensi Modul 1 PSWD

Proyek pengolahan sinyal audio digital **dari nol** (tanpa ketergantungan library filter eksternal) berbasis rumus dan kode pada **MODUL I PSWD (ADC, DAC, Sinyal dan Sistem)** — Laboratorium Pengolahan Sinyal Digital, Telkom University.

## Fitur & File Utama

1. **`hpf_web.py`** — Aplikasi Web Python (Single-File) khusus **High-Pass Filter (HPF): Ideal vs Non-Ideal**
   - Perbandingan **HPF Ideal (Brick-Wall, Non-Kausal)** via Radix-2 FFT/IFFT dan **HPF Non-Ideal (Orde-1 RC Digital, Kausal)** via persamaan selisih $y[n] = \alpha(y[n-1] + x[n] - x[n-1])$.
   - Display rumus matematika dinamis (pecahan bertumpuk, fungsi *piecewise*, fungsi transfer $H(z)$, respons impuls $h_{\text{ideal}}[n]$, dan substitusi per sampel tabel mengikuti `fc` & `N_TAMPIL`).
   - 3 pemutar audio HTML5 (**Asli**, **HPF Ideal**, **HPF Non-Ideal**), grafik 3-panel (Matplotlib PNG atau SVG 100% pure Python), serta dukungan audio `.wav` & `.mp3` (via `ffmpeg` atau `librosa`).
2. **`index.html`, `style.css`, `app.js`** — Demo Web Statis Interaktif HPF Ideal vs Non-Ideal (berjalan penuh di browser dengan Canvas + Web Audio API + FFT Radix-2 dari nol).
3. **`filter_cli.py`** — Program Command Line (tanpa GUI, 100% Python Standard Library) dari nol untuk **LPF, HPF, BPF, BSF** (Ideal Brick-Wall vs Non-Ideal FIR Windowed-Sinc via konvolusi Modul 1 & Non-Ideal IIR RC Digital) lengkap dengan simulasi kuantisasi ADC $n$-bit dan grafik ASCII terminal.
4. **`filter_pswd1.m`** — Skrip MATLAB Command Window sesuai sintaks dan algoritma **MODUL I PSWD** (`audioread`, `audiowrite`, loop konvolusi manual hal. 28, `conv`, `stem`, `plot`, `subplot`).
5. **`MODUL1PSWD.pdf`** & **`assets/`** — Dokumen modul praktikum dan sampel audio WAV.

## Cara Menjalankan

### 1. Web Python (HPF Ideal vs Non-Ideal)
```bash
python3 hpf_web.py
# Buka http://127.0.0.1:8000 di browser
```

### 2. Web Statis Interaktif
Buka `index.html` langsung di browser, atau jalankan server lokal:
```bash
python3 -m http.server 8080
```

### 3. Versi Command Line (Tanpa GUI)
```bash
# Mode menu interaktif
python3 filter_cli.py

# Mode argumen langsung (contoh HPF pada sample WAV)
python3 filter_cli.py \
  --input assets/billie-jean-michael-jackson-lyrics_4nUvIRKY.wav \
  --type hpf --fc 1000 --fir-order 64 --iir-order 1 --duration 5

# Sinyal sintetis + simulasi kuantisasi ADC 8-bit
python3 filter_cli.py --synthetic --type lpf --fc 1000 --bits 8 --show-conv-demo
```
