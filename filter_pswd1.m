% =========================================================================
% FILTER AUDIO DIGITAL DARI NOL (MATLAB COMMAND LINE / TANPA GUI)
% Filter Ideal (Brick-Wall) vs Filter Non-Ideal (FIR Konvolusi & IIR Selisih)
% =========================================================================
% Referensi kode & rumus: MODUL I PSWD (ADC, DAC, Sinyal dan Sistem)
% Laboratorium Pengolahan Sinyal Digital - Telkom University
%
% Cara menjalankan di MATLAB Command Window (tanpa GUI):
%   >> filter_pswd1
% =========================================================================

clear; clc;

fprintf('======================================================================\n');
fprintf('  FILTER AUDIO DIGITAL DARI NOL (MATLAB CLI) — IDEAL vs NON-IDEAL\n');
fprintf('  Menggunakan Rumus & Kode Dasar MODUL I PSWD\n');
fprintf('======================================================================\n');

% -------------------------------------------------------------------------
% 1. PENGATURAN PARAMETER (Ubah sesuai kebutuhan)
% -------------------------------------------------------------------------
FILE_AUDIO  = 'assets/billie-jean-michael-jackson-lyrics_4nUvIRKY.wav';
JENIS       = 'hpf';    % Pilihan: 'lpf', 'hpf', 'bpf', 'bsf'
FC          = 1000;     % Frekuensi cutoff untuk LPF/HPF (Hz)
F1          = 400;      % Frekuensi cutoff bawah untuk BPF/BSF (Hz)
F2          = 2000;     % Frekuensi cutoff atas untuk BPF/BSF (Hz)
ORDE_FIR    = 64;       % Orde Filter Non-Ideal FIR (harus genap)
ORDE_IIR    = 1;        % Orde Filter Non-Ideal IIR kaskade (1, 2, 4, ...)
BIT_ADC     = 0;        % 0 = matikan simulasi kuantisasi; isi mis. 8 untuk 8-bit
DURASI_MAKS = 5;        % Batas durasi proses (detik), 0 = seluruh audio
PUTAR_AUDIO = false;    % Set true jika ingin langsung dengar lewat sound()
TAMPIL_PLOT = false;    % Set false agar murni Command Window (tanpa figure GUI)

% -------------------------------------------------------------------------
% 2. AKUISISI / BACA AUDIO (MODUL 1 HAL. 29: audioread & Pers. 1.18)
% -------------------------------------------------------------------------
if exist(FILE_AUDIO, 'file') == 2
    [x_raw, fs] = audioread(FILE_AUDIO);    % Sintaks Modul 1 hal. 29
    if size(x_raw, 2) > 1
        x = mean(x_raw, 2)';                % Konversi stereo -> mono baris
    else
        x = x_raw';
    end
    if DURASI_MAKS > 0 && length(x) > round(fs * DURASI_MAKS)
        x = x(1:round(fs * DURASI_MAKS));
    end
    fprintf('Sumber Audio : %s\n', FILE_AUDIO);
else
    % Jika file tidak ada, buat sinyal sinusoidal diskrit (Pers. 1.18)
    % x(n) = A*sin(2*pi*f*n*Ts) dengan fs = 8000 Hz (Modul 1 hal. 29-30)
    fs = 8000;
    Ts = 1 / fs;
    n_idx = 0:(fs * 2 - 1);                 % Durasi 2 detik
    x1 = 0.40 * sin(2 * pi * 150  * n_idx * Ts);
    x2 = 0.30 * sin(2 * pi * 800  * n_idx * Ts);
    x3 = 0.25 * sin(2 * pi * 2200 * n_idx * Ts);
    x4 = 0.20 * sin(2 * pi * 3400 * n_idx * Ts);
    % Operasi penjumlahan sinyal (Modul 1 hal. 31: x3 = x1 + x2)
    x  = x1 + x2 + x3 + x4;
    x  = (0.95 / max(abs(x))) * x;          % Penguatan/pelemahan (hal. 30)
    fprintf('Sumber Audio : Sinyal Sintetis Multi-Sinusoidal (150, 800, 2200, 3400 Hz)\n');
end

Ts = 1 / fs;                                % Persamaan (1.29): fs = 1/Ts
f_nyquist = fs / 2;                         % Persamaan (1.31): fs >= 2*fmax
fprintf('Sampling     : fs = %d Hz | Ts = %.8f s | Nyquist = %.1f Hz\n', fs, Ts, f_nyquist);
fprintf('Jumlah Sampel: %d sampel (%.2f detik)\n', length(x), length(x)/fs);

% Verifikasi Kriteria Nyquist (Persamaan 1.31)
if strcmpi(JENIS, 'lpf') || strcmpi(JENIS, 'hpf')
    assert(FC > 0 && FC < f_nyquist, 'Cutoff melanggar Kriteria Nyquist (fs >= 2*fmax)!');
else
    assert(F1 > 0 && F1 < F2 && F2 < f_nyquist, 'Cutoff BPF/BSF melanggar Nyquist!');
end

% -------------------------------------------------------------------------
% 3. OPSIONAL: KUANTISASI & ENCODING ADC (MODUL 1 PERS. 1.32 - 1.34)
% -------------------------------------------------------------------------
if BIT_ADC > 0
    L = 2^BIT_ADC;
    Xmin = min(x);
    Xmax = max(x);
    step_size = (Xmax - Xmin) / (L - 1);    % Persamaan (1.32)
    idx_q = round((x - Xmin) / step_size);
    idx_q = max(0, min(L - 1, idx_q));
    xq = Xmin + idx_q * step_size;
    eq = xq - x;                            % Persamaan (1.33): eq(n) = xq(n) - x(n)
    fprintf('Kuantisasi   : %d-bit | L = %d | step_size = %.6f | RMSE eq = %.6f\n', ...
        BIT_ADC, L, step_size, sqrt(mean(eq.^2)));
    x = xq;
end

% -------------------------------------------------------------------------
% 4. FILTER 1: FILTER IDEAL (BRICK-WALL, NON-KAUSAL)
% -------------------------------------------------------------------------
% Respons frekuensi ideal H_ideal(f) bernilai tepat 1 (passband) atau 0 (stopband)
N_sig = length(x);
N_fft = 2^nextpow2(N_sig);
X_fft = fft(x, N_fft);
freqs_fft = (0:N_fft-1) * (fs / N_fft);
% Frekuensi terlipat terhadap Nyquist (simetri spektrum sinyal riil)
f_fold = min(freqs_fft, fs - freqs_fft);

switch lower(JENIS)
    case 'lpf'
        H_ideal = double(f_fold <= FC);
    case 'hpf'
        H_ideal = double(f_fold >= FC);
    case 'bpf'
        H_ideal = double(f_fold >= F1 & f_fold <= F2);
    case 'bsf'
        H_ideal = double(~(f_fold >= F1 & f_fold <= F2));
    otherwise
        error('Jenis filter tidak dikenal: %s', JENIS);
end

y_ideal_full = real(ifft(X_fft .* H_ideal, N_fft));
y_ideal = y_ideal_full(1:N_sig);

% -------------------------------------------------------------------------
% 5. FILTER 2: NON-IDEAL FIR (KAUSAL, NON-REKURSIF — KONVOLUSI MODUL 1)
% -------------------------------------------------------------------------
% (a) Susun respons impuls ideal h_ideal(n) menggunakan delta(n) [Pers. 1.10]
%     lalu geser kanan sebesar M/2 [Pers. 1.20] agar menjadi KAUSAL [Bag. 1.2.2d]
M = ORDE_FIR;
if mod(M, 2) ~= 0, M = M + 1; end
halfM = M / 2;
n_fir = 0:M;
k_shift = n_fir - halfM;                    % Pergeseran kanan sejauh M/2

% Fungsi bantu h_lp ideal dan unit impuls delta(n) (Persamaan 1.10)
delta_n = double(k_shift == 0);
h_lp = @(k, f_cut) arrayfun(@(m) (m == 0) * (2*f_cut/fs) + ...
    (m ~= 0) * (sin(2*pi*(f_cut/fs)*m) / (pi*m + (m == 0))), k);

switch lower(JENIS)
    case 'lpf'
        h_id_trunc = h_lp(k_shift, FC);
        f_ref = 0;
    case 'hpf'
        h_id_trunc = delta_n - h_lp(k_shift, FC);
        f_ref = fs / 2;
    case 'bpf'
        h_id_trunc = h_lp(k_shift, F2) - h_lp(k_shift, F1);
        f_ref = 0.5 * (F1 + F2);
    case 'bsf'
        h_id_trunc = delta_n - (h_lp(k_shift, F2) - h_lp(k_shift, F1));
        f_ref = 0;
end

% (b) Jendela Hamming untuk mengurangi ripple Gibbs
w_hamming = 0.54 - 0.46 * cos(2 * pi * n_fir / M);
h_fir = h_id_trunc .* w_hamming;

% Normalisasi gain passband = 1
gain_ref = abs(sum(h_fir .* exp(-1j * 2 * pi * (f_ref / fs) * n_fir)));
if gain_ref > 1e-9
    h_fir = h_fir / gain_ref;
end

% (c) KONVOLUSI MANUAL PERSIS KODE MODUL 1 HAL. 28 (Persamaan 1.21)
%     Diujikan pada potongan 200 sampel pertama agar persis mengikuti loop modul
N_demo = min(200, N_sig);
x_sub  = x(1:N_demo);
n_conv = length(x_sub) + length(h_fir) - 1;
xx = [x_sub zeros(1, n_conv - length(x_sub))];
hh = [h_fir zeros(1, n_conv - length(h_fir))];
y_manual = zeros(1, n_conv);
for i = 1:n_conv
    for j = 1:i
        y_manual(i) = y_manual(i) + xx(j) * hh(i - j + 1);
    end
end

% Untuk keseluruhan audio, gunakan fungsi conv() (Modul 1 hal. 28) & bandingkan
y_fir_full = conv(x, h_fir);
y_fir = y_fir_full(halfM + 1 : halfM + N_sig);
diff_verif = max(abs(y_manual - conv(x_sub, h_fir)));
fprintf('\n[VERIFIKASI KONVOLUSI MODUL 1 HAL. 28]\n');
fprintf('  Max selisih loop manual vs conv() pada %d sampel = %.2e\n', N_demo, diff_verif);

% -------------------------------------------------------------------------
% 6. FILTER 3: NON-IDEAL IIR (KAUSAL, REKURSIF — PERSAMAAN SELISIH MODUL 1)
% -------------------------------------------------------------------------
y_iir = x;
switch lower(JENIS)
    case 'lpf'
        RC = 1 / (2 * pi * FC);
        alpha = Ts / (RC + Ts);
        for st = 1:ORDE_IIR
            y_tmp = zeros(1, N_sig);
            for n = 1:N_sig
                y_prev = 0; if n > 1, y_prev = y_tmp(n - 1); end
                y_tmp(n) = alpha * y_iir(n) + (1 - alpha) * y_prev;
            end
            y_iir = y_tmp;
        end
    case 'hpf'
        RC = 1 / (2 * pi * FC);
        alpha = RC / (RC + Ts);
        for st = 1:ORDE_IIR
            y_tmp = zeros(1, N_sig);
            for n = 1:N_sig
                x_prev = 0; y_prev = 0;
                if n > 1, x_prev = y_iir(n - 1); y_prev = y_tmp(n - 1); end
                y_tmp(n) = alpha * (y_prev + y_iir(n) - x_prev);
            end
            y_iir = y_tmp;
        end
    case 'bpf'
        RC1 = 1 / (2 * pi * F1); a_hp = RC1 / (RC1 + Ts);
        RC2 = 1 / (2 * pi * F2); a_lp = Ts  / (RC2 + Ts);
        for st = 1:ORDE_IIR
            % HPF(F1)
            y_hp = zeros(1, N_sig);
            for n = 1:N_sig
                xp = 0; yp = 0;
                if n > 1, xp = y_iir(n - 1); yp = y_hp(n - 1); end
                y_hp(n) = a_hp * (yp + y_iir(n) - xp);
            end
            % LPF(F2)
            y_lp = zeros(1, N_sig);
            for n = 1:N_sig
                yp = 0; if n > 1, yp = y_lp(n - 1); end
                y_lp(n) = a_lp * y_hp(n) + (1 - a_lp) * yp;
            end
            y_iir = y_lp;
        end
    case 'bsf'
        RC1 = 1 / (2 * pi * F1); a_lp = Ts  / (RC1 + Ts);
        RC2 = 1 / (2 * pi * F2); a_hp = RC2 / (RC2 + Ts);
        y_lp = x; y_hp = x;
        for st = 1:ORDE_IIR
            tmp1 = zeros(1, N_sig); tmp2 = zeros(1, N_sig);
            for n = 1:N_sig
                yp1 = 0; xp2 = 0; yp2 = 0;
                if n > 1, yp1 = tmp1(n - 1); xp2 = y_hp(n - 1); yp2 = tmp2(n - 1); end
                tmp1(n) = a_lp * y_lp(n) + (1 - a_lp) * yp1;
                tmp2(n) = a_hp * (yp2 + y_hp(n) - xp2);
            end
            y_lp = tmp1; y_hp = tmp2;
        end
        % Penjumlahan 2 sinyal (Modul 1 hal. 31: x3 = x1 + x2)
        y_iir = y_lp + y_hp;
end

% -------------------------------------------------------------------------
% 7. EVALUASI & RINGKASAN COMMAND WINDOW
% -------------------------------------------------------------------------
spec_in  = abs(fft(x, N_fft));
spec_id  = abs(fft(y_ideal, N_fft));
spec_fir = abs(fft(y_fir, N_fft));
spec_iir = abs(fft(y_iir, N_fft));

pass_mask = (H_ideal > 0.5);
stop_mask = ~pass_mask;

hitung_metrik = @(sp) deal( ...
    (1 - sum(sp(stop_mask).^2) / max(sum(spec_in(stop_mask).^2), 1e-18)) * 100, ...
    (sum(sp(pass_mask).^2) / max(sum(spec_in(pass_mask).^2), 1e-18)) * 100);

[red_id,  lol_id]  = hitung_metrik(spec_id);
[red_fir, lol_fir] = hitung_metrik(spec_fir);
[red_iir, lol_iir] = hitung_metrik(spec_iir);

fprintf('\n======================================================================\n');
fprintf('  HASIL PERBANDINGAN: IDEAL vs NON-IDEAL (%s)\n', upper(JENIS));
fprintf('======================================================================\n');
fprintf('%-22s | %8s | %12s | %12s\n', 'Filter', 'RMS', 'Stop Redam', 'Pass Lolos');
fprintf('----------------------------------------------------------------------\n');
fprintf('%-22s | %8.4f | %11.2f%% | %11.2f%%\n', 'Input Asli x(n)',       sqrt(mean(x.^2)),       0,       100);
fprintf('%-22s | %8.4f | %11.2f%% | %11.2f%%\n', '1. IDEAL (Brick-Wall)', sqrt(mean(y_ideal.^2)), red_id,  lol_id);
fprintf('%-22s | %8.4f | %11.2f%% | %11.2f%%\n', '2. NON-IDEAL FIR',      sqrt(mean(y_fir.^2)),   red_fir, lol_fir);
fprintf('%-22s | %8.4f | %11.2f%% | %11.2f%%\n', '3. NON-IDEAL IIR',      sqrt(mean(y_iir.^2)),   red_iir, lol_iir);
fprintf('======================================================================\n');

% -------------------------------------------------------------------------
% 8. SIMPAN FILE WAV (MODUL 1 HAL. 29: audiowrite & sound)
% -------------------------------------------------------------------------
if ~exist('output_matlab', 'dir'), mkdir('output_matlab'); end
clip = @(s) max(-1, min(1, s));

audiowrite(['output_matlab/' JENIS '_ideal.wav'],        clip(y_ideal)', fs);
audiowrite(['output_matlab/' JENIS '_nonideal_fir.wav'], clip(y_fir)',   fs);
audiowrite(['output_matlab/' JENIS '_nonideal_iir.wav'], clip(y_iir)',   fs);
fprintf('File hasil disimpan di folder output_matlab/\n');

if PUTAR_AUDIO
    fprintf('Memutar output Filter Ideal...\n');
    sound(clip(y_ideal), fs); pause(length(x)/fs + 0.5);
    fprintf('Memutar output Filter Non-Ideal FIR...\n');
    sound(clip(y_fir), fs);
end

% -------------------------------------------------------------------------
% 9. OPSIONAL PLOT (Sintaks Modul 1 hal. 24-31: subplot, stem, plot, grid)
% -------------------------------------------------------------------------
if TAMPIL_PLOT
    figure(1);
    subplot(3, 1, 1); stem(n_fir, h_fir); grid on;
    xlabel('waktu diskrit (n)'); ylabel('h(n)');
    title('Respons Impuls Non-Ideal FIR (Kausal)');

    half_n = N_fft / 2 + 1;
    f_axis = freqs_fft(1:half_n);
    subplot(3, 1, 2);
    plot(f_axis, spec_in(1:half_n), 'k', f_axis, spec_id(1:half_n), 'r');
    grid on; xlabel('Frekuensi (Hz)'); ylabel('|X(f)|');
    title('Spektrum Input vs Filter Ideal'); legend('Input', 'Ideal');

    subplot(3, 1, 3);
    plot(f_axis, spec_fir(1:half_n), 'b', f_axis, spec_iir(1:half_n), 'g');
    grid on; xlabel('Frekuensi (Hz)'); ylabel('|Y(f)|');
    title('Spektrum Non-Ideal FIR vs IIR'); legend('Non-Ideal FIR', 'Non-Ideal IIR');
end
