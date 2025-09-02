#!/usr/bin/env python3
"""
Low-band replace with linear-phase crossover, envelope matching, lag alignment, and true-peak-safe output.

This script replaces the low-frequency content of 'b' with energy-matched low-frequency content from 'a',
using a *complementary* raised-cosine crossover in the STFT domain. It aligns 'a' to 'b' by low-band
cross-correlation, matches the low-band *spectral envelope* (not a blunt RMS scalar), and blends the
complex STFTs to avoid phase nasties at the crossover. Output is true-peak-normalized to a headroom target.

Usage:
    python combine_lowband.py <stage2_output_dir>
    Optional flags: see --help

Author: DJ Stomp <85457381+DJStompZone@users.noreply.github.com>
License: MIT
"""

import argparse
import logging
import math
import os
import re

import torch
import torchaudio
import torchaudio.transforms as transforms


def safe_load_audio(path: str) -> tuple[torch.Tensor, int]:
    """
    Load audio as float32 [-1, 1], shape (channels, samples), with explicit, useful failure.
    Raises with a helpful message if MP3/backends are missing.
    """
    try:
        wav, sr = torchaudio.load(path)
        if not torch.isfinite(wav).all():
            raise RuntimeError(f"Non-finite values found in {path}")
        return wav.contiguous(), int(sr)
    except Exception as e:
        raise RuntimeError(
            f"Failed to load '{path}'. torchaudio needs a backend with MP3 support " +\
            f"(sox_io/ffmpeg). Verify torchaudio build and system codecs."
        ) from e


def match_channels_to_b(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    Conform 'a' to the channel layout of 'b'. If 'b' is stereo and 'a' is mono, duplicate.
    If 'b' is mono and 'a' is stereo, downmix. If counts match, return 'a' unchanged.
    For other mismatches, fallback to truncation or repeat until counts align.
    """
    ca, cb = a.shape[0], b.shape[0]
    if ca == cb:
        return a
    if cb == 1 and ca > 1:
        # Downmix 'a' to mono
        return a.mean(dim=0, keepdim=True)
    if cb > 1 and ca == 1:
        # Duplicate mono 'a' to all channels of 'b'
        return a.expand(cb, -1)
    if cb > 1 and ca > 1:
        # If both multi-channel, but different counts
        if ca > cb:
            return a[:cb, :]
        return torch.cat([a] + [a[-1:, :]] * (cb - ca), dim=0)

    # Default
    logging.warning(
        f"Unexpected channel mismatch: a has {ca}, b has {cb}. "+\
        f"Falling back to truncation/padding."
    )
    if ca >= cb:
        return a[:cb, :]
    else:
        return torch.cat([a] + [a[-1:, :]] * (cb - ca), dim=0)



def stft_mag_phase(x: torch.Tensor, n_fft: int, hop_length: int, win_length: int) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute STFT and return magnitude and phase. Shapes: (ch, freq, frames).
    """
    window = torch.hann_window(win_length, dtype=x.dtype, device=x.device, periodic=True)
    X = torch.stft(
        x, n_fft=n_fft, hop_length=hop_length, win_length=win_length,
        window=window, center=True, return_complex=True
    )
    return X.abs(), torch.angle(X)


def stft_complex(x: torch.Tensor, n_fft: int, hop_length: int, win_length: int) -> torch.Tensor:
    """
    Complex STFT for crossfading in the complex domain. Shape: (ch, freq, frames).
    """
    window = torch.hann_window(win_length, dtype=x.dtype, device=x.device, periodic=True)
    return torch.stft(
        x, n_fft=n_fft, hop_length=hop_length, win_length=win_length,
        window=window, center=True, return_complex=True
    )


def istft_complex(X: torch.Tensor, n_fft: int, hop_length: int, win_length: int, length: int) -> torch.Tensor:
    """
    Inverse STFT from complex spectrum. Returns (ch, samples).
    """
    window = torch.hann_window(win_length, dtype=X.dtype, device=X.device, periodic=True)
    return torch.istft(
        X, n_fft=n_fft, hop_length=hop_length, win_length=win_length,
        window=window, center=True, length=length
    )


def hz_to_bin(freq_hz: float, sr: int, n_fft: int) -> int:
    """
    Convert Hz to FFT bin for real-valued STFT.
    """
    bin_hz = sr / n_fft
    idx = int(round(freq_hz / bin_hz))
    return max(0, min(idx, n_fft // 2))


def raised_cosine_weights(n_bins: int, start: int, end: int) -> torch.Tensor:
    """
    Raised-cosine ramp from 1 to 0 over bins [start, end]. Below start=1, above end=0.
    """
    w = torch.ones(n_bins)
    if end <= start:
        w[:start] = 1.0
        w[start:] = 0.0
        return w
    w[end + 1:] = 0.0
    span = end - start + 1
    ramp = 0.5 * (1.0 + torch.cos(math.pi * torch.linspace(-1.0, 1.0, span)))
    w[start:end + 1] = ramp
    return w


def smooth_along_freq(mag: torch.Tensor, kernel_size: int = 21) -> torch.Tensor:
    """
    Smooth magnitude along frequency per channel&frame via 1D conv. Input (ch, f, t).
    """
    ch, f, t = mag.shape
    pad = kernel_size // 2
    kernel = torch.ones(1, 1, kernel_size, device=mag.device, dtype=mag.dtype) / kernel_size
    x = mag.permute(0, 2, 1)  # (ch, t, f)
    x = x.reshape(ch * t, 1, f)
    x = torch.nn.functional.pad(x, (pad, pad), mode="replicate")
    x = torch.nn.functional.conv1d(x, kernel)
    x = x.reshape(ch, t, f).permute(0, 2, 1)
    return x


def estimate_lowband_lag(a_low: torch.Tensor, b_low: torch.Tensor, max_shift: int) -> int | float:
    """
    Estimate sample-alignment lag via FFT-based xcorr on mono mix of low-passed signals.
    Positive result means 'a' lags and should be advanced (shift left).
    """
    a = a_low.mean(dim=0, keepdim=True)
    b = b_low.mean(dim=0, keepdim=True)
    n = min(a.shape[-1], b.shape[-1])
    a = a[..., :n]
    b = b[..., :n]
    a = (a - a.mean()) / (a.std() + 1e-12)
    b = (b - b.mean()) / (b.std() + 1e-12)
    size = 1
    while size < 2 * n:
        size <<= 1
    A = torch.fft.rfft(a, n=size)
    B = torch.fft.rfft(b, n=size)
    corr = torch.fft.irfft(A * torch.conj(B), n=size)
    corr = torch.roll(corr, shifts=n - 1, dims=-1)
    left = max(0, n - 1 - max_shift)
    right = min(corr.shape[-1], n - 1 + max_shift + 1)
    peak = torch.argmax(corr[..., left:right]).item()
    return (left + peak) - (n - 1)


def time_shift_circular(x: torch.Tensor, shift: int | float) -> torch.Tensor:
    """
    Circularly shift by 'shift' samples. Positive shift advances the signal (left).
    """
    if shift == 0:
        return x
    return torch.roll(x, shifts=int(-shift), dims=-1)


def measure_true_peak(x: torch.Tensor, oversample: int = 4) -> float:
    """
    Estimate true-peak via linear upsampling. Returns scalar peak.
    """
    if oversample <= 1:
        return float(x.abs().max().item())
    y = torch.nn.functional.interpolate(
        x.unsqueeze(1), scale_factor=oversample, mode="linear", align_corners=False
    ).squeeze(1)
    return float(y.abs().max().item())


def normalize_true_peak(x: torch.Tensor, headroom_db: float = 1.0, oversample: int = 4) -> torch.Tensor:
    """
    Normalize to target headroom using true-peak estimate. Returns scaled audio.
    """
    peak = measure_true_peak(x, oversample=oversample)
    if not math.isfinite(peak) or peak <= 1e-12:
        return x
    target = 10 ** (-headroom_db / 20.0)
    gain = target / peak
    return x * gain


def replace_low_freq_with_energy_matched_linearphase(
    a_file: str,
    b_file: str,
    c_file: str,
    cutoff_freq: float = 5500.0,
    transition_width_hz: float = 1000.0,
    n_fft: int = 4096,
    hop_length: int | None = None,
    envelope_smooth_bins: int = 31,
    headroom_db: float = 1.0,
    oversample_truepeak: int = 4,
    write_wav_not_mp3: bool = True,
    max_lag_seconds: float = 0.1
):
    """
    Production-safe low-band replacement with complex-domain linear-phase crossover and envelope matching.

    Steps:
        1) Load 'a' and 'b'; resample 'a' to match 'b'.
        2) Conform 'a' channels to 'b'.
        3) Align 'a' to 'b' via low-band cross-correlation with bounded lag.
        4) STFT both; compute low-band spectral envelope match (per frequency, smoothed).
        5) Construct complementary raised-cosine low/high weights around cutoff with a finite transition band.
        6) Crossfade the complex spectra: w_low * A_low_matched + w_high * B.
        7) ISTFT; true-peak-normalize to requested headroom; write output (.wav default).

    Audible goals:
        - Zero phase smear at crossover.
        - Preserve low-end punch and timbre via envelope match.
        - Stable peak level across files without clipping surprises.

    Safety:
        - Gain ratio is clamped [0.1, 10.0].
        - NaNs/Infs guard-railed.
        - Lag search bounded by max_lag_seconds.
    """
    wave_a, sr_a = safe_load_audio(a_file)
    wave_b, sr_b = safe_load_audio(b_file)

    if sr_a != sr_b:
        wave_a = transforms.Resample(orig_freq=sr_a, new_freq=sr_b)(wave_a)
        sr_a = sr_b

    wave_a = match_channels_to_b(wave_a, wave_b)

    align_cut = float(max(80.0, min(cutoff_freq * 0.5, 2000.0)))
    a_low_align = torchaudio.functional.lowpass_biquad(wave_a, sr_b, align_cut)
    b_low_align = torchaudio.functional.lowpass_biquad(wave_b, sr_b, align_cut)
    max_shift = int(sr_b * max_lag_seconds)
    lag = estimate_lowband_lag(a_low_align, b_low_align, max_shift=max_shift)
    wave_a = time_shift_circular(wave_a, lag)

    n = min(wave_a.shape[-1], wave_b.shape[-1])
    wave_a = wave_a[..., :n].contiguous()
    wave_b = wave_b[..., :n].contiguous()

    if hop_length is None:
        hop_length = n_fft // 4
    win_length = n_fft

    Xa = stft_complex(wave_a, n_fft=n_fft, hop_length=hop_length, win_length=win_length)
    Xb = stft_complex(wave_b, n_fft=n_fft, hop_length=hop_length, win_length=win_length)

    mag_a = Xa.abs()
    mag_b = Xb.abs()

    ch, f_bins, frames = mag_b.shape
    cut = hz_to_bin(cutoff_freq, sr_b, n_fft)
    trans_bins = max(2, hz_to_bin(cutoff_freq + transition_width_hz, sr_b, n_fft) - cut)
    low_start = max(0, cut - trans_bins)
    low_end = min(f_bins - 1, cut + trans_bins)
    w_low_1d = raised_cosine_weights(f_bins, low_start, low_end).to(mag_b.device, mag_b.dtype)
    w_high_1d = 1.0 - w_low_1d
    w_low = w_low_1d.view(1, f_bins, 1).expand(ch, f_bins, frames)
    w_high = w_high_1d.view(1, f_bins, 1).expand(ch, f_bins, frames)

    eps = 1e-10
    a_low_mag = mag_a * w_low
    b_low_mag = mag_b * w_low

    a_env = torch.quantile(a_low_mag, 0.5, dim=2, keepdim=True)
    b_env = torch.quantile(b_low_mag, 0.5, dim=2, keepdim=True)

    a_env_s = smooth_along_freq(a_env.squeeze(2), kernel_size=envelope_smooth_bins).unsqueeze(2) + eps
    b_env_s = smooth_along_freq(b_env.squeeze(2), kernel_size=envelope_smooth_bins).unsqueeze(2) + eps

    gain_low = (b_env_s / a_env_s).clamp(0.1, 10.0)
    gain_fullband = 1.0 + w_low * (gain_low - 1.0)

    Xa_matched = Xa * gain_fullband

    Xout = Xa_matched * w_low + Xb * w_high

    y = istft_complex(Xout, n_fft=n_fft, hop_length=hop_length, win_length=win_length, length=n)

    if not torch.isfinite(y).all():
        raise RuntimeError("Non-finite values encountered in output.")

    y = normalize_true_peak(y, headroom_db=headroom_db, oversample=oversample_truepeak)

    root, _ext = os.path.splitext(c_file)
    out_path = root + ".wav" if write_wav_not_mp3 else c_file
    torchaudio.save(out_path, y.to(torch.float32), sample_rate=sr_b, encoding="PCM_S", bits_per_sample=24)
    logging.info(f"Wrote {os.path.basename(out_path)}")


def collect_pairs(stage2_output_dir: str) -> list[tuple[str, str, str]]:
    """
    Discover matching file pairs in the Stage 2 directory layout and return [(a_path, b_path, out_path)].
    """
    recons_dir = os.path.join(stage2_output_dir, "recons", "mix")
    vocoder_dir = os.path.join(stage2_output_dir, "vocoder", "mix")
    save_dir = os.path.join(stage2_output_dir, "post_process")
    os.makedirs(save_dir, exist_ok=True)

    pat_recons = re.compile(r"mixed_([a-f0-9-]+)_xcodec_16k\.mp3$", re.IGNORECASE)
    pat_vocoder = re.compile(r"__([a-f0-9-]+)\.mp3$", re.IGNORECASE)

    recons_files: dict[str, str] = {}
    vocoder_files: dict[str, str] = {}

    for filename in os.listdir(recons_dir):
        m = pat_recons.search(filename)
        if m:
            recons_files[m.group(1).lower()] = filename

    for filename in os.listdir(vocoder_dir):
        m = pat_vocoder.search(filename)
        if m:
            vocoder_files[m.group(1).lower()] = filename

    common = sorted(set(recons_files) & set(vocoder_files))
    logging.info(f"Found {len(common)} matching file pairs")

    pairs = []
    for id_ in common:
        a_path = os.path.join(recons_dir, recons_files[id_])
        b_path = os.path.join(vocoder_dir, vocoder_files[id_])
        c_path = os.path.join(save_dir, os.path.basename(b_path))
        pairs.append((a_path, b_path, c_path))
    return pairs


def main():
    """
    CLI entry. Processes all matched pairs with robust error handling and logging.
    """
    parser = argparse.ArgumentParser(description="Low-band replace with linear-phase crossover and envelope match.")
    parser.add_argument("stage2_output_dir", type=str, help="Path to Stage 2 output directory.")
    parser.add_argument("--cutoff", type=float, default=5500.0, help="Crossover center frequency in Hz.")
    parser.add_argument("--transition", type=float, default=1000.0, help="Transition width in Hz for raised-cosine.")
    parser.add_argument("--n_fft", type=int, default=4096, help="STFT size.")
    parser.add_argument("--hop", type=int, default=0, help="STFT hop length (0 -> n_fft//4).")
    parser.add_argument("--env_bins", type=int, default=31, help="Envelope smoothing kernel along frequency (odd).")
    parser.add_argument("--headroom_db", type=float, default=1.0, help="True-peak headroom in dB.")
    parser.add_argument("--oversample", type=int, default=4, help="True-peak oversampling factor.")
    parser.add_argument("--wav", action="store_true", help="Force WAV output (default).")
    parser.add_argument("--mp3", action="store_true", help="Force MP3 output instead of WAV.")
    parser.add_argument("--max_lag_ms", type=float, default=100.0, help="Max lag search window in ms for alignment.")
    parser.add_argument("--log", type=str, default="INFO", help="Logging level: DEBUG, INFO, WARNING, ERROR.")
    args = parser.parse_args()

    level = getattr(logging, args.log.upper(), logging.INFO)
    logging.basicConfig(level=level, format="%(levelname)s: %(message)s")

    write_wav = True
    if args.mp3:
        write_wav = False
    if args.wav:
        write_wav = True

    hop = args.hop if args.hop > 0 else args.n_fft // 4
    pairs = collect_pairs(args.stage2_output_dir)

    for a, b, c in pairs:
        out_wav = os.path.splitext(c)[0] + ".wav"
        out_mp3 = c
        if write_wav and os.path.exists(out_wav):
            logging.info(f"Skip existing: {os.path.basename(out_wav)}")
            continue
        if not write_wav and os.path.exists(out_mp3):
            logging.info(f"Skip existing: {os.path.basename(out_mp3)}")
            continue
        try:
            replace_low_freq_with_energy_matched_linearphase(
                a_file=a,
                b_file=b,
                c_file=c,
                cutoff_freq=args.cutoff,
                transition_width_hz=args.transition,
                n_fft=args.n_fft,
                hop_length=hop,
                envelope_smooth_bins=args.env_bins if args.env_bins % 2 == 1 else args.env_bins + 1,
                headroom_db=args.headroom_db,
                oversample_truepeak=args.oversample,
                write_wav_not_mp3=write_wav,
                max_lag_seconds=max(0.0, args.max_lag_ms / 1000.0),
            )
        except Exception as e:
            logging.error(f"Failed pair: {os.path.basename(a)} + {os.path.basename(b)} -> {e}")
            continue


if __name__ == "__main__":
    main()
